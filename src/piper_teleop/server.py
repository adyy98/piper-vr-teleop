"""Web server for the headset page: controller frames in, robot state and camera previews out."""

import asyncio
import base64
import datetime
import gzip
import ipaddress
import json
import logging
import os
import socket
import ssl
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from aiohttp import WSMsgType, web

from .protocol import BadMessage, Pose, XRFrame, parse_frame

log = logging.getLogger(__name__)
WEB = Path(__file__).with_name("web")
PREVIEW_TAG = b"\x01"
PING_PERIOD = 0.5  # [s]
CLOCK_SAMPLES = 20
CLIENT_TIMEOUT = 2.0  # a silent pose client may be replaced after this long [s]
MESH_CELL = 0.0025  # detail kept when meshes are simplified for the headset [m]
MESH_SMALL = 1000  # parts with fewer triangles are sent as they are
PAGE_WINDOWS = 7200  # delay reports kept; the page sends one per second
PAGE_FIELDS = {
    *(f"{n}_{p}" for n in ("shown", "sent", "ahead", "frame", "work", "down", "wait") for p in ("mean", "p50", "p95")),
    *("rate", "rate_max", "predicted", "frames", "dropped"),
}
MAX_UNSENT = 16384  # bytes allowed to wait in the kernel before a client counts as behind


# ---- scene geometry ----


def simplify(tri: np.ndarray, cell: float) -> np.ndarray:
    """Vertex clustering: one vertex per grid cell, placed to keep edges sharp (quadric error)."""
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    tri, normal, area = tri[area > 0], normal[area > 0], area[area > 0]
    normal /= area[:, None]
    points = tri.reshape(-1, 3)
    grid = np.floor(points / cell).astype(np.int64)
    _, cluster = np.unique(grid, axis=0, return_inverse=True)
    cluster = cluster.reshape(-1)
    count = np.bincount(cluster)
    mean = np.stack([np.bincount(cluster, points[:, i]) for i in range(3)], axis=1) / count[:, None]

    corner_n, weight = np.repeat(normal, 3, axis=0), np.repeat(area, 3)
    offset = np.einsum("ij,ij->i", corner_n, points - mean[cluster]) * weight
    A, b = np.empty((len(count), 3, 3)), np.empty((len(count), 3))
    for i in range(3):
        b[:, i] = np.bincount(cluster, corner_n[:, i] * offset)
        for j in range(3):
            A[:, i, j] = np.bincount(cluster, corner_n[:, i] * corner_n[:, j] * weight)
    A += (0.05 * np.trace(A, axis1=1, axis2=2) + 1e-12)[:, None, None] * np.eye(3)  # flat areas stay solvable
    vertex = mean + np.clip(np.linalg.solve(A, b[..., None])[..., 0], -cell / 2, cell / 2)

    faces = cluster.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    first = np.argmin(faces, axis=1)[:, None]
    faces = np.take_along_axis(faces, (first + np.arange(3)) % 3, axis=1)  # same winding, unique spelling
    return vertex[np.unique(faces, axis=0)]


_BOX = np.array(
    [  # corners of a unit cube, two triangles per side, outward winding
        [s if k == a else u * (k == (a + 1) % 3) + v * s * (k == (a + 2) % 3) for k in range(3)]
        for a in range(3)
        for s in (1, -1)
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1))
    ],
    float,
).reshape(-1, 3, 3)


def _geom_triangles(model: mujoco.MjModel, g: int) -> np.ndarray | None:
    kind = model.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        local = _BOX * model.geom_size[g]
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        m = model.geom_dataid[g]
        vert = model.mesh_vert[model.mesh_vertadr[m] :][: model.mesh_vertnum[m]]
        local = vert[model.mesh_face[model.mesh_faceadr[m] :][: model.mesh_facenum[m]]].astype(float)
    else:
        log.warning("geom %d: only boxes and meshes are shown in the headset", g)
        return None
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[g])
    return local @ rot.reshape(3, 3).T + model.geom_pos[g]


def scene_dict(model: mujoco.MjModel) -> dict:
    groups = [{} for _ in range(model.nbody)]
    default = np.full(3, 0.5, np.float32)
    for g in range(model.ngeom):
        rgba, mat = model.geom_rgba[g], model.geom_matid[g]
        if mat >= 0 and np.allclose(rgba[:3], default):  # MuJoCo: an explicit geom colour beats the material
            rgba = model.mat_rgba[mat]
        if model.geom_group[g] >= 3 or rgba[3] <= 0:
            continue
        tri = _geom_triangles(model, g)
        if tri is not None:
            is_mesh = model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            groups[model.geom_bodyid[g]].setdefault((*rgba.round(3).tolist(), is_mesh), []).append(tri)
    bodies = []
    for b, colours in enumerate(groups):
        geoms = []
        for (*rgba, is_mesh), parts in colours.items():
            tri = np.concatenate(parts)
            if is_mesh and len(tri) > MESH_SMALL:
                tri = simplify(tri, MESH_CELL)
            geoms.append({"positions": base64.b64encode(tri.astype("<f4").tobytes()).decode(), "color": rgba})
        bodies.append({"name": model.body(b).name, "geoms": geoms})
    return {"bodies": bodies}


# ---- HTTPS certificate ----


def local_ips() -> list[str]:
    ips = set()
    try:
        ips.update(info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # sends nothing; only selects the outgoing interface
            ips.add(s.getsockname()[0])
        except OSError:
            pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def ensure_certificate(folder: Path) -> tuple[Path, Path]:
    """A self-signed certificate is enough: WebXR only needs the page to be served over HTTPS."""
    cert_file, key_file = folder / "cert.pem", folder / "key.pem"
    if cert_file.exists() and key_file.exists():
        return cert_file, key_file
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    folder.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "piper-teleop")])
    now = datetime.datetime.now(datetime.UTC)
    ips = [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ["127.0.0.1", *local_ips()]]
    san = [x509.DNSName("localhost"), *ips]
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_file.unlink(missing_ok=True)
    with os.fdopen(os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
        )
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_file, key_file


# ---- server ----


def _jsonable(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"cannot send {type(value).__name__} as JSON")


def _pose_dict(pose) -> dict:
    return {"p": pose.pos.tolist(), "q": pose.quat.tolist()} if isinstance(pose, Pose) else pose


class _Client:
    def __init__(self, ws: web.WebSocketResponse, transport, role: str, name: str):
        self.ws, self.transport, self.role, self.name = ws, transport, role, name
        self.wake = asyncio.Event()
        self.state_seen = self.preview_seen = 0
        self.last_seq: int | None = None
        self.last_message = time.perf_counter()


class PoseServer:
    """Runs on its own thread. `home` holds the start tcp pose of each side, as Pose or {"p", "q"}."""

    def __init__(self, cfg, model: mujoco.MjModel, home: dict, record_path=None):
        self.cfg, self.model, self.record_path = cfg, model, record_path
        self.home = {side: _pose_dict(pose) for side, pose in home.items()}
        self.http_port = self.https_port = 0
        self.stats = {"frames": 0, "bad": 0, "gaps": 0, "rtt_ms": None, "client": None}
        self.clock_offset: float | None = None
        self.had_pose_client = False
        self._pose: _Client | None = None
        self._clients: set[_Client] = set()
        self._lock = threading.Lock()
        self._frame: XRFrame | None = None
        self._buttons: frozenset = frozenset()
        self._clock: deque = deque(maxlen=CLOCK_SAMPLES)
        self._applied: dict = {"seq": None, "t": None}  # newest hand pose the control loop has taken
        self._page: deque = deque(maxlen=PAGE_WINDOWS)
        self._state, self._state_no = "", 0
        self._preview, self._preview_no = b"", 0
        self._record = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready, self._error = threading.Event(), None

    # -- called from the control thread --

    def start(self) -> None:
        self._scene = gzip.compress(json.dumps(scene_dict(self.model)).encode(), 6)
        if self.record_path:
            self._record = open(self.record_path, "w")  # noqa: SIM115  closed by the web thread
        self._thread = threading.Thread(target=self._run, name="web", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._error:
            self._thread.join()
            raise self._error

    def stop(self) -> None:
        if self._thread and self._thread.is_alive():
            self._call(self._stop.set)
            self._thread.join(timeout=5)

    def latest(self) -> XRFrame | None:
        """Newest frame, with every button seen since the previous call."""
        with self._lock:
            frame, buttons = self._frame, self._buttons
            self._buttons = frozenset()
        if frame:
            self._applied = {"seq": frame.seq, "t": frame.t_client}
        return replace(frame, buttons=buttons | frame.buttons) if frame else None

    @property
    def pose_connected(self) -> bool:
        return self._pose is not None

    def publish_state(self, state: dict) -> None:
        """The dict must not be changed afterwards; it is serialised on the web thread."""
        self._call(self._on_state, {**state, "timing": {**self._applied, "sent": time.perf_counter()}})

    def publish_preview(self, jpeg: bytes) -> None:
        self._call(self._on_preview, jpeg)

    def page_summary(self) -> dict | None:
        """Delay as seen by the headset page: medians of its one-second reports, and frame counts [ms, Hz]."""
        rows = list(self._page)
        if not rows:
            return None
        out = {"seconds": len(rows)}
        for name in sorted(PAGE_FIELDS):
            values = [row[name] for row in rows if name in row]
            if values:
                out[name] = float(sum(values) if name in ("frames", "dropped") else np.median(values))
        return out

    def _call(self, fn, *args) -> None:
        try:
            self._loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:  # the loop closed while the program was stopping
            pass

    # -- web thread --

    def _run(self) -> None:
        try:
            asyncio.run(self._main())
        except Exception as e:
            if self._ready.is_set():
                log.exception("web server stopped")
            self._error = e
        finally:
            self._ready.set()

    async def _main(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        app = web.Application()
        app.on_response_prepare.append(self._no_cache)
        app.router.add_get("/", self._index)
        app.router.add_get("/scene.json", self._get_scene)
        app.router.add_get("/ws", self._websocket)
        app.router.add_static("/web/", WEB)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
        await runner.setup()
        try:
            host = self.cfg.server.host
            await web.TCPSite(runner, host, self.cfg.server.http_port).start()
            self.http_port = runner.addresses[0][1]
            if self.cfg.server.https_port:
                tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                tls.load_cert_chain(*ensure_certificate(Path("certs")))
                await web.TCPSite(runner, host, self.cfg.server.https_port, ssl_context=tls).start()
                self.https_port = runner.addresses[1][1]
            pinger = asyncio.create_task(self._ping())
            self._ready.set()
            await self._stop.wait()
            pinger.cancel()
            for client in list(self._clients):
                await client.ws.close(message=b"server stopped")
        finally:
            await runner.cleanup()
            if self._record:
                self._record.close()

    async def _no_cache(self, _request, response) -> None:
        response.headers["Cache-Control"] = "no-cache"  # the headset must never run an old page

    async def _index(self, _request) -> web.FileResponse:
        return web.FileResponse(WEB / "index.html")

    async def _get_scene(self, _request) -> web.Response:
        return web.Response(
            body=self._scene, content_type="application/json", headers={"Content-Encoding": "gzip"}
        )

    def _on_state(self, state: dict) -> None:
        if self._clients:
            try:
                self._state = json.dumps({**state, "type": "state"}, default=_jsonable, allow_nan=False)
            except (TypeError, ValueError):
                log.exception("state not sent")
                return
            self._state_no += 1
            self._wake()

    def _on_preview(self, jpeg: bytes) -> None:
        self._preview, self._preview_no = PREVIEW_TAG + jpeg, self._preview_no + 1
        self._wake()

    def _wake(self) -> None:
        for client in self._clients:
            client.wake.set()

    async def _ping(self) -> None:
        while True:
            for client in list(self._clients):
                if client.transport.get_write_buffer_size() == 0:  # a queued ping would measure the queue
                    await self._send(client, json.dumps({"type": "ping", "t_server": time.perf_counter()}))
            if self._record:
                self._record.flush()
            await asyncio.sleep(PING_PERIOD)

    async def _send(self, client: _Client, data: str | bytes) -> None:
        try:
            await (client.ws.send_bytes(data) if isinstance(data, bytes) else client.ws.send_str(data))
        except (ConnectionError, RuntimeError):
            pass  # the reader loop notices the closed socket

    async def _sender(self, client: _Client) -> None:
        """Always sends the newest data, and only once the previous data has left."""
        while not client.ws.closed:
            await client.wake.wait()
            client.wake.clear()
            while client.transport.get_write_buffer_size() > 0 and not client.ws.closed:
                await asyncio.sleep(0.002)
            if client.state_seen != self._state_no:
                client.state_seen = self._state_no
                await self._send(client, self._state)
            if client.preview_seen != self._preview_no:
                client.preview_seen = self._preview_no
                await self._send(client, self._preview)

    async def _websocket(self, request: web.Request) -> web.WebSocketResponse:
        origin = request.headers.get("Origin")
        if origin and origin.partition("://")[2] != request.host:
            raise web.HTTPForbidden(text="cross-origin connection")  # other web pages must not move the arms
        ws = web.WebSocketResponse(max_msg_size=65536, compress=False)
        await ws.prepare(request)
        sock = request.transport.get_extra_info("socket")
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if hasattr(socket, "TCP_NOTSENT_LOWAT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NOTSENT_LOWAT, MAX_UNSENT)

        client = await self._hello(ws, request.transport)
        if client is None:
            await ws.close()
            return ws
        self._clients.add(client)
        sender = asyncio.create_task(self._sender(client))
        try:
            async for message in ws:
                if message.type == WSMsgType.TEXT:
                    self._on_message(client, message.data, time.perf_counter())
                else:
                    self.stats["bad"] += 1
        finally:
            sender.cancel()
            self._clients.discard(client)
            if self._pose is client:
                self._pose = None
                log.info("pose client '%s' disconnected", client.name)
        return ws

    async def _hello(self, ws: web.WebSocketResponse, transport) -> _Client | None:
        try:
            hello = await ws.receive_json(timeout=5)
            if hello["type"] != "hello" or hello["role"] not in ("pose", "viewer"):
                raise ValueError
            client = _Client(ws, transport, hello["role"], str(hello.get("name", ""))[:80])
        except (ValueError, TypeError, KeyError, TimeoutError):
            self.stats["bad"] += 1
            return None
        if client.role == "pose":
            old = self._pose
            if old and time.perf_counter() - old.last_message < CLIENT_TIMEOUT:
                reason = f"'{old.name}' is already controlling the arms"
                await ws.send_json({"type": "rejected", "reason": reason})
                return None
            self._pose, self.had_pose_client = client, True
            self._clock.clear()
            self.clock_offset = None
            self.stats.update(client=client.name, rtt_ms=None)
            log.info("pose client '%s' connected", client.name)
            if old:  # its connection died without a goodbye, e.g. the headset slept
                old.transport.abort()
        client.preview_seen = self._preview_no  # start with the next picture, not with an old one
        client.wake.set()
        ports = {"http_port": self.http_port, "https_port": self.https_port}
        cfg = {**self.cfg.raw, "server": {**self.cfg.raw["server"], **ports}}
        await ws.send_json({"type": "welcome", "cfg": cfg, "home": self.home})
        return client

    def _on_message(self, client: _Client, text: str, now: float) -> None:
        client.last_message = now
        try:
            msg = json.loads(text)
            kind = msg["type"]
            if kind == "frame" and self._pose is client:
                self._on_frame(client, msg, now)
            elif kind == "pong":
                self._on_pong(client, float(msg["t_server"]), float(msg["t"]), now)
            else:
                raise BadMessage(f"unexpected message '{kind}'")
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as e:
            self.stats["bad"] += 1
            log.debug("bad message: %r", e)

    def _on_frame(self, client: _Client, msg: dict, now: float) -> None:
        frame = parse_frame(msg, now)
        with self._lock:
            self._frame = frame
            self._buttons |= frame.buttons
        self.stats["frames"] += 1
        if client.last_seq is not None and frame.seq != client.last_seq + 1:
            self.stats["gaps"] += 1
        client.last_seq = frame.seq
        if self._record:
            self._record.write(json.dumps({"t_recv": now, "msg": msg}) + "\n")
        if "page" in msg:
            self._on_page(msg["page"])

    def _on_page(self, report: dict) -> None:
        row = {name: float(report[name]) for name in PAGE_FIELDS & set(report)}
        if not np.isfinite(list(row.values())).all():
            raise BadMessage("delay report must hold finite numbers")
        for name in ("down_mean", "down_p50", "down_p95"):  # sent on one clock and received on the other
            down = row.pop(name, None)
            if down is not None and self.clock_offset is not None:
                row[name] = down + 1e3 * self.clock_offset
        if row:
            self._page.append(row)

    def _on_pong(self, client: _Client, t_server: float, t_client: float, now: float) -> None:
        rtt = now - t_server
        if self._pose is not client or not (0 <= rtt < 10 and np.isfinite(t_client)):
            return
        self._clock.append((rtt, (t_server + now) / 2 - t_client))
        self.clock_offset = min(self._clock)[1]  # the fastest round trip has the least asymmetry
        self.stats["rtt_ms"] = 1e3 * float(np.median([r for r, _ in self._clock]))
