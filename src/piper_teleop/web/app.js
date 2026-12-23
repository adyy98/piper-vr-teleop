// Headset page: sends controller poses to the simulator and draws a live twin of the two arms.
import * as THREE from "three";

const SIDES = ["left", "right"];
const BASE_AHEAD = 0.35; // arm bases in front of the head [m]
const TABLE_BELOW = 0.45; // table surface below the eyes [m]
const STICK_ON = 0.7, STICK_OFF = 0.4; // hysteresis, so one push gives one scale step
const MAX_UNSENT = 4096; // bytes; when the link is behind, newer poses replace older ones
const STATE_TIMEOUT = 1000; // [ms]
const WARN_PULSE_GAP = 600; // [ms]
const GRASP_PULSE_GAP = 800; // [ms]
const BLOCK_PULSE_GAP = 1000; // [ms]
const BLOCK_HOLD = 200; // a block stays up this long after it ends, so that it does not flicker [ms]
const QUIET_BLOCKS = ["table", "bin"]; // part of every grasp: shown as text only
const RESULT_TIME = 3000; // how long "Saved" or "Rejected" stays up [ms]
const FAULT_TIME = 6000; // the same for "Saved, but", which takes longer to read [ms]
// Pulse patterns on both controllers: [start ms, strength, length ms]
const RECORD_PULSES = {
  start: [[0, 1, 70], [170, 1, 70]],
  saved: [[0, 0.6, 40], [110, 0.6, 40], [220, 1, 200]],
  rejected: [[0, 1, 900]],
};
const ASSIST_NAMES = { off: "off", cue: "cues", pull: "cues + pull" };
const CREASE = Math.cos(THREE.MathUtils.degToRad(35));
const VIEW_COLOR = 0xdfe3e5, ROOM_COLOR = 0x2b3136;
const CUE = { good: 0x13a89a, warn: 0xf0a020, bad: 0xe0382c, ready: 0x8dff2f, idle: 0xffffff };

const $ = (id) => document.getElementById(id);
const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };

// ---- scene ----
const renderer = new THREE.WebGLRenderer({ canvas: $("scene"), antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType("local-floor");
const scene = new THREE.Scene();
scene.background = new THREE.Color(VIEW_COLOR);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f94, 2.0));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(0.6, 2, 0.8);
scene.add(sun);
const camera = new THREE.PerspectiveCamera(45, 1, 0.02, 20);
const roomFloor = new THREE.GridHelper(8, 16, 0x5a646b, 0x434c52);
roomFloor.visible = false;
scene.add(roomFloor);

// Everything under `robot` uses robot axes: x forward, y left, z up.
const robot = new THREE.Group();
const AXES = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(
  new THREE.Vector3(0, 0, -1), new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 1, 0)));
const UP = new THREE.Vector3(0, 1, 0);
robot.quaternion.copy(AXES);
scene.add(robot);

// Puts the robot in front of the operator. `yaw` is the heading used by the hand mapping, so both stay parallel.
function placeRobot(yaw, head) {
  robot.quaternion.setFromAxisAngle(UP, yaw).multiply(AXES);
  robot.position.set(head.x - BASE_AHEAD * Math.sin(yaw), head.y - TABLE_BELOW, head.z - BASE_AHEAD * Math.cos(yaw));
  robot.updateMatrixWorld(true);
}

const bodies = [];
const solids = []; // everything a gripper can stand above
const armBodies = { left: [], right: [] };

// Smooth normals inside curved areas, sharp ones across edges.
function creaseNormals(pos) {
  const corners = pos.length / 3, faceN = new Float32Array(pos.length), normals = new Float32Array(pos.length);
  const next = new Int32Array(corners), head = new Map();
  const key = (i) => (Math.round(pos[i] * 1e5) + 65536) + 131072 * ((Math.round(pos[i + 1] * 1e5) + 65536)
    + 131072 * (Math.round(pos[i + 2] * 1e5) + 65536));
  for (let c = 0; c < corners; c += 3) {
    const i = 3 * c;
    const ax = pos[i + 3] - pos[i], ay = pos[i + 4] - pos[i + 1], az = pos[i + 5] - pos[i + 2];
    const bx = pos[i + 6] - pos[i], by = pos[i + 7] - pos[i + 1], bz = pos[i + 8] - pos[i + 2];
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    for (let k = 0; k < 3; k++) {
      faceN[i + 3 * k] = nx; faceN[i + 3 * k + 1] = ny; faceN[i + 3 * k + 2] = nz;
      const id = key(i + 3 * k);
      next[c + k] = head.has(id) ? head.get(id) : -1;
      head.set(id, c + k);
    }
  }
  for (let c = 0; c < corners; c++) {
    const i = 3 * c, x = faceN[i], y = faceN[i + 1], z = faceN[i + 2], len = Math.hypot(x, y, z);
    let sx = 0, sy = 0, sz = 0;
    for (let o = head.get(key(i)); o >= 0; o = next[o]) {
      const u = faceN[3 * o], v = faceN[3 * o + 1], w = faceN[3 * o + 2];
      if (x * u + y * v + z * w >= CREASE * len * Math.hypot(u, v, w)) { sx += u; sy += v; sz += w; }
    }
    const s = Math.hypot(sx, sy, sz) || 1;
    normals[i] = sx / s; normals[i + 1] = sy / s; normals[i + 2] = sz / s;
  }
  return normals;
}

function buildBody({ name, geoms }) {
  const group = new THREE.Object3D();
  const parts = geoms.map((g) => new Float32Array(Uint8Array.from(atob(g.positions), (c) => c.charCodeAt(0)).buffer));
  const total = parts.reduce((n, p) => n + p.length, 0);
  if (!total) return { name, group, material: null };
  const position = new Float32Array(total), normal = new Float32Array(total), color = new Float32Array(total);
  const tint = new THREE.Color();
  let at = 0;
  parts.forEach((part, k) => {
    position.set(part, at);
    normal.set(creaseNormals(part), at);
    const [r, g, b] = geoms[k].color;
    tint.setRGB(r, g, b, THREE.SRGBColorSpace);
    for (let i = 0; i < part.length; i += 3) tint.toArray(color, at + i);
    at += part.length;
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(color, 3));
  const material = new THREE.MeshLambertMaterial({ vertexColors: true });
  group.add(new THREE.Mesh(geometry, material));
  return { name, group, material };
}

async function loadScene() {
  const data = await (await fetch("/scene.json")).json();
  for (const item of data.bodies) {
    const body = buildBody(item);
    robot.add(body.group);
    bodies.push(body);
    const arm = /^(left|right)_link(\d)$/.exec(item.name);
    if (arm && body.material) armBodies[arm[1]].push({ link: Number(arm[2]), material: body.material });
    if (body.material && !/^(left|right)_/.test(item.name)) solids.push(body);
  }
  stateDrawn = false;
}

// ---- operator markers ----
const box = new THREE.BoxGeometry(1, 1, 1);
const ringGeometry = new THREE.TorusGeometry(0.014, 0.0015, 6, 32);
function bar(material, sx, sy, sz, x, y, z) {
  const mesh = new THREE.Mesh(box, material);
  mesh.scale.set(sx, sy, sz);
  mesh.position.set(x, y, z);
  return mesh;
}

// Height of the first upward-facing surface below a point in the robot frame, or -Infinity.
const rayFrom = new THREE.Vector3(), rayDir = new THREE.Vector3(), toBody = new THREE.Quaternion();
function surfaceBelow(p) {
  let nearest = Infinity;
  for (let s = 0; s < solids.length; s++) {
    const { group } = solids[s], tri = group.children[0].geometry.attributes.position.array;
    toBody.copy(group.quaternion).conjugate();
    rayFrom.set(p[0], p[1], p[2]).sub(group.position).applyQuaternion(toBody);
    rayDir.set(0, 0, -1).applyQuaternion(toBody);
    const { x: dx, y: dy, z: dz } = rayDir;
    for (let i = 0; i < tri.length; i += 9) {
      const ax = tri[i + 3] - tri[i], ay = tri[i + 4] - tri[i + 1], az = tri[i + 5] - tri[i + 2];
      const bx = tri[i + 6] - tri[i], by = tri[i + 7] - tri[i + 1], bz = tri[i + 8] - tri[i + 2];
      const hx = dy * bz - dz * by, hy = dz * bx - dx * bz, hz = dx * by - dy * bx;
      const det = ax * hx + ay * hy + az * hz;
      if (det < 1e-12) continue; // seen from behind or edge-on
      const sx = rayFrom.x - tri[i], sy = rayFrom.y - tri[i + 1], sz = rayFrom.z - tri[i + 2];
      const u = (sx * hx + sy * hy + sz * hz) / det;
      if (u < 0 || u > 1) continue;
      const kx = sy * az - sz * ay, ky = sz * ax - sx * az, kz = sx * ay - sy * ax;
      const v = (dx * kx + dy * ky + dz * kz) / det;
      if (v < 0 || u + v > 1) continue;
      const t = (bx * kx + by * ky + bz * kz) / det;
      if (t >= 0 && t < nearest) nearest = t;
    }
  }
  return p[2] - nearest;
}

// Outline of a gripper at the commanded pose, and a small cross on the controller.
const markers = Object.fromEntries(SIDES.map((side) => {
  const material = new THREE.MeshBasicMaterial({ color: CUE.good, transparent: true, opacity: 0.8, depthTest: false });
  const target = new THREE.Group(), hand = new THREE.Group();
  const fingers = [bar(material, 0.008, 0.006, 0.05, 0, 0.035, -0.025), bar(material, 0.008, 0.006, 0.05, 0, -0.035, -0.025)];
  target.add(...fingers, bar(material, 0.008, 0.09, 0.006, 0, 0, -0.05), bar(material, 0.006, 0.006, 0.04, 0, 0, -0.07));
  hand.add(bar(material, 0.05, 0.003, 0.003, 0, 0, 0), bar(material, 0.003, 0.05, 0.003, 0, 0, 0),
    bar(material, 0.003, 0.003, 0.05, 0, 0, 0));
  // Drop line, its foot and the depth tick are one instanced draw; the ring marks the grasp point.
  const cueMaterial = new THREE.MeshBasicMaterial({ color: CUE.idle, transparent: true, opacity: 0.9, depthTest: false });
  const cues = new THREE.Group(), drop = new THREE.InstancedMesh(box, cueMaterial, 3);
  const ring = new THREE.Mesh(ringGeometry, cueMaterial);
  drop.frustumCulled = false; // its bounds change with every state
  cues.add(drop, ring);
  target.visible = hand.visible = cues.visible = false;
  target.renderOrder = hand.renderOrder = cues.renderOrder = 1;
  robot.add(target, cues);
  scene.add(hand);
  return [side, {
    material, target, hand, fingers, cueMaterial, cues, drop, ring, ready: false, surface: 0,
  }];
}));

const assistOn = () => state.assist === "cue" || state.assist === "pull";
const isReady = (arm) => Boolean(assistOn() && arm.engaged && arm.grasp?.aligned && !arm.holding);

const barAt = new THREE.Matrix4();
function setBar(mesh, index, sx, sy, sz, x, y, z) {
  mesh.setMatrixAt(index, barAt.makeScale(sx, sy, sz).setPosition(x, y, z));
}

// Runs once per state message. The line starts between the finger pads, the point that has to reach the tick.
function updateCues(side) {
  const m = markers[side], arm = state.arms[side];
  m.ready = isReady(arm);
  m.cues.visible = Boolean(assistOn() && arm.engaged);
  if (!m.cues.visible) return;
  const grasp = arm.holding ? null : arm.grasp, x = arm.p[0], y = arm.p[1], top = arm.p[2];
  const surface = m.surface = surfaceBelow(arm.p);
  const end = Math.min(top, grasp ? grasp.p[2] : top, Number.isFinite(surface) ? surface : top);
  setBar(m.drop, 0, 0.002, 0.002, Math.max(top - end, 1e-4), x, y, (top + end) / 2);
  setBar(m.drop, 1, 0.012, 0.012, 0.0015, x, y, end === top ? top : Math.max(surface, end));
  if (grasp) {
    setBar(m.drop, 2, 0.003, 0.04, 0.003, x, y, grasp.p[2]);
    m.ring.position.fromArray(grasp.p);
  }
  m.drop.count = grasp ? 3 : 2;
  m.ring.visible = Boolean(grasp);
  m.ring.scale.setScalar(m.ready ? 1.4 : 1);
  m.drop.instanceMatrix.needsUpdate = true;
  m.cueMaterial.color.setHex(m.ready ? CUE.ready : CUE.idle);
}

function updateMarker(side, handState) {
  const m = markers[side], arm = state && state.arms[side];
  m.target.visible = m.hand.visible = Boolean(arm && arm.engaged && arm.target && handState.tracked);
  if (!m.target.visible) return;
  m.hand.position.fromArray(handState.p);
  m.hand.quaternion.fromArray(handState.q);
  const [w, x, y, z] = arm.target.q;
  m.target.position.fromArray(arm.target.p);
  m.target.quaternion.set(x, y, z, w);
  const open = 0.035 * (1 - arm.gripper) + 0.002;
  m.fingers[0].position.y = open;
  m.fingers[1].position.y = -open;
  const level = armLevel(arm), ready = m.ready && level !== "bad";
  const thick = ready ? 0.02 : 0.008;
  m.fingers[0].scale.x = m.fingers[1].scale.x = thick;
  m.fingers[0].scale.y = m.fingers[1].scale.y = ready ? 0.012 : 0.006;
  m.material.opacity = ready ? 1 : 0.8;
  m.material.color.setHex(ready ? CUE.ready : CUE[level]);
}
const clamp = THREE.MathUtils.clamp;

// ---- panels shown in the headset ----
const panels = new THREE.Group();
panels.visible = false;
panels.position.set(0.85, 0, 0.41);
panels.quaternion.copy(AXES).invert();
panels.rotateX(-0.15);
robot.add(panels);

const previewTexture = new THREE.Texture();
previewTexture.colorSpace = THREE.SRGBColorSpace;
previewTexture.generateMipmaps = false;
previewTexture.minFilter = THREE.LinearFilter;
previewTexture.flipY = false;
const previewGeometry = new THREE.PlaneGeometry(0.64, 0.32);
for (let i = 0, uv = previewGeometry.attributes.uv; i < uv.count; i++) uv.setY(i, 1 - uv.getY(i)); // ImageBitmaps arrive top row first
const previewPanel = new THREE.Mesh(previewGeometry, new THREE.MeshBasicMaterial({ map: previewTexture }));
previewPanel.visible = false;
panels.add(previewPanel);

// A canvas shown on a plane; `width` is in metres.
function textPanel(pixelsX, pixelsY, width) {
  const canvas = document.createElement("canvas");
  canvas.width = pixelsX;
  canvas.height = pixelsY;
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.generateMipmaps = false;
  texture.minFilter = THREE.LinearFilter;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, width * pixelsY / pixelsX), new THREE.MeshBasicMaterial({ map: texture }));
  return { mesh, texture, g: canvas.getContext("2d"), key: "" };
}
const FONT = "system-ui, sans-serif";

const statusPanel = textPanel(1152, 592, 0.72);
statusPanel.mesh.position.y = 0.355;
panels.add(statusPanel.mesh);

const PANEL_INK = { good: "#5fd6c9", warn: "#ffc05c", bad: "#ff9a91", none: "#f1f4f5", soft: "#c3cbcf" };
const REC_RED = "#d3271c";
function drawStatusPanel(view) {
  const key = JSON.stringify(view);
  if (key === statusPanel.key) return;
  statusPanel.key = key;
  const { g } = statusPanel;
  g.fillStyle = "#20262a";
  g.fillRect(0, 0, 1152, 592);
  const write = (text, x, y, size, color, weight = 400, align = "left", width = 1088) => {
    g.font = `${weight} ${size}px ${FONT}`;
    g.fillStyle = color;
    g.textAlign = align;
    g.fillText(text, x, y, width);
  };
  const { none, soft } = PANEL_INK;
  write(view.name, 32, 70, 56, PANEL_INK[view.level], 600, "left", 520);
  write(view.recOn ? view.rec : `Recording ${view.rec}`, 1120, 66, 42, view.recOn ? PANEL_INK.bad : soft, 600, "right", 540);
  write(view.reason, 32, 126, 42, none);
  SIDES.forEach((side, i) => {
    write(i ? "Right" : "Left", 32, 190 + 54 * i, 42, soft);
    write(view.arms[side].text, 156, 190 + 54 * i, 42, PANEL_INK[view.arms[side].level], 400, "left", 580);
  });
  write(`Scale ${view.scale}`, 1120, 190, 42, none, 400, "right", 360);
  write(`Latency ${view.latency}`, 1120, 244, 42, none, 400, "right", 360);
  write("Assist", 32, 298, 42, soft);
  write(view.assist, 190, 298, 42, none, 400, "left", 460);
  g.fillStyle = "#4a555b";
  g.fillRect(32, 324, 1088, 2);
  write(view.recordKeys, 32, 382, 46, view.recOn ? PANEL_INK.bad : none, 600);
  write("A: start      B: pause, hold for home", 32, 440, 40, soft);
  write("Grip: move arm      Trigger: close gripper", 32, 494, 40, soft);
  write("Left stick click: assist      Right stick: scale, recentre", 32, 548, 40, soft);
  if (view.recOn) {
    g.strokeStyle = REC_RED;
    g.lineWidth = 14;
    g.strokeRect(7, 7, 1138, 578);
  }
  statusPanel.texture.needsUpdate = true;
}

// Recording label at the far edge of the workspace, turned to the head, close to where the operator looks.
const recordLabel = textPanel(1024, 144, 0.5);
recordLabel.mesh.position.set(0.72, 0, 0.19);
recordLabel.mesh.quaternion.copy(AXES).invert();
recordLabel.mesh.rotateX(-0.24);
recordLabel.mesh.visible = false;
robot.add(recordLabel.mesh);

const NOTE_STYLE = {
  rec: [REC_RED, "#ffffff"], saved: ["#0b6b62", "#ffffff"], rejected: ["#ffc05c", "#20262a"], wait: ["#20262a", "#f1f4f5"],
};
function drawRecordLabel(note) {
  recordLabel.mesh.visible = Boolean(note) && renderer.xr.isPresenting;
  if (!recordLabel.mesh.visible) return;
  const key = `${note.kind} ${note.text}`;
  if (key === recordLabel.key) return;
  recordLabel.key = key;
  const { g } = recordLabel, [back, ink] = NOTE_STYLE[note.kind], dot = note.kind === "rec" ? 88 : 0;
  g.fillStyle = back;
  g.fillRect(0, 0, 1024, 144);
  g.font = `600 88px ${FONT}`;
  const size = Math.max(48, Math.floor(88 * Math.min(1, (960 - dot) / g.measureText(note.text).width)));
  g.font = `600 ${size}px ${FONT}`;
  g.fillStyle = ink;
  g.textAlign = "left";
  g.textBaseline = "middle";
  const width = Math.min(960 - dot, g.measureText(note.text).width), x = (1024 - width - dot) / 2;
  if (dot) {
    g.beginPath();
    g.arc(x + 32, 72, 32, 0, 2 * Math.PI);
    g.fill();
  }
  g.fillText(note.text, x + dot, 76, 960 - dot);
  recordLabel.texture.needsUpdate = true;
}

// ---- state from the simulator ----
let state = null, config = null, stateAt = 0, connection = "connecting", rejected = "", dirty = true;
let stateDrawn = true; // the newest state is put into the scene when the next frame is drawn
let shownLatency = "no data", latencyAt = 0;

const loudBlock = (arm) => Boolean(arm.blocked) && !QUIET_BLOCKS.includes(arm.blocked);
const armLevel = (arm) => (!arm.engaged ? "none" : arm.unreachable ? "bad"
  : arm.at_limit.length || arm.singular || arm.slip || arm.contact || loudBlock(arm) ? "warn" : "good");
function armStatus(arm) {
  if (!arm) return { level: "none", text: "no data" };
  const notes = [];
  if (loudBlock(arm)) notes.push(`blocked: ${arm.blocked}`);
  if (arm.contact) notes.push("pressing on something");
  if (arm.unreachable) notes.push("out of reach");
  if (arm.at_limit.length) notes.push(`joint ${arm.at_limit.join(", ")} at limit`);
  if (arm.singular) notes.push("near singular");
  if (arm.slip && !arm.contact) notes.push("hand too far ahead");
  if (arm.blocked && !loudBlock(arm)) notes.push(`blocked: ${arm.blocked}`);
  if (arm.holding) notes.unshift("holding");
  else if (isReady(arm)) notes.unshift("ready to close");
  const text = !arm.engaged ? (arm.holding ? "released, holding" : "released")
    : notes.slice(0, 2).join(", ") || "following"; // two fit the panel
  return { level: armLevel(arm), text };
}

// What the recording label says, or null. A result gives way to the next recording.
let result = null, resultUntil = 0;
function recordNote(rec, lost) {
  if (!rec) return null;
  if (rec.on) return lost ? { kind: "rejected", text: "Recording: no data" } : { kind: "rec", text: `REC ${recordTime(rec)}` };
  if (result && performance.now() < resultUntil) return result;
  return rec.saving && !lost ? { kind: "wait", text: "Saving" } : null;
}
function recordTime(rec) {
  const s = Math.floor(rec.seconds ?? rec.frames / (config?.timing?.record_hz ?? 30));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function recordEvents(before, now) {
  if (!before || !now) return;
  let pattern = null;
  if (now.last && now.last.n > (before.last?.n ?? 0)) {
    const { result: kind, reason } = now.last, saved = kind === "saved";
    const text = saved ? (reason ? "Saved, but" : `Saved, ${now.episodes} episode${now.episodes === 1 ? "" : "s"}`) : kind === "rejected" ? "Rejected" : "Discarded";
    result = { kind: saved ? "saved" : "rejected", text: text + (reason ? `: ${reason}` : "") };
    pattern = saved ? "saved" : "rejected";
  } else if (now.error && now.error !== before.error) {
    result = { kind: "rejected", text: `Recording error: ${now.error}` };
    pattern = "rejected";
  }
  if (pattern) resultUntil = performance.now() + (pattern === "saved" && now.last.reason ? FAULT_TIME : RESULT_TIME);
  if (now.on && !before.on) {
    result = null;
    pattern = "start";
  }
  if (pattern && renderer.xr.isPresenting) pulseBoth(RECORD_PULSES[pattern]);
}

const STATE_LEVEL = { idle: "none", ready: "good", paused: "warn", resetting: "warn", fault: "bad" };
function describe() {
  const now = performance.now();
  const lost = rejected ? ["Not in control", rejected]
    : connection !== "open" ? ["Not connected", "trying to reach the simulator again"]
      : !state ? ["Connected", "waiting for the simulator"]
        : now - stateAt > STATE_TIMEOUT ? ["No data", "the simulator stopped sending"] : null;
  if (state && now - latencyAt > 500) {
    latencyAt = now;
    shownLatency = state.latency_ms == null ? "no data" : `${Math.round(state.latency_ms)} ms`;
  }
  const rec = state && state.rec;
  return {
    name: lost ? lost[0] : state.state[0].toUpperCase() + state.state.slice(1),
    reason: lost ? lost[1] : state.reason,
    level: lost ? (state || rejected ? "bad" : "none") : STATE_LEVEL[state.state] || "none",
    recOn: Boolean(rec && rec.on),
    rec: !rec ? "no data" : rec.on ? `REC ${recordTime(rec)}` : rec.error ? `error: ${rec.error}`
      : rec.saving ? "saving" : `off, ${rec.episodes} saved`,
    recordKeys: rec && rec.on ? "X: save, Y: discard"
      : `${rec && rec.available === false ? "Recording not available" : "X: start recording"}      Y: reset objects`,
    note: recordNote(rec, Boolean(lost)),
    task: state?.task ?? "",
    assist: ASSIST_NAMES[state?.assist] ?? "no data",
    scale: state ? `${state.scale.toFixed(2)}×` : "no data",
    latency: lost ? "no data" : shownLatency,
    arms: { left: armStatus(!lost && state.arms.left), right: armStatus(!lost && state.arms.right) },
  };
}

let view = null;
function showStatus() {
  view = describe();
  drawRecordLabel(view.note);
  if (renderer.xr.isPresenting) {
    drawStatusPanel(view);
    return;
  }
  setText($("state-name"), view.name);
  setText($("state-reason"), view.reason);
  $("state").dataset.level = view.level;
  setText($("rec"), view.rec);
  $("rec").classList.toggle("on", view.recOn);
  $("view").classList.toggle("recording", view.recOn);
  const note = view.note && view.note.kind !== "rec" ? view.note : null; // the header already shows the time
  $("note").dataset.kind = note ? note.kind : "";
  setText($("note"), note ? note.text : "");
  setText($("task"), view.task);
  setText($("assist"), view.assist);
  setText($("scale"), view.scale);
  setText($("latency"), view.latency);
  for (const side of SIDES) {
    setText($(`arm-${side}`), view.arms[side].text);
    $(`arm-${side}`).dataset.level = view.arms[side].level;
  }
}

function applyState() {
  const flat = state.bodies;
  for (let b = 0; b < bodies.length && 7 * b + 6 < flat.length; b++) {
    const i = 7 * b, { group } = bodies[b];
    group.position.set(flat[i], flat[i + 1], flat[i + 2]);
    group.quaternion.set(flat[i + 4], flat[i + 5], flat[i + 6], flat[i + 3]);
  }
  for (const side of SIDES) {
    const arm = state.arms[side];
    updateCues(side);
    for (const { link, material } of armBodies[side]) {
      const cue = !arm.engaged ? 0 : arm.unreachable ? CUE.bad : arm.at_limit.includes(link) ? CUE.warn
        : link >= 6 ? CUE.good : 0;
      material.emissive.setHex(cue).multiplyScalar(0.45);
    }
  }
  dirty = true;
}

// The obstacle shown for each arm. It gives way at once to one that matters more, otherwise after BLOCK_HOLD.
const blocks = Object.fromEntries(SIDES.map((side) => [side, { blocked: null, at: 0 }]));
function steadyBlock(side, blocked = null) {
  const held = blocks[side], over = stateAt - held.at > BLOCK_HOLD;
  if (over || (blocked && (blocked === held.blocked || !loudBlock(held)))) {
    held.blocked = blocked;
    if (blocked) held.at = stateAt;
  }
  return held.blocked;
}

let lastState = null, feltArms = null; // feltArms: the arm states the hands were last told about
function onState(next) {
  const before = lastState;
  state = lastState = next;
  stateAt = performance.now();
  stateDrawn = false;
  for (const side of SIDES) next.arms[side].blocked = steadyBlock(side, next.arms[side].blocked);
  if (next.timing && lastFrameTime) delays.down.push(stateAt - 1000 * next.timing.sent);
  recordEvents(before?.rec, next.rec);
  if (!before || !renderer.xr.isPresenting) {
    feltArms = next.arms;
    return;
  }
  // The server takes a new heading when the operator starts, continues or recentres.
  if (next.yaw !== before.yaw || (next.state === "ready" && before.state !== "ready")) placeRobot(next.yaw, pressHead);
  if (next.state === "fault" && before.state !== "fault") SIDES.forEach((side) => pulse(side, 1, 500));
  if (stateAt < patternUntil) return; // arm pulses wait, so that they do not blur the recording pattern
  for (const side of SIDES) {
    const a = feltArms[side], b = next.arms[side], hand = hands[side];
    const onset = (b.unreachable && !a.unreachable) || (b.singular && !a.singular) || (b.contact && !a.contact)
      || b.at_limit.some((joint) => !a.at_limit.includes(joint));
    if (b.holding && !a.holding && stateAt - hand.heldAt > GRASP_PULSE_GAP) {
      hand.heldAt = stateAt;
      pulse(side, 1, 110);
    } else if (b.engaged && onset && stateAt - hand.warnedAt > WARN_PULSE_GAP) {
      hand.warnedAt = stateAt;
      pulse(side, 0.9, 140);
    } else if (b.engaged && loudBlock(b) && !loudBlock(a) && stateAt - hand.blockedAt > BLOCK_PULSE_GAP) {
      hand.blockedAt = stateAt;
      pulse(side, 0.4, 60);
    } else if (assistOn() && b.engaged && b.grasp?.aligned && !a.grasp?.aligned && !b.holding
      && stateAt - hand.alignedAt > GRASP_PULSE_GAP) {
      hand.alignedAt = stateAt;
      pulse(side, 0.7, 25);
    } else if (b.engaged && !a.engaged) pulse(side, 0.5, 40);
  }
  feltArms = next.arms;
}

// ---- camera previews: one decode at a time, only the newest waits ----
let waitingPreview = null, decoding = false, bitmap = null;
async function onPreview(blob) {
  waitingPreview = blob;
  if (decoding) return;
  decoding = true;
  while (waitingPreview) {
    const next = waitingPreview;
    waitingPreview = null;
    try {
      const old = bitmap;
      bitmap = await createImageBitmap(next);
      previewTexture.image = bitmap;
      if (old) old.close();
      if (renderer.xr.isPresenting) {
        previewTexture.needsUpdate = true;
        previewPanel.visible = true;
      } else {
        $("preview").getContext("2d").drawImage(bitmap, 0, 0, 960, 480);
        $("preview-empty").hidden = true;
      }
    } catch (error) {
      console.warn("preview skipped", error);
    }
  }
  decoding = false;
}

// ---- connection ----
let socket = null, role = "viewer", seq = 0;
function connect() {
  const old = socket;
  const ws = socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  if (old) old.close();
  connection = "connecting";
  ws.binaryType = "arraybuffer";
  ws.onopen = () => ws.send(JSON.stringify({ type: "hello", role, name: role === "pose" ? "headset" : "browser" }));
  ws.onmessage = (event) => {
    if (ws !== socket) return;
    if (typeof event.data !== "string") {
      if (new Uint8Array(event.data, 0, 1)[0] === 1) onPreview(new Blob([new Uint8Array(event.data, 1)], { type: "image/jpeg" }));
      return;
    }
    const msg = JSON.parse(event.data);
    if (msg.type === "ping") ws.send(JSON.stringify({ type: "pong", t_server: msg.t_server, t: performance.now() / 1000 }));
    else if (msg.type === "state") onState(msg);
    else if (msg.type === "welcome") {
      connection = "open";
      rejected = "";
      config = msg.cfg;
      showHeadsetHelp();
    } else if (msg.type === "rejected") rejected = msg.reason;
  };
  ws.onclose = () => {
    if (ws !== socket) return;
    if (connection === "open" && renderer.xr.isPresenting) SIDES.forEach((side) => pulse(side, 1, 500));
    connection = "closed";
    setTimeout(() => { if (ws === socket) connect(); }, rejected ? 3000 : 1000);
  };
}

// ---- headset input ----
const makeHand = () => ({ tracked: false, p: [0, 0, 0], q: [0, 0, 0, 1], grip: 0, trigger: 0 });
const hands = Object.fromEntries(SIDES.map((side) => [side, { gamepad: null, warnedAt: 0, blockedAt: 0, alignedAt: 0, heldAt: 0 }]));
const message = {
  type: "frame", seq: 0, t: 0, head: null, hands: { left: makeHand(), right: makeHand() }, buttons: [],
};
const headPose = { p: [0, 0, 0], q: [0, 0, 0, 1] };
const pressHead = new THREE.Vector3(); // head position when A or the stick was last pressed
let recentreHeld = false, stick = 0, placed = false, pauseOnce = false;

function pulse(side, strength, ms) {
  const actuator = hands[side].gamepad?.hapticActuators?.[0];
  if (actuator) actuator.pulse(strength, ms)?.catch?.(() => {});
}

let patternUntil = 0;
function pulseBoth(pattern) {
  const [start, , length] = pattern[pattern.length - 1];
  patternUntil = performance.now() + start + length;
  for (const [delay, strength, ms] of pattern) setTimeout(() => SIDES.forEach((side) => pulse(side, strength, ms)), delay);
}

function copyPose(transform, out) {
  const { position: p, orientation: q } = transform;
  out.p[0] = p.x; out.p[1] = p.y; out.p[2] = p.z;
  out.q[0] = q.x; out.q[1] = q.y; out.q[2] = q.z; out.q[3] = q.w;
}

const look = new THREE.Vector3(), lookTurn = new THREE.Quaternion();
function localYaw() {
  lookTurn.fromArray(headPose.q);
  look.set(0, 0, -1).applyQuaternion(lookTurn);
  if (Math.hypot(look.x, look.z) < 0.3) look.set(0, look.y < 0 ? 1 : -1, 0).applyQuaternion(lookTurn);
  return Math.atan2(-look.x, -look.z);
}

function readInput(frame, session, space) {
  const viewer = frame.getViewerPose(space);
  message.head = viewer ? headPose : null;
  if (viewer) copyPose(viewer.transform, headPose);
  message.hands.left.tracked = message.hands.right.tracked = false;
  hands.left.gamepad = hands.right.gamepad = null;
  const buttons = message.buttons;
  buttons.length = 0;

  for (const source of session.inputSources) {
    const side = source.handedness, pad = source.gamepad;
    if (!(side in hands) || source.targetRayMode !== "tracked-pointer" || !source.gripSpace || !pad || source.hand) continue;
    const out = message.hands[side], pose = frame.getPose(source.gripSpace, space);
    hands[side].gamepad = pad;
    if (pose) copyPose(pose.transform, out);
    out.tracked = Boolean(pose) && !pose.emulatedPosition;
    out.trigger = pad.buttons[0]?.value ?? 0;
    out.grip = pad.buttons[1]?.value ?? 0;
    const first = pad.buttons[4]?.pressed, second = pad.buttons[5]?.pressed;
    if (side === "left") {
      if (first) buttons.push("record");
      if (second) buttons.push("scene_reset");
      if (pad.buttons[3]?.pressed) buttons.push("assist");
    } else {
      if (first) buttons.push("arm");
      if (second) buttons.push("pause");
      if (pad.buttons[3]?.pressed) buttons.push("recenter");
      const y = pad.axes[3] ?? 0; // up is negative
      if (Math.abs(y) > STICK_ON) stick = Math.sign(y);
      else if (Math.abs(y) < STICK_OFF) stick = 0;
      if (stick) buttons.push(stick < 0 ? "scale_up" : "scale_down");
    }
  }
  if (pauseOnce) {
    if (!buttons.includes("pause")) buttons.push("pause");
    pauseOnce = false;
  }
  const held = buttons.includes("arm") || buttons.includes("recenter");
  if (viewer && held && !recentreHeld) pressHead.fromArray(headPose.p);
  recentreHeld = held;
  if (viewer && !placed) {
    placed = true;
    pressHead.fromArray(headPose.p);
    placeRobot(localYaw(), pressHead); // a first guess; pressing A sets the final place
  }
}

// ---- delay between the hand and the arm, measured on the page's own clock ----
const HISTORY = 256; // sent frames remembered; far more than are ever on their way
const REPORT_PERIOD = 1000; // [ms]
const sentFrames = Array.from({ length: HISTORY }, () => ({ seq: -1, t: 0, shown: 0 }));
// Per drawn frame [ms]. shown: display time of the arm minus that of the hand pose it follows. sent: the same from
// the moment the pose was sent. ahead: time left until the display when the frame starts. down: from the simulator
// to the page, plus the unknown clock difference. wait: from there to the start of the frame that draws the state.
// work: script time of the frame, without the GPU.
const delays = { shown: [], sent: [], ahead: [], frame: [], work: [], down: [], wait: [] };
let reportAt = 0, lastFrameTime = 0;

function clearDelays() {
  for (const list of Object.values(delays)) list.length = 0;
}
function stopDelays() {
  clearDelays();
  reportAt = lastFrameTime = 0;
}

const hasDisplayTime = (frame, time) => Math.abs(frame.predictedDisplayTime - time) < 250;
const displayTime = (frame, time) => (hasDisplayTime(frame, time) ? frame.predictedDisplayTime : time);

function measureFrame(time, shown, began) {
  delays.ahead.push(shown - began);
  if (lastFrameTime) delays.frame.push(time - lastFrameTime);
  lastFrameTime = time;
  const timing = state?.timing;
  if (!timing || began - stateAt > STATE_TIMEOUT) return;
  delays.wait.push(began - stateAt);
  const pose = sentFrames[timing.seq % HISTORY];
  if (pose?.seq !== timing.seq || pose.t !== timing.t) return; // the pose came from another client
  delays.shown.push(shown - pose.shown);
  delays.sent.push(shown - 1000 * pose.t);
}

function delayReport(session, frame, time) {
  const report = { rate: session.frameRate ?? 0, rate_max: Math.max(0, ...(session.supportedFrameRates ?? [])) };
  report.predicted = Number(hasDisplayTime(frame, time));
  const { frame: gaps } = delays;
  for (const [name, list] of Object.entries(delays)) {
    if (!list.length) continue;
    const sorted = Float64Array.from(list).sort();
    report[`${name}_mean`] = Math.round(10 * sorted.reduce((sum, x) => sum + x, 0) / sorted.length) / 10;
    report[`${name}_p50`] = Math.round(10 * sorted[Math.floor(0.5 * sorted.length)]) / 10;
    report[`${name}_p95`] = Math.round(10 * sorted[Math.floor(0.95 * sorted.length)]) / 10;
  }
  report.frames = gaps.length;
  report.dropped = gaps.reduce((n, gap) => n + Math.max(0, Math.round(gap / report.frame_p50) - 1), 0);
  return report;
}

function sendFrame(shown) {
  message.seq = ++seq;
  if (connection !== "open" || role !== "pose" || socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > MAX_UNSENT) return;
  message.t = performance.now() / 1000;
  socket.send(JSON.stringify(message));
  delete message.page; // the delay report goes out once
  Object.assign(sentFrames[seq % HISTORY], { seq, t: message.t, shown });
}

// ---- session ----
async function enter() {
  const mode = $("mode").value;
  try {
    const session = await navigator.xr.requestSession(mode, { requiredFeatures: ["local-floor"] });
    scene.background = mode === "immersive-ar" ? null : new THREE.Color(ROOM_COLOR);
    roomFloor.visible = mode === "immersive-vr";
    await renderer.xr.setSession(session);
  } catch (error) {
    explain(`The headset did not start the session: ${error.message}`);
  }
}

renderer.xr.addEventListener("sessionstart", () => {
  const session = renderer.xr.getSession();
  placed = false;
  stopDelays();
  panels.visible = true;
  role = "pose";
  connect();
  if (session.supportedFrameRates?.includes(90)) session.updateTargetFrameRate(90).catch(() => {});
  // Hand coordinates jump when the headset view is reset, so make the operator start again.
  renderer.xr.getReferenceSpace().addEventListener("reset", () => { pauseOnce = true; });
});

renderer.xr.addEventListener("sessionend", () => {
  role = "viewer";
  rejected = "";
  connect();
  panels.visible = roomFloor.visible = recordLabel.mesh.visible = false;
  for (const side of SIDES) markers[side].target.visible = markers[side].hand.visible = false;
  scene.background = new THREE.Color(VIEW_COLOR);
  robot.position.set(0, 0, 0);
  robot.quaternion.copy(AXES);
  resize();
});

let statusAt = 0;
renderer.setAnimationLoop((time, frame) => {
  const began = performance.now(), session = renderer.xr.getSession();
  const worn = Boolean(frame && session && session.visibilityState === "visible");
  if (worn) {
    const shown = displayTime(frame, time);
    if (!reportAt) reportAt = time;
    if (time - reportAt > REPORT_PERIOD && delays.frame.length) {
      message.page = delayReport(session, frame, time);
      clearDelays();
      reportAt = time;
    }
    readInput(frame, session, renderer.xr.getReferenceSpace());
    sendFrame(shown); // before any drawing work, so that the pose leaves early
    measureFrame(time, shown, began);
  } else if (lastFrameTime) stopDelays();
  if (!stateDrawn && state) {
    stateDrawn = true;
    applyState();
  }
  if (frame && session) {
    for (const side of SIDES) updateMarker(side, message.hands[side]);
    dirty = true;
  }
  if (time - statusAt > 100) {
    statusAt = time;
    showStatus();
  }
  if (dirty) renderer.render(scene, camera);
  dirty = false;
  if (worn) delays.work.push(performance.now() - began);
});

// ---- desktop camera ----
const HOME_VIEW = { azimuth: 2.6, height: 0.55, distance: 1.55, x: 0.28, y: 0, z: 0.12 };
const orbit = { ...HOME_VIEW };
function aim() {
  const flat = orbit.distance * Math.cos(orbit.height);
  // robot (x, y, z) is (-y, z, -x) here
  camera.position.set(-(orbit.y + flat * Math.sin(orbit.azimuth)), orbit.z + orbit.distance * Math.sin(orbit.height),
    -(orbit.x + flat * Math.cos(orbit.azimuth)));
  camera.lookAt(-orbit.y, orbit.z, -orbit.x);
  dirty = true;
}
function resize() {
  if (renderer.xr.isPresenting) return;
  const { clientWidth: w, clientHeight: h } = $("view");
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.fov = w > h ? 45 : 60;
  camera.updateProjectionMatrix();
  aim();
}
const canvas = $("scene");
canvas.addEventListener("pointerdown", (e) => canvas.setPointerCapture(e.pointerId));
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointermove", (e) => {
  if (!e.buttons) return;
  if (e.buttons & 1 && !e.shiftKey) {
    orbit.azimuth -= 0.006 * e.movementX;
    orbit.height = clamp(orbit.height + 0.006 * e.movementY, 0.05, 1.5);
  } else {
    const step = 0.0012 * orbit.distance, s = Math.sin(orbit.azimuth), c = Math.cos(orbit.azimuth);
    orbit.x += step * e.movementX * s;
    orbit.y -= step * e.movementX * c;
    orbit.z += step * e.movementY;
  }
  aim();
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  orbit.distance = clamp(orbit.distance * Math.exp(0.001 * e.deltaY), 0.4, 5);
  aim();
}, { passive: false });
canvas.addEventListener("dblclick", () => { Object.assign(orbit, HOME_VIEW); aim(); });
new ResizeObserver(resize).observe($("view"));

// ---- headset help ----
let modes = [];
function explain(text) {
  setText($("headset-why"), text);
  $("headset").hidden = false;
}
function showHeadsetHelp() {
  const port = config.server.http_port, tls = config.server.https_port;
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  const host = local ? "<address of this computer>" : location.hostname;
  setText($("usb-command"), `adb reverse tcp:${port} tcp:${port}`);
  setText($("usb-url"), `http://localhost:${port}`);
  $("usb-url").href = `http://localhost:${port}`;
  $("wifi").hidden = !tls;
  setText($("wifi-url"), `https://${host}:${tls}`);
  if (!local) $("wifi-url").href = `https://${host}:${tls}`;
}
async function checkHeadset() {
  if (navigator.xr) {
    for (const mode of ["immersive-vr", "immersive-ar"]) {
      if (await navigator.xr.isSessionSupported(mode).catch(() => false)) modes.push(mode);
    }
  }
  for (const option of $("mode").options) option.disabled = !modes.includes(option.value);
  if (modes.length) $("mode").value = modes[0];
  $("enter").disabled = $("mode").disabled = !modes.length;
  if (modes.length) return;
  explain(!window.isSecureContext ? "The browser allows VR only on a secure page, and this address is not one. Use one of these:"
    : "This browser has no VR headset. To control the arms:");
}
$("enter").addEventListener("click", enter);

checkHeadset();
connect();
loadScene().catch((error) => { $("hint").textContent = `The 3D scene did not load: ${error.message}. Reload the page.`; });
resize();
