"""Builds the two-arm MuJoCo scene from the vendored single-arm Piper model."""

from functools import cache
from pathlib import Path

import mujoco
import numpy as np

from .tasks import (
    BIN_HALF,
    BIN_HEIGHT,
    BIN_XY,
    BLOCK_HALF,
    CUBE_HALF,
    CUBES,
    HANDLE_HALF,
    HANDLE_Y,
    PLATFORM_HALF,
    PLATFORM_XY,
    TRAY_HALF,
    TRAY_XY,
)  # fmt: skip

PIPER_XML = Path(__file__).parent / "assets" / "agilex_piper" / "piper.xml"
ARMS = ("left", "right")
TCP_OFFSET = 0.12  # link6 origin to the centre of the finger pads [m]
GRIPPER_MAX = 0.035  # travel of one finger [m]
# Joint speed ratings from the AgileX Piper manual [rad/s]
JOINT_SPEED = np.radians([180, 195, 180, 225, 225, 225])
PAD_RECESS = 0.0005  # finger shapes stay this far behind the pads, so that only the pads grasp [m]


def _look_at(pos, target) -> list[float]:
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x = np.array([0, -1.0, 0]) if np.linalg.norm(x) < 1e-6 else x / np.linalg.norm(x)
    return [*x, *np.cross(z, x)]


@cache
def link_points() -> dict[str, np.ndarray]:
    """Vertices of the drawn meshes of each link, in the link frame."""
    model, rot, links = mujoco.MjModel.from_xml_path(str(PIPER_XML)), np.empty(9), {}
    for body in range(1, model.nbody):
        points = []
        for g in np.flatnonzero((model.geom_bodyid == body) & (model.geom_group == 2)):
            mesh = model.mesh(model.geom_dataid[g])
            mujoco.mju_quat2Mat(rot, model.geom_quat[g])
            points.append(model.geom_pos[g] + model.mesh_vert[mesh.vertadr[0] :][: mesh.vertnum[0]] @ rot.reshape(3, 3).T)
        links[model.body(body).name] = np.vstack(points)
    for finger in ("link7", "link8"):
        links[finger][:, 2] = np.minimum(links[finger][:, 2], -PAD_RECESS)
    return links


def _cover(arm: mujoco.MjSpec) -> None:
    """Replace the vendored collision capsules by the convex hull of each drawn link. The finger pads stay as they are."""
    for link, points in link_points().items():
        body, name = arm.body(link), f"{link}_hull"
        for geom in list(body.geoms):
            if geom.contype and geom.type != mujoco.mjtGeom.mjGEOM_BOX:
                arm.delete(geom)
        arm.add_mesh(name=name, uservert=points.ravel())
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, group=3)


def _arm(cfg) -> mujoco.MjSpec:
    arm = mujoco.MjSpec.from_file(str(PIPER_XML))
    for key in list(arm.keys):
        arm.delete(key)
    _cover(arm)
    link6 = arm.body("link6")
    link6.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.004] * 3, group=4)
    link6.add_camera(name="wrist", pos=[0.075, 0, 0.02], xyaxes=[0, 1, 0, 0.90, 0, 0.44], fovy=70)
    for finger in ("link7", "link8"):
        for geom in arm.body(finger).geoms:
            if geom.contype:
                geom.friction = [1.5, 0.02, 0.001]
                geom.condim = 4
    gripper = arm.actuator("gripper")
    gripper.gainprm[0] = cfg.scene.gripper_kp
    gripper.biasprm[1] = -cfg.scene.gripper_kp
    gripper.biasprm[2] = -2 * np.sqrt(cfg.scene.gripper_kp * 0.05)
    gripper.forcerange = [-cfg.scene.gripper_force, cfg.scene.gripper_force]
    return arm


def _box(body, name: str, size, pos=(0, 0, 0), rgba=(0.5, 0.5, 0.5, 1), mass: float | None = None) -> None:
    geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgba)
    if mass is not None:
        geom.mass, geom.friction, geom.condim = mass, [1.0, 0.02, 0.001], 4


def _free(world, name: str, pos):
    body = world.add_body(name=name, pos=pos)
    body.add_freejoint(name=name)
    return body


def _bin(world) -> None:
    body, w, h, t, green = world.add_body(name="bin", pos=[*BIN_XY, 0]), BIN_HALF, BIN_HEIGHT / 2, 0.004, [0.30, 0.55, 0.40, 1]
    _box(body, "bin_floor", [w, w, 0.002], [0, 0, 0.002], green)
    for i, (x, y) in enumerate([(w, 0), (-w, 0), (0, w), (0, -w)]):
        _box(body, f"bin_wall{i}", [t, w + t, h] if x else [w + t, t, h], [x, y, h], green)


def _cubes(world) -> None:
    for name, (xy, rgba) in CUBES.items():
        _box(_free(world, name, [*xy, CUBE_HALF]), name, [CUBE_HALF] * 3, rgba=rgba, mass=0.05)


def _platform(world) -> None:
    platform = world.add_body(name="platform", pos=[*PLATFORM_XY, 0])
    _box(platform, "platform", PLATFORM_HALF, [0, 0, PLATFORM_HALF[2]], [0.30, 0.55, 0.40, 1])


def _tray(world) -> None:
    tray = _free(world, "tray", [*TRAY_XY, 0])
    _box(tray, "tray_plate", TRAY_HALF, [0, 0, TRAY_HALF[2]], [0.85, 0.75, 0.35, 1], 0.12)
    for name, y in (("left_handle", HANDLE_Y), ("right_handle", -HANDLE_Y)):
        _box(tray, name, HANDLE_HALF, [0, y, 2 * TRAY_HALF[2] + HANDLE_HALF[2]], [0.20, 0.45, 0.80, 1], 0.02)
    _box(_free(world, "block", [*TRAY_XY, 2 * TRAY_HALF[2] + BLOCK_HALF]), "block", [BLOCK_HALF] * 3, rgba=[0.85, 0.15, 0.12, 1], mass=0.03)


def build_model(cfg, objects: bool = True) -> mujoco.MjModel:
    """With objects=False the model holds only what the IK needs: arms, table and the fixed objects."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 1.0 / cfg.timing.physics_hz
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.ambient = [0.35] * 3
    spec.visual.headlight.diffuse = [0.45] * 3
    world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.75, 0.80, 0.85], rgb2=[0.35, 0.40, 0.45], width=256, height=256,
    )
    world.add_light(pos=[0.3, 0.6, 1.8], dir=[0, -0.3, -1], diffuse=[0.5] * 3)
    world.add_geom(name="table", type=box, size=[0.45, 0.70, 0.02], pos=[0.33, 0, -0.02], rgba=[0.62, 0.52, 0.42, 1])

    for sign, name in zip((1, -1), ARMS):
        y = sign * cfg.scene.arm_spacing / 2
        world.add_geom(
            name=f"{name}_pedestal", type=box, size=[0.06, 0.06, cfg.scene.arm_height / 2],
            pos=[-0.01, y, cfg.scene.arm_height / 2], rgba=[0.25, 0.27, 0.30, 1],
        )
        spec.attach(_arm(cfg), prefix=f"{name}_", frame=world.add_frame(pos=[0, y, cfg.scene.arm_height]))

    fixed, movable = {"cubes": (_bin, _cubes), "tray": (_platform, _tray)}[cfg.scene.task]
    fixed(world)
    if objects:
        movable(world)

    for name, pos, target, fovy in (
        ("overhead", [0.95, 0, 0.75], [0.28, 0, 0.05], 50),
        ("operator", [-0.45, 0, 0.75], [0.40, 0, 0.02], 55),
    ):
        world.add_camera(name=name, pos=pos, xyaxes=_look_at(pos, target), fovy=fovy)
    return spec.compile()


class ArmIndex:
    """Addresses of one arm inside a model."""

    def __init__(self, model: mujoco.MjModel, name: str):
        self.name = name
        joints = [model.joint(f"{name}_joint{i}") for i in range(1, 9)]
        self.q = np.array([j.qposadr[0] for j in joints[:6]])
        self.v = np.array([j.dofadr[0] for j in joints[:6]])
        self.finger_q = np.array([j.qposadr[0] for j in joints[6:]])
        self.finger_v = np.array([j.dofadr[0] for j in joints[6:]])
        self.act = np.array([model.actuator(f"{name}_joint{i}").id for i in range(1, 7)])
        self.gripper_act = model.actuator(f"{name}_gripper").id
        self.site = model.site(f"{name}_tcp").id
        self.range = np.array([j.range for j in joints[:6]])


def touch_groups(model: mujoco.MjModel) -> np.ndarray:
    """Per shape: 1 left arm, 2 right arm, 4 table, 0 anything else. A touching pair adds up to 3 (arms) or over 4 (table)."""
    owner = [model.body(b).name.split("_")[0] for b in model.geom_bodyid]
    groups = np.array([ARMS.index(o) + 1 if o in ARMS else 0 for o in owner])
    groups[model.geom("table").id] = 4
    return groups


def home_qpos(model: mujoco.MjModel, cfg) -> np.ndarray:
    q = model.qpos0.copy()
    for name in ARMS:
        arm = ArmIndex(model, name)
        q[arm.q] = cfg.scene.home
        q[arm.finger_q] = [GRIPPER_MAX, -GRIPPER_MAX]
    return q
