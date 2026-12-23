# Piper VR teleop

Control two simulated AgileX Piper arms in MuJoCo with a Meta Quest, through the headset's own browser (WebXR). Episodes are recorded as a LeRobot dataset at 30 fps. Scripted or recorded hand motion can be replayed through the same connection, so everything also runs without a headset.

Demo video (2:29): [docs/demo.mp4](docs/demo.mp4)

- [Design, limitations and next steps](docs/DESIGN_AND_NEXT_STEPS.md)
- [Training a small policy on the recorded takes](docs/POLICY_STUDY.md)

## Setup

You need Linux with a GPU driver that supports EGL, [uv](https://docs.astral.sh/uv/) and about 2 GB of disk. For VR: a Meta Quest with controllers, developer mode, and `adb` for USB.

```bash
cd piper-vr-teleop
uv sync
```

## Run without a headset

```bash
uv run piper-teleop run                  # terminal 1: the simulation, with a window
uv run piper-teleop replay pick_place    # terminal 2: also circle, fast, limits
```

<http://localhost:8765> shows the scene in a browser. Ctrl-C stops the simulation and writes a report to `runs/<date_time>/`: tracking error, latency, IK failures and joint-limit hits. The hand motion is saved there too and can be replayed:

```bash
uv run piper-teleop replay runs/<date_time>/session.jsonl
```

There is a second task, carrying a tray with both hands:

```bash
uv run piper-teleop run --set scene.task=tray
uv run piper-teleop replay tray
```

`--set scene.randomize=0.03` starts the objects up to 3 cm from their usual place.

## Run with a Quest 3

```bash
uv run piper-teleop run
adb reverse tcp:8765 tcp:8765    # in a second terminal
```

Open `http://localhost:8765` in the Quest browser and press **Enter VR**. Face the way that should be "forward", keep both grips open and press **A**. Then squeeze a grip to move that arm.

Over Wi-Fi, use `https://<computer address>:8766` and accept the certificate warning. There is no login, so only do this on a network you trust.

| control | action |
| --- | --- |
| Grip, hold | Clutch: that arm follows the hand. Release to reposition the hand. |
| Trigger | Closes the gripper in proportion. After re-engaging it takes over once the trigger matches the held opening. |
| A | Start, or continue after a pause or fault. Sets "forward" from the head. |
| B, press | Pause both arms. |
| B, hold 0.8 s | Move both arms home. Then press A to start. |
| X | Start recording; press again to save the episode. |
| Y | Send both arms home, open the grippers, then put the objects back. Open the grips before continuing. B stops it. Discards a running recording; X is refused until it is done. |
| Left stick click | Next grasp help mode: off, cues, cues + pull. |
| Right stick up / down | Motion scale, 0.25 to 2.0 in steps of 0.25. Only while both grips are open. |
| Right stick click | Set "forward" again. Only while both grips are open. |

The gripper turns green when it follows, orange at a joint limit and red when the target is out of reach.

The arms do not follow your hands until you press A and squeeze a grip. Hold B, or press Y, to reset to the home pose. Joint limits, and gaps to the other arm and the table, are kept by the IK. Near a singular pose the arm slows down instead of jumping.

If data stops, tracking is lost or the hand pose jumps, the arm brakes and holds. Open the grip and squeeze it again to continue. After a fault, press A first.

## Record a dataset

```bash
uv run piper-teleop run --dataset datasets/cubes
uv run piper-teleop check datasets/cubes                     # frame counts, timing, images in sync with joints
uv run piper-teleop quality datasets/cubes --rules strict    # verdict and reasons for each episode
uv run piper-teleop augment datasets/cubes --out datasets/cubes_many --count 50
```

X starts and saves an episode. Without a headset, `uv run piper-teleop replay pick_place --record` records the scripted hands instead. The strict rules reject that take, because the script waits a lot.

Six takes recorded with a Quest 3 are in [data/cubes](data/cubes) (1.8 minutes, 49 MB). `check`, `quality` and `augment` work on that folder too.

`augment` makes new episodes in simulation: it moves the objects, adapts the recorded motion and keeps only the runs that complete the task. The idea is from [MimicGen](https://arxiv.org/abs/2310.17596).

The format is LeRobot v3.0. The order is always left arm, then right arm.

| feature | shape | content |
| --- | --- | --- |
| `observation.state` | 14 | measured joints 1-6 [rad] and gripper opening [m, 0 to 0.07], per arm |
| `action` | 14 | commanded joints and gripper opening, same units, sent in the same tick |
| `observation.velocity` | 14 | measured joint speed [rad/s] and gripper speed [m/s] |
| `observation.ee_pose` | 14 | measured fingertip pose per arm: x, y, z [m], qw, qx, qy, qz |
| `action.ee_target` | 14 | fingertip target given to the IK, same layout, including grasp help |
| `action.ee_target_raw` | 14 | the same target before grasp help |
| `assist` | 3 | mode (0 off, 1 cues, 2 cues + pull), then the size of the correction per arm [m] |
| `holding` | 2 | 1 while the fingers of that arm are stopped on something |
| `blocked` | 2 | what collision avoidance holds that arm back from: 0 none, 1 other arm, 2 own arm, 3 own base, 4 platform, 5 bin, 6 table |
| `observation.environment_state` | 14 | pose of each object: x, y, z [m], qw, qx, qy, qz. Red cube, blue cube; or tray, block. Exact simulation values: use them for checks, not as policy input |
| `observation.vr` | 21 | head, left and right controller pose, in robot axes but relative to the headset's room origin; zeros while untracked |
| `observation.vr_tracked` | 3 | 1 when head, left, right are tracked |
| `observation.vr_input` | 4 | grip and trigger per hand, 0 to 1 |
| `engaged` | 2 | 1 while the clutch of that arm is closed |
| `wall_time` | 1 | computer monotonic clock [s], float64; not a calendar time |
| `observation.images.overhead`, `.wrist_left`, `.wrist_right` | 480 x 640 x 3 | video |

## Results

`uv run piper-teleop eval` runs these scenarios through the real websocket and repeats the table. Everything is simulated, on one laptop (Ryzen 9 8940HX, RTX 5050), without a headset.

| scenario | result | error mean / p95 mm | motion lag ms | latency p50 / p95 ms | IK failures | unreachable events | joint-limit hits | recoveries |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circle | pass | 1.2 / 1.7 | 11 | 5.0 / 8.4 | 0 | 0 | 0 | 0 |
| pick_place | pass | 6.1 / 13.4 | 6 | 4.6 / 9.3 | 0 | 0 | 0 | 0 |
| fast | pass | 19.3 / 65.8 | 30 | 6.8 / 9.5 | 0 | 8 | 0 | 0 |
| limits | pass | 41.2 / 56.2 | 12 | 5.8 / 8.4 | 0 | 6 | 14 | 0 |
| bad_network | pass | 5.9 / 13.2 | 6 | 44.6 / 54.0 | 0 | 0 | 0 | 0 |
| freeze | pass | 5.8 / 13.4 | 6 | 5.6 / 8.4 | 0 | 0 | 0 | 1 |
| tracking_loss | pass | 5.8 / 13.4 | 6 | 5.7 / 8.5 | 0 | 0 | 0 | 1 |
| tracking_jump | pass | 1.1 / 1.7 | 11 | 5.8 / 9.2 | 0 | 0 | 0 | 1 |
| pick_place_random | pass | 6.0 / 13.3 | 6 | 5.1 / 9.4 | 0 | 0 | 0 | 0 |
| tray | pass | 2.3 / 6.8 | 6 | 4.8 / 8.5 | 0 | 0 | 0 | 0 |
| tray_bad_network | pass | 2.2 / 6.7 | 5 | 49.0 / 59.6 | 0 | 0 | 0 | 0 |

- **Error** is the distance between where the hand asks the fingertip to be and where the simulated arm is, including lag.
- **Latency** is from pose sent to joint command. Headset tracking and display are not included.
- `pick_place`: most of the error is height, because the arm keeps a gap to the table. Sideways it is 0.5 mm near the table.
- `fast` goes up to about 1.3 m/s and `limits` asks for poses out of reach, so large errors are expected.
- The `bad_network` rows add 30 ms delay, up to 20 ms jitter and 10 % lost frames. `freeze`, `tracking_loss` and `tracking_jump` test recovery.

## Settings

All settings are in [default.yaml](src/piper_teleop/default.yaml), with comments. Override them with `--set name=value`. The ones worth trying first:

| setting | default | effect |
| --- | --- | --- |
| `mapping.scale` | 1.0 | Arm metres per hand metre |
| `mapping.filter_min_cutoff` | 8 Hz | Lower removes more hand shake, but adds lag |
| `ik.orientation_cost` | 0.15 | Higher follows the hand angle more closely, at the cost of position |
| `ik.velocity_scale` | 0.8 | Share of the rated joint speed |
| `ik.max_acceleration` | 25 rad/s² | Lower is gentler, but slower to stop |
| `ik.collision_distance` | 0.02 m | Gap to the other arm and to obstacles |
| `assist.mode` | cue | Grasp help: `off`, `cue`, or `pull` towards the object |

## Licences

This code is MIT. The Piper model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/a1fdbbd299fac0ac63c22b273f7eda270aed728b/agilex_piper) (MIT), which is derived from AgileX's published URDF. [three.js](https://threejs.org) is bundled for the page (MIT).
