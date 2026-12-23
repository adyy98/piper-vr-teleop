# Design and next steps

## Data flow

```
 Quest browser (WebXR) ---+                          +--> MuJoCo window (own process)
 72-120 poses/s           |  websocket, JSON         |
 replay.py ---------------+--> server thread         |
 scripted / recorded             |  newest pose      |
                                 v                   |
  control loop, 120 Hz: safety -> mapping -> IK -> servo command -> MuJoCo, 480 Hz
                        states,   clutch,   one QP,       |
                        faults    filter,   both arms     |  30 Hz: joint snapshot + data row
                                  help                    |
        state, 120 Hz                                     v
 page <------------------ server thread <---- camera process: 3 cameras -> LeRobot dataset
        camera previews                                                 -> previews
```

The control core (`control.py`) has no clock, network or files; `app.py` runs it in real time. The head pose is used only to set the operator's heading. It is also recorded.

## Main choices

| choice | reason | trade-off |
| --- | --- | --- |
| **MuJoCo**, Menagerie Piper model | Stable grasps, faster than real time on a laptop CPU, model from AgileX's URDF. | Less realistic images than Isaac Sim. |
| **WebXR page**, not a native app | Nothing to install on the headset. | Needs USB or HTTPS. Less access to cameras and tracking detail. |
| **Relative clutch** | The arm starts from where it is, so engaging causes no jump. | Hand and gripper do not coincide. Long moves need re-clutching. |
| **Position before orientation** (cost 1.0 against 0.15) | Joint 5 of the Piper turns only ±70°, so many hand poses cannot be matched fully. The fingertip stays on target. | Orientation error near the wrist limits. |
| **One QP for both arms** | All limits hold together, and each arm can avoid the other. | An infeasible problem affects both arms. |
| **IK integrates its own command** | Sensor noise and servo error do not feed back into the command. | It does not see a blocked arm; a following-error fault and a contact check do. |
| **One convex hull per link**, built from the drawn mesh | It covers the whole drawn arm. In a comparison of five shapes, one capsule per link left up to 33 mm uncovered, and boxes or larger capsules wasted more space. | A hull has corners, so the nearest point can jump and motion near contact is less smooth than with capsules. |
| **Avoidance that brakes early** | The closing speed falls with the free gap (12 /s), so the arms can stop at the 20 mm limit. | Arms feel slower close to each other and above the table. |
| **Acceleration limit** (25 rad/s²) | Smooth commands, and each joint can stop before its end. | Lag in very fast motion. Widened in steps, and dropped last, if it conflicts with the collision or joint limits. |
| **Braking before the target** | The arm closes a gap only as fast as it can still brake. Without this, the acceleration limit causes overshoot. | Slower to close a large gap. |
| **Smooth speed changes** | Headset poses arrive in steps, so the arm takes on a new target speed over 10 ms, and the QP has a small cost on speed changes. This cuts the joint jerk by half to two thirds. | About 2 ms more lag in position and 5 ms in rotation. Settles later after quick turns. |
| **Damping near singularities** | The smallest singular value of each arm's Jacobian shows how close a singular pose is. Damping grows as it gets close, so the joints do not race. | The arm lags there, for example when it is almost stretched out. |
| **Leash and contact slip** | When the arm cannot follow or presses on something, the anchor moves, so moving back works at once. | An offset stays until the next clutch. Contact is inferred from servo error. |
| **Arms go home between takes** (Y) | Orientation is relative to each grip, so small tilts add up from take to take and push joint 5 to its limit. | A few seconds per take. |
| **Grasp help stored next to the raw input**, with exact object poses | Help changes the action, so the target before and after it is kept. Object poses allow automatic success checks and new demos from old ones. | The poses are simulation truth. Real arms need a tracker. |
| **Separate camera process** | Rendering and video encoding cannot delay the control loop. | Previews may skip frames; recorded frames do not. |
| **Same-tick sampling** | One control tick supplies the state, the command, the operator input and the joint positions drawn in the images. | Works this simply only in simulation. |
| **Replay uses the headset's websocket and messages** | Everything after the headset is tested without one. The scripted operator reacts to the state and recovers from faults. | Does not test headset tracking or human reactions. |

## How it was checked

- **Scripted runs.** `piper-teleop eval` plays circle, pick-and-place, fast motion and out-of-reach targets, and adds delay, lost frames, frozen data and lost tracking. The results are in the README, one run of each.
- **Recorded headset sessions.** I replayed my own sessions through the old and the new controller after changes, and compared tracking error, reversals, gaps between the arms and time at joint limits.
- **In the headset.** All 8 intended cube takes of one session worked. That is one operator and a small sample.
- **Dataset.** `piper-teleop check` redraws the arms from the recorded joints and compares them with the video, so a time shift between the two shows up.

## Limitations

- **Everything is simulated.** The servo has ideal gravity compensation, and its feedforward and friction compensation use the model's exact values. Tracking errors on real arms will differ.
- **Fast motion is not followed.** Sweeps up to about 1.3 m/s exceed the allowed joint speed, and errors become large (see `fast` in the README).
- **The safety gap shrinks with speed**, because the servo lags behind the command. In push tests the smallest gap between the arms was 15 to 20 mm at 0.2 m/s per hand, and 3 mm in the worst case at 1.2 m/s. A real arm needs a margin that grows with speed.
- **Cubes, tray and block are not avoided.** Avoidance knows the arms, bases, table, bin and platform. The fingers may touch the bin and the platform, because the task needs it.
- **Joint 5 turns only ±70°.** A tilted hand reaches this limit easily, and the tool angle is then wrong.
- **Normal process priority.** A busy computer can delay the control loop and the recording. Late frames are detected, not prevented. We saw this happen a few times on our PC.
- **No force feedback**, only vibration.
- **Grasping is tuned.** Cube and finger friction are chosen so that grasps hold, and the finger stiffness is 400 N/m where the model has 40.

## What I would improve next

1. **Two-hand coordination.** This is where I would start, because of the tray. Solving both arms in one QP is not the same as making them cooperate. When both grippers carry one rigid object, a relative-pose constraint between them would stop them from fighting each other or tilting it.
2. **Short-horizon collision prediction.** Avoidance already slows the arms early, but it only looks at the current distance. Looking a few steps ahead would help in fast motion, where the gap shrinks today.
3. **Adaptive motion scale.** Fast in free space, finer near precise work. The operator sets the scale by hand at the moment.
4. **Force-aware admittance before the IK**, for contact-rich tasks. Contact is only guessed from position error now.
5. **Flag poor demonstrations before training.** `piper-teleop quality` already checks tracking loss, joint limits, repeated clutching and jerk. I would run it automatically before every training, and set its limits from more than one operator.

## Moving to real arms

No real arm has been used yet. In this order:

1. **Robot adapter.** Send the joint commands to the arms and read the measured joints back. Check units, signs and zero positions one joint at a time.
2. **Independent stop.** A hardware emergency stop, and a watchdog on the robot side that stops the arms when commands stop.
3. **Servo identification.** Measure delay, friction and tracking per joint. Then set speed, acceleration, and a safety gap that grows with speed.
4. **Cameras.** Calibrate them to the arm bases, and match images and joints by hardware timestamps. Cameras on the grippers help a lot, but their extrinsics can shift in the real world, so they need checking regularly.
5. **Set-up.** Measure bases, table and obstacles, and set the workspace box. Start slowly and raise the speed in steps.
6. **Operator studies.** Task time, success and fatigue, compared over scale, filter, grasp help and camera views.
7. **Policy training** on the recorded data. Replay its actions on the arms first.
