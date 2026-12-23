# Can a policy learn from the recorded takes, and does `augment` help?

Six accepted headset takes (1.8 minutes of motion) were used to train a small policy, alone and together with 44 episodes that `piper-teleop augment` generated from them. Everything is simulated: one task, one scene, one set of cameras.

**Result.** With the generated episodes the policy puts both cubes into the bin in about 9 of 10 unseen starts. With the six takes alone it hardly works when a cube lies more than 3 cm from its usual place.

| both cubes in the bin | cubes up to 3 cm away (100 starts) | 3 to 6 cm (100) | 6 to 8 cm (50) |
| --- | --- | --- | --- |
| 6 takes, seed 0 / 1 | 45 % / 32 % | 2 % / 1 % | not tested |
| **6 takes + 44 generated, seed 0 / 1** | **91 % / 98 %** | **90 % / 88 %** | 62 % / 68 % |
| nearest of the 6 takes replayed, no learning | 56 % | 4 % | 0 % |
| nearest of the 50 episodes replayed, no learning | 74 % | 37 % | not tested |
| the trained policy, but cubes drawn at their usual place (60 starts) | | 0 % | |

Over the first two columns the generated episodes add 72 points (95 % interval 66 to 77, paired over the starts; both seeds agree: 67 and 77). The rule was fixed before training: at least 10 points, interval above zero, both seeds in agreement.

**What the controls show**

- **The policy uses its cameras.** With the cubes drawn in the wrong place it fails on all 60 starts. With correct images it solved 54 of the same 60.
- **It does more than replay.** Replaying the closest of the same 50 episodes gives 37 % against about 90 %.
- **Part of the gain is coverage.** More episodes also help plain replay: 4 % to 37 %.
- **Starts are new.** The closest training start is typically 28 mm away for the middle column, and never closer than about 9 mm.

## Setup

- **Policy:** ACT from LeRobot 0.7.1 with a ResNet-18. Input: three camera images at 224 x 168 and 14 measured joint values. No object, fingertip or controller poses. Output: 3 s of joint commands at 30 Hz, of which 1 s is executed.
- **Closed loop:** `src/piper_teleop/rollout.py`. The commands pass through the same limits, collision avoidance, servo and physics as live control. In 900 test runs the arms touched neither each other nor the table.
- **Training:** 15 000 steps, batch 32, about 45 minutes per run on a laptop GPU (RTX 5050). Same settings for both sets; the last checkpoint is tested, and nothing is chosen on the test starts.
- **Generated episodes:** cubes moved by up to 6 cm and turned by up to 0.3 rad, successes only.

## Run it again

```bash
cd studies/policy
D=../../runs/policy                                                   # needs about 4 GB
python generate.py ../../datasets/my_demos $D/data/demos 50 0.06 0.3 1   # recorded takes first, then generated ones
python prepare.py $D/data $D/cache
python train.py B50 0 --cache $D/cache --out $D/results --steps 15000    # and A6; needs a GPU and a CUDA build of PyTorch
python evaluate.py $D/results/B50_s0/final.pt --out $D/eval --jobs 3
python ablate.py $D/data $D/results/B50_s0/final.pt $D/controls
python summary.py $D/eval
```
