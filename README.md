# Diffusion Models for Robot Motion: Planning, Arm IK & Industrial 6-DOF IK

Two simulated robotics problems where the answer is **not unique**, solved with conditional
denoising diffusion (DDPM). A shared core (`core/diffusion.py`) drives both:

| Part | Robot | Diffusion generates | Network |
|---|---|---|---|
| **A. Motion planning** | 2D point robot among circular obstacles | a whole 64-waypoint trajectory | 1D temporal U-Net (Diffuser-style) |
| **B. Inverse kinematics** | redundant 4-link planar arm | a joint configuration reaching a target | residual MLP denoiser |
| **C. Industrial arm IK** | 6-DOF arm with UR5 kinematics, in 3D | joint angles for a full gripper pose (position + orientation) | residual MLP denoiser |

The point of the project: regression (behaviour cloning) learns the **average** of valid
answers, and the average of "go left" and "go right" around an obstacle is "go through it".
Diffusion learns the full distribution, samples **one** valid mode, and can be steered at test
time by cost gradients (guidance) toward constraints it never saw in training.

## Results

### A. Motion planning (300 held-out scenes)

| Method | Success % | Path length / expert | Mean sq. accel |
|---|---:|---:|---:|
| BC (MLP regression) | 32.3 | 1.64 | 9.0e-4 |
| Diffusion, 1 sample | 58.3 | 1.02 | 1e-5 |
| Diffusion, best of 16 | 99.0 | 0.93 | 1e-5 |
| **Diffusion + collision guidance, best of 16** | **100.0** | **0.91** | 1e-5 |
| *Unseen obstacle* (not in conditioning), best of 16, no guidance | 30.0 | 0.89 | 1e-5 |
| *Unseen obstacle*, **with guidance** | **97.3** | 0.98 | 1e-5 |

How to read the table:
- *Success* means collision-free, checked on a densified path, so jumping through an obstacle
  between waypoints counts as a failure.
- *Path length / expert* is computed over successful plans only. Values below 1 are possible
  because the expert picks at random among near-shortest curves.
- In the unseen-obstacle rows, a new obstacle is dropped on the expert path at test time.
  Without guidance the planner can't know it's there. With guidance it avoids it, with no
  retraining.

![multimodality](results/planner/multimodality.png)

**Multimodality.** In a symmetric scene the expert goes above or below the obstacle at random.
Regression averages the two modes and drives straight through the obstacle. Diffusion keeps both
modes (63% above / 37% below, 64 samples). Raw samples are collision-free only 44% of the time
here: this is the hardest case, sitting exactly on the boundary between modes. Guidance raises
that to **72%**, and best-of-N picks a clean one.

![grid](results/planner/samples_grid.png)
![unseen](results/planner/unseen_obstacle_guidance.png)

| Denoising (noise → plans) | Closed-loop replanning around a moving obstacle |
|---|---|
| ![](results/planner/denoising.gif) | ![](results/planner/closed_loop.gif) |

In closed loop the robot replans from its current state every tick. It reaches the goal in 38
ticks with minimum clearance 0.084 (robot radius 0.03).

### B. Inverse kinematics (500 random reachable targets × 32 samples; arm reach = 1 m)

| Method | Mean error | Median error | Within 1 cm | Within 2 cm |
|---|---:|---:|---:|---:|
| MLP regression | 66.8 cm | 54.1 cm | 0% | 0% |
| Diffusion | 0.46 cm | 0.37 cm | 94.0% | 99.2% |
| **Diffusion + reach guidance** | **0.22 cm** | **0.15 cm** | **98.3%** | **99.6%** |

Diffusion solutions are also diverse: the mean pairwise joint-space distance between samples
for the same target is 3.6 rad. Regression collapses all solutions into one invalid average.

**Obstacle-aware IK** (an obstacle scene never seen in training; 256 samples). *Valid* means
collision-free and within 1 cm of the target.

| Method | Valid % |
|---|---:|
| Diffusion, unguided | 44.9 |
| Diffusion + reach & obstacle guidance | 30.5 (92% collision-free, but reach suffers) |
| Random seeds + 100-step local refinement | 31.3 |
| **Diffusion (guided) seeds + 100-step local refinement** | **82.4** |

Guidance alone trades reach accuracy for clearance. The best recipe is to use diffusion as a
seed generator for a short local optimization: it is **2.6× better than random seeds** given the
same optimizer, because the seeds already lie on the solution manifold, spread across all its
branches.

![ik](results/ik/ik_solutions.png)
![ik gif](results/ik/ik_denoising.gif)

### C. Industrial 6-DOF arm (UR5 kinematics; 300 random poses × 32 samples)

The target is a full gripper pose: position plus orientation. For a 6-axis arm like this, a pose
generally has **up to 8 separate IK solutions** (shoulder left/right × elbow up/down × wrist
flip). This is the sharpest multimodality test in the project. Joints are encoded as (sin, cos)
pairs, so the model never sees the ±180° wrap-around. Every method below that includes
refinement gets the same 60-step Adam refinement on the pose error.

| Method | Median position error | Median orientation error | Within 1 mm & 1° | Distinct solutions per pose | Poses solved |
|---|---:|---:|---:|---:|---:|
| Regression (MLP) | 243 mm | 53.7° | 0% | – | 0% |
| Regression + refinement | 72 mm | 9.1° | 0% | – | 0% |
| Random seeds + refinement | 305 mm | 41.6° | 0% | 0 | 0% |
| Diffusion, raw samples | 4.1 mm | 1.3° | 1.1% | – | – |
| **Diffusion + refinement** | **0.58 mm** | **0.12°** | **72.8%** | **6.9 of max 8** | **100%** |

Reading the table:
- **Regression fails outright.** Averaging the 8 solution branches gives a configuration near
  none of them, and refinement can't rescue it.
- **Raw diffusion samples land within millimetres of a valid solution.** A short refinement then
  makes them precise.
- **Diffusion recovers almost every branch:** 6.9 distinct solutions per pose on average.
- **Random seeds need far longer optimization.** The same 60-step budget isn't enough to escape
  from a random start.

![arm6](results/arm6/arm6_solutions.png)
![arm6 gif](results/arm6/arm6_denoise_orbit.gif)

### Limitations (honest notes)
- **Single samples are imperfect.** A single sample succeeds 58% of the time, so
  best-of-N plus guidance does real work here. More training (this model trained for 22 min on a
  laptop) or a larger U-Net would raise it.
- **The success check is strict.** It allows zero penetration, while the expert keeps a 0.04
  margin.
- **Guidance is a soft constraint.** For hard guarantees, pair it with a final collision check
  or local refinement, as in the IK part.
- **Kinematics only.** The 6-DOF arm has no self-collision or dynamics model. Its solutions are
  kinematically exact, but a real deployment would add collision checks, for example as
  guidance costs, as in part B.

## Live demo

An interactive browser demo runs the trained models in real time (about 0.6 s per plan on an M4):

```bash
.venv/bin/python -m demo.server
```

Then open http://localhost:8765.
- **Motion planner tab:** drag the start, goal and obstacles; it replans when you let go. Scroll
  over an obstacle to resize it. Double-click to drop an orange obstacle the network is not told
  about, then toggle guidance off and on to see the difference.
- **2D arm IK tab:** click anywhere to set a target, and double-click to add obstacles.
- **Industrial arm tab:** set the gripper position and orientation with sliders. It solves the
  6-DOF IK live (about 0.4 s) and shows every distinct solution in a different color. Drag to
  orbit the 3D view.

## How it works

**Diffusion core.** 100-step DDPM, cosine noise schedule, epsilon prediction, EMA weights.
Conditioning goes through FiLM layers. Sampling supports:
- *Inpainting*: known values (trajectory start/goal) are overwritten at every denoising step.
- *Reconstruction guidance*: at each step the predicted clean sample x̂₀ takes a few gradient steps
  on a differentiable cost (collision, reach error) before the posterior update. This adds
  constraints at test time without retraining.

**A. Planner.**
- *World*: [-1,1]², robot radius 0.03, 3 random circular obstacles placed mostly near the
  start-goal line.
- *Expert*: a sampling-based planner. It draws 256 random cubic Bézier curves, discards the
  colliding ones, then picks uniformly among those within 10% of the shortest. When two routes
  around an obstacle are about equally good it picks either, so the demos really are multimodal.
  40k demos.
- *Model*: 1.3M-parameter temporal U-Net conditioned on (start, goal, obstacles).
- *Baseline*: MLP regression on the same data.
- *Closed loop*: receding-horizon replanning every tick around a moving obstacle. The robot
  picks the sample with the lowest collision cost and length, with a consistency term so it
  doesn't flip-flop between routes.

**B. IK.**
- Link lengths 0.35/0.30/0.20/0.15 m with joint limits. Reaching a 2D point leaves 2 redundant
  degrees of freedom, so each target has a continuum of solutions.
- Training data is unlimited: sample random joint angles and run forward kinematics.
- The same guidance machinery gives sub-millimetre reach refinement and **obstacle-aware IK**
  (link/obstacle penetration cost), with no retraining.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
./run_all.sh
```

Or run the steps one at a time:

```bash
.venv/bin/python -m planner.train
```

```bash
.venv/bin/python -m ik.train
```

```bash
.venv/bin/python -m arm6.train
```

```bash
.venv/bin/python -m planner.evaluate
```

```bash
.venv/bin/python -m ik.evaluate
```

```bash
.venv/bin/python -m arm6.evaluate
```

On an Apple M4 (MPS) training took 22 min for the planner (1.3M-param U-Net, 20k steps) 9 min for 2D IK (20k steps) and 17 min for the 6-DOF arm (30k steps); evaluation takes about 8 min. Note:
run only **one** MPS job at a time; two concurrent PyTorch MPS processes hung on this machine.

## Layout
```
core/diffusion.py     DDPM schedule, loss, guided sampler, TemporalUNet, MLPDenoiser, EMA
planner/env.py        world, expert planner, collision checks, guidance costs
planner/train.py      trains diffusion planner + BC baseline
planner/evaluate.py   benchmark + figures + GIFs -> results/planner/
ik/arm.py             forward kinematics, reach / obstacle costs
ik/train.py           trains diffusion IK + regression baseline
ik/evaluate.py        benchmark + figures + GIF -> results/ik/
arm6/kinematics.py    UR5 DH forward kinematics, pose error, refinement, branch counting
arm6/train.py         trains pose-conditioned diffusion IK + regression baseline
arm6/evaluate.py      benchmark + 3D figures + GIF -> results/arm6/
demo/server.py        live demo server (stdlib HTTP, reuses the trained models)
demo/index.html       interactive front-end
```

## References
- Ho et al., *Denoising Diffusion Probabilistic Models*, 2020
- Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis* (Diffuser), 2022
- Chi et al., *Diffusion Policy*, 2023
- Carvalho et al., *Motion Planning Diffusion*, 2023
