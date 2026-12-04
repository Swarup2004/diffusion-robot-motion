# Motion Planning Diffusion on a Franka Panda: a reproduction in MuJoCo

A reproduction of **Motion Planning Diffusion (MPD)**: *Learning and Planning of Robot Motions with
Diffusion Models*, Carvalho, Le, Baierl, Koert, Peters, IROS 2023 ([arXiv:2308.01557](https://arxiv.org/abs/2308.01557)).
The method is theirs; this repository re-implements it from the paper on the real **7-DOF Franka Emika Panda**
model ([MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)), evaluates it with MuJoCo's
exact mesh collision checking, and executes the plans in **MuJoCo physics** with a torque controller.

**Idea in one paragraph.** Motion planning is non-convex: there are many ways around every obstacle.
Sampling planners (RRT-Connect) always find *a* path but slowly and jerkily; trajectory optimisation is
fast but gets stuck in local minima. MPD learns a **diffusion model over whole joint-space trajectories**
from expert demonstrations, then plans by sampling: start from noise, denoise into a trajectory, and at
every denoising step push the sample down the gradient of collision and smoothness costs
(*planning as inference*). The learned prior puts samples in good homotopy classes; the cost gradients
fix the details, even around obstacles that were never in the training data.

| | |
|---|---|
| Robot | Franka Panda, 7 joints, exact collision meshes, torque limits |
| Trajectory | 64 waypoints × (7 positions + 7 velocities), 5 s |
| Expert data | 2,500 start/goal contexts × 20 RRT-Connect + shortcut + smoothing paths, 5 cm clearance |
| Model | 4.5 M-parameter temporal U-Net, 25 diffusion steps, start/goal inpainting (as in the paper) |
| Guidance | sphere-SDF collision cost (34 spheres on differentiable FK) + GP smoothness + joint limits |
| Baselines | RRT-Connect, GPMP-style trajectory optimisation (same costs, no learned prior), unguided prior |
| Execution | computed-torque control in MuJoCo physics, Panda torque limits |

Maths from zero: [docs/MATHS.md](docs/MATHS.md). Slide-by-slide talk plan: [docs/PRESENTATION.md](docs/PRESENTATION.md).

## Results

![MPD planning around unseen obstacles, then executing in physics](results/mpd/panda_mpd.gif)

*Blue dots: end-effector paths of 30 of the 100 trajectories while they are being denoised. Green/red: the final
samples that are collision-free / colliding under MuJoCo's exact mesh check. Gold: the plan executed in physics.
The orange objects were never in the training data; only the guidance cost knows them.
Full-resolution videos: `results/mpd/panda_*.mp4`.*

### Benchmark: 100 test start/goal contexts × 100 samples each

| Method | T | S (%) | collision-free samples (%) | I (%) | PL | smoothness | Var |
|---|---|---|---|---|---|---|---|
| **Panda Spheres** | | | | | | | |
| RRT-Connect + smoothing (20/ctx) | 1.62s | 99.0±9.9 | 98.5±10.0 | 0.1±0.5 | 5.8±1.6 | 0.0±0.0 | 10.2±10.9 |
| GPMP-style trajopt (no learned prior) | 5.00s | 100.0±0.0 | 65.5±21.7 | 3.8±6.3 | 9.3±1.0 | 0.1±0.0 | 87.5±7.3 |
| Diffusion prior, no guidance | 0.77s | 77.0±42.1 | 26.7±35.4 | 18.8±12.4 | 6.5±1.7 | 0.3±0.1 | 7.2±8.0 |
| **MPD (paper setting: inpainting only)** | 2.50s | 99.0±9.9 | 70.6±29.4 | 0.7±0.9 | 7.9±2.5 | 0.2±0.2 | 26.6±18.3 |
| MPD + FiLM start/goal conditioning (ours) | 2.33s | 98.0±14.0 | 67.9±32.1 | 0.9±1.3 | 7.6±2.2 | 0.2±0.2 | 20.7±15.9 |
| MPD, only 500 contexts of data (paper's amount) | 2.48s | 94.0±23.7 | 60.4±37.7 | 1.3±2.7 | 7.2±2.2 | 0.2±0.2 | 16.0±16.9 |
| **Panda Spheres + Extra Obstacles (never seen in training)** | | | | | | | |
| RRT-Connect + smoothing (20/ctx) | 1.92s | 100.0±0.0 | 97.7±4.8 | 1.0±2.3 | 6.7±2.4 | 0.0±0.1 | 24.0±21.8 |
| GPMP-style trajopt (no learned prior) | 5.58s | 97.0±17.1 | 34.3±21.6 | 4.3±6.9 | 9.5±1.1 | 0.2±0.1 | 82.2±10.6 |
| Diffusion prior, no guidance | 0.72s | 40.0±49.0 | 17.7±32.0 | 28.7±15.9 | 5.3±1.2 | 0.3±0.1 | 3.8±3.2 |
| **MPD (paper setting: inpainting only)** | 2.69s | 97.0±17.1 | 53.0±37.4 | 1.6±2.2 | 7.6±2.6 | 0.3±0.4 | 19.8±19.0 |
| MPD + FiLM start/goal conditioning (ours) | 2.55s | 93.0±25.5 | 55.2±39.1 | 1.7±2.5 | 7.1±2.3 | 0.3±0.3 | 13.7±10.9 |

T = wall time per context (diffusion and trajopt: 100 samples batched on an Apple M4 GPU; RRT-Connect: sum of 20
sequential single-core runs). **S** = at least one collision-free sample (the paper's success). **I** = % of
waypoints in collision. **PL** = joint-space path length (rad). **Var** = Σ waypoint variance across the
collision-free samples (diversity). Collisions use MuJoCo's exact meshes, densified between waypoints, which is
stricter than the spheres used for guidance.

### Against the paper (Table I, MPD row, Panda)

| | S (%) | I (%) | PL | Var | Extra Obstacles: S (%) | Extra Obstacles: I (%) |
|---|---|---|---|---|---|---|
| Carvalho et al. 2023 | 100.0 ± 0.0 | 1.2 ± 0.8 | 9.9 ± 1.2 | 17.4 ± 3.9 | 93.0 ± 25.5 | 10.0 ± 1.2 |
| This reproduction | 99.0 ± 9.9 | 0.7 ± 0.9 | 7.9 ± 2.5 | 26.6 ± 18.3 | 97.0 ± 17.1 | 1.6 ± 2.2 |

The numbers are in the same range as the paper's. They are **not a like-for-like comparison**: the obstacle
layout, the collision checker and the hardware differ, so read this as "the method reproduces", not "it beats
the paper".

### What the experiments show
* **Guidance is what makes the prior safe.** The prior alone leaves 19% of waypoints in collision; MPD 0.7%.
  Around unseen obstacles the prior collapses (40% success, 29% of waypoints colliding) while MPD keeps 97% and 1.6%.
* **A learned prior beats optimisation from scratch with the very same costs** (GPMP-style baseline):
  2× faster, 5× fewer colliding waypoints, shorter paths, and around unseen obstacles 53% vs 34% of samples
  collision-free. This is the paper's central claim.
* **More demonstrations help.** With the paper's 500 contexts instead of 2,500: 60% vs 71% collision-free samples.
* **The paper's inpainting-only conditioning is enough.** Feeding start/goal to the network through FiLM as well
  did not help (68% vs 71% collision-free).
* **RRT-Connect is a strong baseline in this setup.** With MuJoCo's C collision checker one RRT path takes
  ~0.08 s, whereas the paper's RRT-Connect needed ~43 s per 100 paths. MPD's edge over it here is a batch of
  smooth, diverse candidates from one GPU call, not raw success rate.

### Physics execution (`results/mpd/execution.json`)
The chosen plan (collision-free, shortest and smoothest) is executed with computed-torque control, clipped to the
Panda's torque limits, for 6 showcase contexts. Mean tracking error is 0.002–0.006 rad. In 5 of 6 rollouts the
robot never touches an obstacle; in one, a plan with very little clearance plus a 0.02 rad tracking error let the
arm grazed an obstacle for 2 of 3,000 physics steps. One plan asked for 1.4× the torque limit for an instant:
the fixed 5 s timing is aggressive for long paths (time-scaling would fix both).

### What we had to change from the paper, and why (details in [docs/MATHS.md](docs/MATHS.md))
1. **Expert data needs clearance.** Our first data (RRT-Connect + shortcutting + smoothing, no margin) hugged the
   obstacles: a smooth 0.1 rad nudge made 70% of expert paths collide, so even a model that reproduced the data
   well produced mostly colliding samples. Planning the experts with obstacles inflated by 5 cm fixed it. The
   paper's GPMP smoothing stage optimises with a collision margin, which does the same job.
2. **x₀-prediction instead of ε-prediction.** ε-prediction left visible jitter in the joint trajectories
   (smoothness 11 vs 0.007 for the data). Predicting the clean trajectory, as Diffuser does by default, removed it.
3. **Cosine instead of exponential noise schedule** (still 25 steps), so that the mid-noise steps where the route is
   decided are not squeezed into the last 2–3 steps.
4. Laplacian smoothing instead of GPMP for the experts; our own fixed 10-sphere obstacle layout; guidance weights
   tuned on validation contexts (the paper does not list them). Models trained 12k steps (~19 min each).

## Build-up studies: diffusion for planning and IK (earlier parts of the project)

Before the Panda, the same diffusion machinery (`core/diffusion.py`) was studied on three smaller problems
where the answer is **not unique**. Regression (behaviour cloning) learns the *average* of valid answers,
and the average of "go left" and "go right" around an obstacle is "go through it"; diffusion samples one
valid mode and can be steered by cost gradients.

| Part | Robot | Diffusion generates | Network |
|---|---|---|---|
| **A. Motion planning** | 2D point robot among circular obstacles | a whole 64-waypoint trajectory | 1D temporal U-Net (Diffuser-style) |
| **B. Inverse kinematics** | redundant 4-link planar arm | a joint configuration reaching a target | residual MLP denoiser |
| **C. Industrial arm IK** | 6-DOF arm with UR5 kinematics, in 3D | joint angles for a full gripper pose | residual MLP denoiser |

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

### Limitations of the build-up studies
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

**Diffusion core (Parts A–C).** 100-step DDPM, cosine noise schedule, epsilon prediction, EMA weights.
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

Parts A–C:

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

**Part D (MPD on the Panda)** needs the Panda model once (Apache-2.0, ~35 MB):

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git assets/mujoco_menagerie && git -C assets/mujoco_menagerie sparse-checkout set franka_emika_panda
```

```bash
.venv/bin/python -m mpd.expert 2500
```

```bash
.venv/bin/python -m mpd.train mpd2500_inpaint 2500 12000 inpaint
```

```bash
.venv/bin/python -m mpd.evaluate tune && .venv/bin/python -m mpd.evaluate bench
```

```bash
.venv/bin/python -m mpd.execute
```

**Interactive simulation** (`mpd/sim.py`): pick a 3-D point and the Panda plans there with MPD around
obstacles that are re-randomised every round (the prior never saw any of them; only guidance does), then
executes in physics. Move the red target with the arrow keys (x/y) and X / Z (up/down), SPACE to plan and go, N for new
obstacles, M for a random target, or type `x y z` in the terminal. A goal pose comes from batched gradient IK
with a collision penalty; if no diffusion sample is collision-free it falls back to RRT-Connect and says so.

```bash
.venv/bin/python .venv/bin/mjpython -m mpd.sim
```

Headless videos of random scenes (`results/mpd/sim/`): in 4 random scenes, 64/64 samples were collision-free,
0 contacts in physics, end-effector within 0.7 cm of the target.

```bash
.venv/bin/python -m mpd.sim --video 4 --seed 1
```

`bench` evaluates `checkpoints/mpd2500.pt` (FiLM variant, `python -m mpd.train mpd2500 2500 10000`) against the
baselines; `ablate` evaluates `mpd500` and `mpd2500_inpaint` (the headline, paper-setting model).
Expert data: ~11 min on 8 cores (50k RRT-Connect trajectories). Training: ~15 min per 10k steps.
Benchmark: ~35 min. `run_mpd_overnight.sh` chains benchmark, videos and ablations.

Parts A–C: on an Apple M4 (MPS) training took 22 min for the planner (1.3M-param U-Net, 20k steps) 9 min for 2D IK (20k steps) and 17 min for the 6-DOF arm (30k steps); evaluation takes about 8 min. Note:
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
mpd/env.py            Panda + obstacles in MuJoCo, exact collision checker, torch FK + collision spheres, SDF cost
mpd/expert.py         RRT-Connect, shortcutting, smoothing -> expert data (data/mpd_demos.npz)
mpd/model.py          MPD: schedule, x0-prediction loss, inpainting + FiLM conditioning, guided sampler, GP/joint-limit costs
mpd/train.py          trains the diffusion prior (EMA, early stopping on validation loss)
mpd/evaluate.py       guidance tuning, benchmark vs RRT-Connect / GPMP-style trajopt / prior, ablations -> results/mpd/
mpd/execute.py        computed-torque execution in MuJoCo physics + MP4 rendering
docs/MATHS.md         the maths, step by step, with likely exam questions
docs/PRESENTATION.md  slide-by-slide talk plan
demo/server.py        live demo server (stdlib HTTP, reuses the trained models)
demo/index.html       interactive front-end
```

## References
- Ho et al., *Denoising Diffusion Probabilistic Models*, 2020
- Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis* (Diffuser), 2022
- Chi et al., *Diffusion Policy*, 2023
- Carvalho, Le, Baierl, Koert, Peters, *Motion Planning Diffusion: Learning and Planning of Robot Motions with Diffusion Models*, IROS 2023 (**the paper reproduced here**)
- Kuffner & LaValle, *RRT-Connect: An Efficient Approach to Single-Query Path Planning*, ICRA 2000
- Mukadam et al., *Continuous-time Gaussian Process Motion Planning via Probabilistic Inference* (GPMP2), IJRR 2018
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models* (cosine schedule), 2021
- Zakka et al., *MuJoCo Menagerie* (Franka Panda model), 2022; Todorov et al., *MuJoCo*, 2012
