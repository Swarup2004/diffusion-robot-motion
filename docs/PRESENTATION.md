# How to present this project (15–20 minute talk)

**One-sentence pitch:** *"We reproduced Motion Planning Diffusion (Carvalho et al., IROS 2023): a diffusion
model learns what good robot motions look like from a classical planner, and at test time it plans for a
real 7-DOF Franka Panda in MuJoCo physics by denoising random noise into collision-free trajectories,
including around obstacles it has never seen."*

Always say **"reproduction"** and cite the paper on the title slide. What is yours: the MuJoCo
implementation, the exact-mesh evaluation, the data-scaling study, the physics execution, and the earlier
2-D planner / IK studies that build up to it.

---

## Slide plan

| # | Slide | What to show | What to say (key sentence) |
|---|---|---|---|
| 1 | Title | Project name, paper citation, your name | "A reproduction of MPD, IROS 2023, on a physics-simulated Franka Panda." |
| 2 | The problem | Panda among obstacles, start and goal poses | "Motion planning is non-convex: many ways around each obstacle." |
| 3 | Classical approaches and their failure | RRT path (jerky), trajopt stuck in an obstacle | "Sampling is slow and jerky; optimisation gets stuck in local minima." |
| 4 | Idea | Diagram: expert data → diffusion prior → guided sampling | "Learn a prior over good motions, then plan by sampling prior × cost." |
| 5 | Diffusion in one slide | forward noising τ_t = √ᾱ τ_0 + √(1−ᾱ) ε; loss ‖ε − ε_θ‖² | "Train a network to remove noise; sampling runs that backwards." |
| 6 | Planning as inference | μ_t − λ∇c(μ_t) + σz derivation (MATHS.md §4) | "Guidance is a gradient step on the mean of every denoising step." |
| 7 | Costs | sphere model of the Panda, SDF hinge, GP smoothness | "34 spheres + differentiable kinematics turn collisions into gradients." |
| 8 | Data and model | RRT-Connect + smoothing, 500×20 trajectories, temporal U-Net | "Same data budget and network type as the paper." |
| 9 | **Video** | `results/mpd/panda_spheres_1.mp4` | Narrate: "noise… samples organise into routes… green are collision-free… the gold one executes in physics." |
| 10 | Results table | `results/mpd/table.md`, highlight MPD vs baselines | See "how to read the table" below. |
| 11 | Unseen obstacles | `panda_extra_obstacles_*.mp4`, extra-obstacle rows | "The prior never saw the orange objects; only the cost knows them." |
| 12 | Ablations | 500 vs 2,500 contexts (60% vs 71% collision-free); FiLM vs inpainting (no gain); guidance weight sweep (`tune.json`: too strong guidance drops 79% → 42%) | "More data helps the prior; the paper's simple inpainting is enough; guidance strength must be tuned." |
| 13 | Comparison with the paper | our numbers vs paper Table I | Be honest about differences (Section below). |
| 13b | **What broke and what we learned** | 3 bullets: ε-jitter → x₀-prediction; zero-clearance data → 5 cm margin; diagnosis "samples as close to experts as experts are to each other, yet colliding" | "The model was right; the data was unsafe. A prior is only as safe as its demonstrations." Examiners love a real debugging story. |
| 14 | Build-up studies | 2-D planner, IK, 6-DOF IK figures from Parts A–C | "Same diffusion machinery, simpler problems, used to understand guidance and multimodality." |
| 15 | Limitations and future work | one model per environment; sphere approximation; no dynamics in the plan | "Next: condition on the obstacle map, B-spline trajectories (MPD's newer version)." |
| 16 | Live demo (optional) | `python -m demo.server` | Drag obstacles in the 2-D planner, show multimodal samples. |

---

## How to read the results table out loud

* Start with **collision-free samples %** of DPrior vs MPD: "the prior alone already knows roughly where
  the free space is; guidance turns most remaining samples collision-free."
* Then **GPMP-style trajopt**: same costs, no learned prior. If it is lower, that *is* the paper's claim:
  the prior matters.
* Then **RRT-Connect**: it is complete, so it almost always succeeds, but it gives one path per run,
  sequentially, and needs smoothing. MPD gives 100 diverse, smooth candidates in one GPU batch.
* **Var** = diversity: MPD keeps several homotopy classes, while optimisation collapses to one.
* **Extra obstacles**: compare "no guidance" (blind prior) with MPD. The gap is what guidance buys.

## Being honest about differences from the paper (examiners love this)

* Simulator: MuJoCo with exact meshes instead of the paper's PyTorch sphere-world. Our collision check
  is stricter (dense, mesh-level).
* Expert smoothing: collision-checked Laplacian smoothing with a 5 cm obstacle margin instead of GPMP.
* Network predicts x₀ (Diffuser's default) instead of ε; cosine instead of exponential noise schedule
  (both still 25 steps). Reason: ε-prediction gave jittery joint trajectories (MATHS.md §2).
* Start/goal are inpainted, exactly as in the paper. (A FiLM-conditioned variant was tried as an ablation: no gain.)
* Obstacle layout: our own fixed 10-sphere "Panda Spheres" scene (the paper's exact positions are in its
  code, not the paper).
* Guidance weights: tuned on validation contexts (paper doesn't state them).
* Hardware: Apple M4 GPU vs RTX 3090, so timings are not directly comparable.

## Numbers for your cue card (Panda Spheres, 100 contexts × 100 samples)

* MPD: **99% success**, **71% of samples collision-free**, **0.7% of waypoints in collision**, 2.5 s for 100 plans.
* Prior without guidance: 27% collision-free, 19% waypoints in collision → guidance is what makes it safe.
* Trajopt with the same costs and no prior: 65.5% collision-free, 3.8% in collision, 5.0 s.
* Unseen obstacles: MPD 97% success, 53% collision-free; prior alone 40% success; trajopt 34% collision-free.
* Paper (Table I): 100% success, 1.2% in collision; unseen obstacles 93% success.
* Physics: tracking error ≈ 0.003 rad; 5 of 6 rollouts with zero contact.

## Delivery tips

1. **Lead with the video.** Put slide 9 earlier (after slide 2) if the audience is non-specialist.
2. One equation per slide, and say in words what each symbol does before you show it.
3. Practise the guidance derivation (MATHS.md §4) until you can do it on a whiteboard in 1 minute.
   It is the single most impressive thing you can show you understand.
4. Know the numbers: success %, collision-free %, planning time. Have them on a cue card.
5. Prepare for "what did *you* do?": list the implementation pieces (env, FK + spheres, RRT-Connect,
   training, guidance, benchmark, physics execution) and the extra experiments.
6. Questions you should expect are in MATHS.md §9.
