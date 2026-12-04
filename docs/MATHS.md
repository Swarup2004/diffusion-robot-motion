# The maths behind the project

This document goes from zero to the full method, in the order you would explain it to an examiner.
Notation: a trajectory is τ, a diffusion step is t (1…T), a waypoint index is h (1…H).

---

## 1. The problem: motion planning

A robot arm with joint vector q ∈ ℝ⁷ (Franka Panda) must move from a start configuration q_s to a goal
configuration q_g without hitting anything. We represent the motion as a **trajectory**

  τ = (s_1, …, s_H),  s_h = [q_h, q̇_h] ∈ ℝ¹⁴,  H = 64 waypoints over 5 s  ⇒  τ ∈ ℝ^{64×14}.

Classical planning-as-optimisation writes this as

  τ* = argmin_τ  Σ_i λ_i c_i(τ)  subject to s_1 = start, s_H = goal,

with costs c_i for collision, smoothness and joint limits. This objective is **non-convex** (obstacles
split the space into many "homotopy classes": go left / right / over an obstacle), so gradient
optimisation from a straight-line guess gets stuck in bad local minima. Sampling planners (RRT-Connect)
always find *a* path but are slow and produce jerky, random-looking motions.

**MPD's idea:** learn a *prior* p(τ) over good trajectories from expert demonstrations with a diffusion
model, then plan by sampling from the posterior p(τ | no collision, smooth) ∝ p(τ)·exp(−Σλ_i c_i(τ)).
The prior puts samples in good homotopy classes, the costs fix the details.

---

## 2. Diffusion models (DDPM) in four equations

**Forward process (adding noise).** Fix a noise schedule β_1…β_T (here T = 25), α_t = 1 − β_t,
ᾱ_t = ∏_{k≤t} α_k. Then

  q(τ_t | τ_0) = 𝒩( √ᾱ_t τ_0, (1 − ᾱ_t) I )   ⇔   τ_t = √ᾱ_t τ_0 + √(1−ᾱ_t) ε,  ε ~ 𝒩(0, I).

At t = T, ᾱ_T ≈ 0, so τ_T is pure Gaussian noise.

**Training (learning to denoise).** A network ε_θ(τ_t, t) predicts the noise that was added:

  L(θ) = 𝔼_{τ_0 ~ data, t, ε} ‖ ε − ε_θ(√ᾱ_t τ_0 + √(1−ᾱ_t) ε, t) ‖².

*Why this works (the one-line justification):* by Tweedie's formula, predicting ε is equivalent to
estimating the **score** ∇_{τ_t} log p_t(τ_t) = −ε_θ / √(1−ᾱ_t), i.e. the direction towards
higher data density. DDPM's loss is a re-weighted variational lower bound on log p(τ_0).

**Reverse process (sampling).** Start from τ_T ~ 𝒩(0, I) and repeat for t = T…1:

  μ_t = (1/√α_t) ( τ_t − β_t/√(1−ᾱ_t) · ε_θ(τ_t, t) ),   τ_{t−1} = μ_t + σ_t z,  z ~ 𝒩(0, I),

with σ_t² = β_t (1−ᾱ_{t−1})/(1−ᾱ_t) (the true posterior variance of q(τ_{t−1} | τ_t, τ_0)).

**What we predict: x₀ instead of ε.** The two are equivalent re-parameterisations:
x̂₀ = (τ_t − √(1−ᾱ_t) ε̂)/√ᾱ_t. The paper states ε-prediction. In our runs, ε-prediction left
visible high-frequency jitter in the joint trajectories (smoothness metric ≈ 11 vs 0.007 for the expert
data), because small ε errors at low noise accumulate over the chain. Predicting x̂₀ directly (the
default in Diffuser, which MPD builds on) gave smooth outputs (≈ 0.7 after only 3k training steps),
because the 1-D convolutional output is itself a smooth signal. The reverse mean then uses the Gaussian
posterior q(τ_{t−1} | τ_t, x̂₀):

  μ_t = √ᾱ_{t−1} β_t /(1−ᾱ_t) · x̂₀ + √α_t (1−ᾱ_{t−1})/(1−ᾱ_t) · τ_t.

**Noise schedule.** MPD uses an *exponential* schedule. We use the cosine schedule of Nichol & Dhariwal
(2021), ᾱ_t = f(t)/f(0), f(t) = cos²((t/T + s)/(1 + s) · π/2), still with T = 25. It spreads the
mid-noise levels (where the sampler decides which way around an obstacle to go) over ~10 of the 25
steps; the exponential schedule squeezed them into the last 2–3 steps.

---

## 3. Conditioning on start and goal

**Inpainting (the paper's method).** At every reverse step we overwrite the first and last waypoint with
the known states: τ_t[1] ← [q_s, 0], τ_t[H] ← [q_g, 0] (rest-to-rest motion). The U-Net's convolutions
then make the inner waypoints consistent with the fixed ends. During training we do the same to the
noisy input and exclude the two fixed waypoints from the loss. This is the "Diffuser" trick
(Janner et al., 2022).

**FiLM conditioning (an ablation we tried).** We also trained a variant that feeds [q_s, q_g] to every
residual block through the same FiLM layers as the time embedding, so the network estimates
p(τ | q_s, q_g) instead of p(τ). It did **not** help (68% vs 71% collision-free samples): once the data
had clearance, the paper's inpainting alone was enough. The headline model therefore uses the paper's
inpainting-only conditioning.

---

## 4. Planning as inference: cost guidance

We want samples from p(τ | O) ∝ p(τ) · exp(−J(τ)), J = Σ_i λ_i c_i, where O = "optimal" (no collision,
smooth). With a Gaussian reverse step p(τ_{t−1} | τ_t) = 𝒩(μ_t, Σ_t) and a first-order Taylor expansion
of J around μ_t:

  p(τ_{t−1} | τ_t, O) ∝ 𝒩(τ_{t−1}; μ_t, Σ_t) · exp(−J(μ_t) − ∇J(μ_t)ᵀ(τ_{t−1} − μ_t))
                     = 𝒩(τ_{t−1}; μ_t − Σ_t ∇J(μ_t), Σ_t).

So **guidance is just a gradient step on the mean** (paper's Algorithm 1, with Σ_t dropped in practice):

  τ_{t−1} = μ_t − Σ_i λ_i ∇_τ c_i(μ_t) + σ_t z.

We apply a few gradient steps per reverse step, only in the last half of denoising (early on, μ_t is too
noisy for the costs to mean anything), plus 5 noise-free guided steps at t = 0.

### The costs

**Collision (sphere SDF).** The arm is covered by K = 34 spheres (centre c_k(q), radius r_k), fitted by
k-means on the Panda's collision meshes and moved by a differentiable forward-kinematics chain read
from the MuJoCo model (matches MuJoCo to 3×10⁻⁷ m). Signed distance to obstacle j (sphere o_j, ρ_j):

  d_kj(q) = ‖c_k(q) − o_j‖ − r_k − ρ_j,   c_coll(q) = Σ_k Σ_j max(0, ε − d_kj(q)),  ε = 3 cm.

This is a hinge: zero when every sphere is ε-clear, linear penetration otherwise. Its gradient pushes
each penetrating sphere straight out of the obstacle; the chain rule through FK turns that into joint
motions (∂c/∂q = Σ (∂c/∂c_k)(∂c_k/∂q), the Jacobian transpose).

**Smoothness (Gaussian-process prior).** A constant-velocity GP says s_{h+1} ≈ Φ s_h with
Φ = [[I, Δt I],[0, I]]. The cost is the negative log of that prior:

  c_GP(τ) = ½ Σ_h ‖ s_{h+1} − Φ s_h ‖²_{Q⁻¹}  (position residual weighted 1/Δt², velocity residual 1).

It penalises positions that disagree with velocities and sudden velocity changes (acceleration).

**Joint limits.** c_lim = Σ_h ‖max(0, q_h − q_max)‖² + ‖max(0, q_min − q_h)‖².

---

## 5. Network: temporal U-Net

The trajectory is treated as a 1-D signal with 14 channels and 64 time steps. A U-Net of 1-D
convolutions (kernel 5) downsamples 64 → 32 → 16 waypoints (64/128/256 channels), then upsamples with
skip connections. Each residual block receives the diffusion step t through a sinusoidal embedding and
**FiLM** (feature-wise scale and shift: h ← h·(1+γ(t)) + β(t)). 4.5 M parameters. Convolutions give
the right inductive bias: nearby waypoints are strongly correlated, so smoothness is "built in".

---

## 6. Expert data

For each of 500 random (start, goal) contexts (the paper's number; we also trained on 2,500 as an
extension) we produce 20 trajectories:

1. **RRT-Connect** (Kuffner & LaValle 2000): grow two random trees from start and goal in joint space,
   each step extends one tree towards a random sample and greedily *connects* the other tree to it.
   Probabilistically complete; every edge is collision-checked with MuJoCo's exact mesh collision.
2. **Shortcutting**: repeatedly try to replace a sub-path by a straight segment if it is collision-free.
3. **Resample** to 64 waypoints equally spaced in arc length.
4. **Smoothing**: gradient steps on Σ‖q_{h+1} − q_h‖² (a discrete Laplacian), accepted only while the
   path stays collision-free. (The paper uses GPMP optimisation here; this is our cheaper stand-in.)

**Clearance matters.** All expert planning uses obstacles inflated by 5 cm (MuJoCo contact margin).
Our first dataset used no margin: shortcutting and smoothing pulled every path until it grazed an
obstacle, so a smooth 0.1 rad perturbation made 70% of expert paths collide. A diffusion model that
reproduced the data almost perfectly (samples were as close to the experts as the experts were to each
other) still produced mostly colliding paths. The paper's GPMP stage avoids this by optimising with a
collision margin ε. Lesson: the prior can only be as safe as the data's clearance.

Because RRT is random, the 20 trajectories per context land in **different homotopy classes**. This
multimodality is exactly what a diffusion model can represent and a regression model cannot (it would
average "left of the obstacle" and "right of the obstacle" into "through the obstacle").

---

## 7. Metrics (the paper's, plus one)

* **T**: wall time to produce the batch for one context (100 samples).
* **S (success)**: 1 if at least one sample is collision-free (paper's definition).
* **Collision-free samples %**: fraction of the batch that is collision-free. Not in the paper; more
  informative than S.
* **I (collision intensity)**: % of waypoints in collision.
* **PL**: joint-space path length Σ‖q_{h+1} − q_h‖ of the collision-free samples.
* **Smoothness**: Σ‖q_{h+1} − 2q_h + q_{h−1}‖² (discrete acceleration).
* **Var**: Σ_h Σ_j Var(q_{h,j}) across collision-free samples, i.e. diversity of the solutions.

Collision checks use MuJoCo's exact meshes, densified between waypoints to 0.03 rad. This is
**stricter** than the guidance model (spheres) and than waypoint-only checking.

---

## 8. Execution in physics

The chosen plan (collision-free, lowest length + smoothness score) is executed in MuJoCo with
**computed-torque control**, the textbook controller for a torque-controlled arm like the Panda:

  τ = M(q) ( q̈_ref + K_p (q_ref − q) + K_d (q̇_ref − q̇) ) + C(q, q̇) q̇ + g(q),  K_p = 400, K_d = 40,

clipped to the real Panda's torque limits (87 N·m for joints 1–4, 12 N·m for 5–7). If the model were
exact, the tracking error e = q_ref − q would obey ë + K_d ė + K_p e = 0, a critically damped
second-order system with natural frequency √K_p = 20 rad/s. q̇_ref and q̈_ref come from finite
differences of the 64 waypoints over 5 s. We log the tracking error and any physical contact between the robot and the obstacles.

---

## 9. Likely examiner questions, with short answers

* *Why diffusion and not a VAE/GAN?* Diffusion covers all modes (no mode collapse like a GAN, no blurry
  averaging like a VAE with a Gaussian decoder) and its iterative sampling lets us inject cost gradients
  at every step. The paper's CVAE baselines do much worse.
* *Why not just optimise?* The objective is non-convex; optimisation from a straight line fails when
  the line passes through obstacles. The diffusion prior supplies good initial guesses in many homotopy
  classes at once (100 in parallel on the GPU).
* *Why not just RRT?* RRT works but is sequential, slow per sample, and the paths need post-processing.
  The diffusion model amortises the planning cost into training.
* *What is guidance, mathematically?* Sampling from prior × likelihood; a first-order Taylor expansion
  makes it a gradient step on the reverse-step mean (Section 4).
* *How do new obstacles work?* The prior never saw them; only the collision cost knows them. That is the
  "Extra Obstacles" experiment.
* *What are the limits?* One model per environment (the obstacles are not an input), and spheres
  approximate the robot. Also, success depends on the prior having seen similar contexts.
