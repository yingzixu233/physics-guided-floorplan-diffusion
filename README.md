# Physics-Guided Diffusion for Warmer Floor Plans

**Can a diffusion model be steered by a PDE solver, so the floor plans it draws also lose less heat in winter?**

A denoising diffusion model (DDPM) learns what a plausible floor plan looks like. A differentiable finite-difference heat solver scores each plan's winter thermal performance. During sampling, the solver's gradient nudges every denoising step, so the model generates plans that look like floor plans *and* keep the house warmer.

*CEE292 · Scientific Machine Learning, final project.* Everything runs in one PyTorch notebook on a laptop CPU.

![Results overview](assets/poster_p3_results.png)

## Highlights

| | |
|---|---|
| **+2.87 °C** | mean indoor temperature gain at fixed heating power (full guidance, s = 2); 98 % of plans improve |
| **95.8 %** | geometrically valid plans with guidance (89.6 % without) |
| **+1.74 °C** | layout-only guidance: same window area, warmer than training plans with equal glazing |
| **0.98 M** | U-Net parameters, trained in 19.5 min on a laptop CPU, never sees the physics |

## How it works

![Approach](assets/poster_p2_approach.png)

1. **Data.** 8,000 procedural 32 × 32 plans (12.8 m × 12.8 m house): random binary space partition into 3–8 rooms, a 2-cell door in every partition, 1–2 windows per room on facade sides. Two binary channels: *wall* and *window*.
2. **Physics.** Winter steady state in plan view, $-\nabla\cdot(k\nabla T) = q$, outdoor 0 °C. Conductivity: air 1, wall 0.03, window 0.3. A **fixed total heating power** is spread over the air cells. Score: mean indoor temperature $\bar T$ (higher means a smaller heat-loss coefficient $UA$). The solver accepts soft masks, so $\bar T$ is differentiable with respect to the plan; energy balance holds to 1e-15.
3. **Generative model.** DDPM, 250 cosine-schedule steps, small U-Net predicting noise.
4. **Physics guidance.** At each reverse step:

```
x̂₀ = (xₜ − √(1−ᾱₜ) · ε_θ(xₜ, t)) / √ᾱₜ        # denoiser's guess of the clean plan
x̂₀ ← x̂₀ + s · ∇T̄(x̂₀) / max|∇T̄|                # nudge up the solver's gradient
xₜ₋₁ ~ q(xₜ₋₁ | xₜ, x̂₀)                        # usual DDPM posterior step
```

Two modes: **full** (gradient may change walls and windows) and **layout-only** (gradient masked to interior walls, so windows are left to the model).

## Results

All numbers below come from the **exact** solver applied to the final binary plans; 48 plans per setting, all starting from the same noise.

| Setting | Valid % | Mean T (°C) | ΔT vs unguided (paired) | Improved | Window cells |
|---|---:|---:|---:|---:|---:|
| Training data | 100.0 | 20.45 | – | – | 28.0 |
| Unguided | 89.6 | 21.55 | – | – | 25.7 |
| Full, s = 0.5 | 91.7 | 23.19 | +1.64 ± 1.25 | 96 % | 22.5 |
| Full, s = 1 | 93.8 | 24.16 | +2.61 ± 1.77 | 98 % | 20.7 |
| Full, s = 2 | 95.8 | 24.42 | +2.87 ± 1.88 | 98 % | 20.2 |
| Layout-only, s = 2 | 87.5 | 23.29 | +1.74 ± 1.64 | 94 % | 26.2 |
| Best-of-5 unguided (equal compute) | 100.0 | 24.73 | +3.18 | – | 19.8 |

<p align="center"><img src="assets/samples_grid.png" width="90%"><br><em>The same 8 noise seeds under each setting (title = exact mean indoor temperature).</em></p>

<p align="center"><img src="assets/best_of_n_baseline.png" width="90%"><br><em>Left: best-of-N selection vs guidance at equal compute. Right: layout-only guided plans (blue) sit above the training cloud, warmer at the same glazing.</em></p>

<p align="center"><img src="assets/seed0_comparison.png" width="60%"><br><em>Seed 0 (not cherry-picked): unguided vs full s = 2 vs layout-only s = 2, with temperature fields.</em></p>

### What we learned

- **Guidance works, mostly by shrinking windows.** In the training data, temperature and window area correlate at −0.94; full guidance moves along that trade-off.
- **Selection is a strong baseline.** A guided batch costs about 5× an unguided one. Keeping the warmest of 5 unguided plans gains +3.18 °C, slightly more than guidance on the plain objective.
- **Only guidance leaves the trade-off.** Selection can only pick among plans the model already draws; layout-only guidance *edits* plans and produces houses warmer than any training plan with the same glazing. Guidance pays off when the objective is constrained.
- **The objective can be gamed.** With heating set per air cell, the model "warmed" plans by deleting walls. Fixing the total heating power closed the loophole.

## Limitations and next steps

- Procedural square plans and 2-D steady conduction only; next: real plans (RPLAN).
- Daylight, ventilation and door connectivity are not scored, so thermal-only guidance trades daylight for warmth; these could be added as objective terms or constraints.
- The dense 1024 × 1024 solve makes guidance ~5× slower; a trained FNO surrogate could cut that cost.

## Repository layout

```
├── notebooks/floorplan_diffusion.ipynb   # full project, with outputs (start here)
├── src/floorplan_diffusion.py            # same code exported as a script
├── poster/Physics-Guided_Diffusion_for_Floor_Plans.pdf
├── assets/                               # figures used in this README
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/floorplan_diffusion.ipynb
# or: python src/floorplan_diffusion.py
```

Runs on CPU (training ≈ 20 min; 48 plans sample in ≈ 22 s unguided, ≈ 2 min guided). Set `QUICK = True` in the first code cell for a tiny debugging run.

## References

1. M. A. Shabani, S. Hosseini, Y. Furukawa. *HouseDiffusion: Vector Floorplan Generation via a Diffusion Model with Discrete and Continuous Denoising.* CVPR 2023. [arXiv:2211.13287](https://arxiv.org/abs/2211.13287)
2. P. Zeng et al. *GreenPlanner: Practical Floorplan Layout Generation via an Energy-Aware and Function-Feasible Generative Framework.* 2025 preprint. [arXiv:2512.00406](https://arxiv.org/abs/2512.00406)
3. P. Dhariwal, A. Nichol. *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS 2021. [arXiv:2105.05233](https://arxiv.org/abs/2105.05233)
4. H. Chung et al. *Diffusion Posterior Sampling for General Noisy Inverse Problems.* ICLR 2023. [arXiv:2209.14687](https://arxiv.org/abs/2209.14687)
5. F. Mazé, F. Ahmed. *Diffusion Models Beat GANs on Topology Optimization.* AAAI 2023. [arXiv:2208.09591](https://arxiv.org/abs/2208.09591)
6. J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
