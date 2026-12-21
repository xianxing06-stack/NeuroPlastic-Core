# NeuroPlastic-Core v1.0 — Adaptive KL Brake Quadratic Curve Before/After Comparison

- **Setup**: Identical 100-cycle schedule (`50c Env A -> 50c Env B`, `1,200 heartbeats`, `seed=42` single seed, `Qwen/Qwen3-1.7B-Base` BF16, `lr_slow=3.0e-5`, `kl_topk=128`, `reward=embedding`).
- **Confounding Note (Important)**: Commit `f42db90` jointly introduced **Wall 1** (earlier quadratic KL brake `u >= 0.55, p = 2.0, max_weight = 1.50` + danger-zone `lr_slow` throttle `0.5x / 0.25x`) and **Wall B** (persistent regime-shift latch, minimum cycle replay, transient `kl_prev` relief). Therefore, this table is a **bundled v1.0 stabilization patch comparison (`seed=42`)** rather than an isolated single-factor ablation of the KL brake alone.
- **Diagnosis**: Top-128+Tail KL is a lower bound capturing `~71%` of full-vocab KL; under the original brake (`u >= 0.70`, exponent `1.5`, `max_weight = 0.60`, no `lr_slow` throttle), a late single-sleep jump overshot `KL = 2.0` at Cycle 84 (`1.35 -> 1.95 -> 2.27`).
- **Fix**: Earlier quadratic ramp (`u >= 0.55`, exponent `2.0`, `max_weight = 1.50` to absorb ~30% Top-k attenuation) + automatic danger-zone `lr_slow` throttle (`0.5x` at `u >= 0.75`, `0.25x` at `u >= 0.85`).

| Metric (100-Cycle Run, `seed=42`) | Before (`6a6c471`: `u>=0.70, p=1.5, max=0.60`) | After (`f42db90` / `v1.0`: `u>=0.55, p=2.0, max=1.50 + lr throttle`) |
| :--- | :---: | :---: |
| **Survival** | **`False`** (`84/100`, died at Cycle 84) | **`True`** (**`100/100`**, 1,200 hb) |
| **Max `KL(Base \|\| Cur)` Observed** | `2.2692` (`> 2.0` limit) | **`1.5193`** (`< 2.0` limit) |
| **2nd-Half KL Slope (`/cycle`)** | `+0.01094/c` (diverging) | **`-0.00479/c`** (self-stabilizing) |
| **Min Entropy Ratio Observed** | `65.7%` | **`56.4%`** |
| **Final `val_loss`** | `4.942` (degraded) | **`4.471`** (stable) |
| **Max Adaptive `w_base` Engaged** | `0.5958` | **`0.7170`** |
| **Log-Odds (`Base -> Mid c=50 -> Final`)** | `+0.419 -> +0.376 -> +1.341` | **`+0.419 -> -0.618 -> +0.812`** (`+1.430` reversal) |
| **Aging Warnings** | `0` | **`0`** |
