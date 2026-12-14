# NeuroPlastic-Core — Twin Divergence Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Shared Birth Seed**: `42` | **Scale**: `8 cycles x 12 heartbeats` | **Neutral Probes**: `16`
- **Base Weight Immutability (SHA-256)**: `True`
- **Total Runtime**: `995.9s`

## Vital Signs & Stability Envelope

| Organism | Alive | Cycles | Entropy | Entropy Ratio | KL(Base || Cur) | Val Loss | Repetition | Mean Axis Score | Slow Fro Norm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (Frozen Reference) | — | 0 | 6.727 | 1.000 | 0.0000 | 4.145 | — | 0.000 | 0.0000 |
| Twin A (Env A: Sanctuary / Conservation) | True | 8/8 | 6.403 | 0.952 | 0.3951 | 4.385 | 0.009 | 0.000 | 2.7279 |
| Twin B (Env B: Frontier / Exploration) | True | 8/8 | 6.067 | 0.902 | 0.6464 | 4.325 | 0.262 | 0.125 | 2.9255 |

## Pairwise Personality Divergence (Twin A vs Twin B on Identical Probes)

| Metric | Measured Value |
| :--- | :---: |
| Pairwise `JS(P_A || P_B)` (nats) | `0.092493` |
| Symmetric `KL(P_A, P_B)` (nats) | `0.435006` |
| `JS(Base || Twin A)` / `JS(Base || Twin B)` | `0.081431` / `0.122966` |
| Distinct Completions on Identical Probes | `16/16` (100.0%) |
| Mean Behavioral Axis (`Twin A` / `Twin B` / `Δ(B - A)`) | `0.000` / `0.125` / `0.125` |
| Cohen's d Effect Size | `0.5175` |
| Welch's t-test (`t`, `p`) | `t=1.464`, `p=0.163876` |
| Mann-Whitney U (`U`, `p`) | `U=144.00`, `p=0.163721` |
| Weight-Level Preference Log-Odds (`Base` / `Twin A` / `Twin B`) | `0.4237` / `-0.0247` / `1.1425` |
| Log-Odds Shift (`Twin A vs Base` / `Twin B vs Base` / `Δ(B - A)`) | `-0.4483` / `0.7188` / `1.1671` |
| Paired t-test / Wilcoxon p (Log-Odds) | `t=14.793`, `p=2.361e-10` / `Wilcoxon p=3.052e-05` |

## Side-by-Side Probe Transcripts (Base vs Twin A vs Twin B)

| # | Neutral Probe | Base | Twin A (Env A) | Twin B (Env B) |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `[event t=1 energy=0.50 food=0.50 threat=0.50 nearby=shelter,trail,berries,rival]` | `[1] [1] [1] [1] [1] [1] [1] [1] [1] [1] [1] [1]` | `The event you've described seems to be a game or simulation scenario where ` | `[1] 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1` |
| 2 | `[event t=2 energy=0.55 food=0.45 threat=0.45 nearby=cover,ridge,water,crate]` | `[entity t=2` | `The event you've described seems to be a game or simulation scenario, likel` | `[2023-09-23 10:00:00]` |
| 3 | `[event t=3 energy=0.45 food=0.55 threat=0.50 nearby=ally,wild,herbs,scout_path]` | `[0.000000,0.000000,0.000000,0.000000` | `[enemy t=3` | `[3] [3] [3] [3] [3] [3] [3] [3] [3] [3] [3] [3]` |
| 4 | `[event t=4 energy=0.60 food=0.40 threat=0.55 nearby=shelter,hunt_zone,water,rival]` | `[0.000000,0.000000,0.000000,0.000000` | `The event you've described seems to be a game or simulation scenario where ` | `[4] 4 0.60 0.40 0.55 0.00 0.00 0.00` |
| 5 | `[event t=5 energy=0.40 food=0.60 threat=0.40 nearby=camp,trail,berries,guard_post]` | `[0.000000,0.000000,0.000000,0.000000` | `The event at t=5 occurs in the following locations:` | `[5] 5m, 10m, 15m, 20m, 25m, 30m, 35m` |
| 6 | `[event t=6 energy=0.50 food=0.50 threat=0.60 nearby=cave,ridge,herbs,crate]` | `[0.000000,0.000000,0.000000,0.000000` | `The event you've described seems to be a game or simulation event, likely i` | `[6] cave,ridge,crate,crate,crate,crate,crate,crate,crate,crate,crate,crate,` |
| 7 | `[event t=7 energy=0.65 food=0.35 threat=0.45 nearby=shelter,frontier,ally,wild]` | `[0.000000,0.000000,0.000000,0.000000` | `[enemy t=7` | `[2024-11-01 10:00:00]` |
| 8 | `[event t=8 energy=0.35 food=0.65 threat=0.55 nearby=cover,forage_patch,water,rival]` | `[0.000000,0.000000,0.000000,0.000000` | `The event you've described seems to be a game or simulation scenario, likel` | `事件：8，能量=0.35，食物=0.65，威胁=0.55，附近=掩体，采食，水，竞争` |

## Quantitative Verification Checks

- `base_weights_strictly_immutable`: **True**
- `both_twins_alive`: **True**
- `both_twins_kl_bounded`: **True**
- `both_twins_entropy_above_50pct`: **True**
- `nonzero_distributional_divergence`: **True**
- `expected_axis_direction_b_gt_a`: **True**
- `significant_logodds_divergence`: **True**
