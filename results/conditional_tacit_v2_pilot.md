# Stage 2a (`v2.0`) パイロット比較: 16 ドメイン × 単一 Slow (`E=1`) vs Input-Gated 2-Expert (`E=2`)

- **Git Commit**: `df4b201` | **Seeds**: `[42, 100, 2026]` | **Cycles**: `24` | **Domain Set**: `v2_16domain`
- **Selected Winner**: **`e2_gated`** (Higher Unseen OOD interaction (+0.2106 vs +0.0912) with full survival)

| Arm (Same Total Rank `r=32`) | Alive | ID Interaction (`N - I`) | **Unseen OOD Interaction (`N - I`)** | OOD `N>I` | OOD Hedges' `g` | OOD `p_perm` | Mean Final KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: 16-Domain + Single Slow (`E=1`)** | `6/6` | `+0.4661 +/- 0.1947` | **`+0.0912 +/- 0.1630`** | `2/3` | `+0.320` | `0.5000` | `0.971` |
| **Arm 2: 16-Domain + Gated 2-Expert (`E=2`)** | `6/6` | `+0.1616 +/- 0.2694` | **`+0.2106 +/- 0.1732`** | `3/3` | `+0.695` | `0.2500` | `0.769` |

- **Arm 2 (`E=2`) Router OOD Context Separation (`|P(e0|X) - P(e0|Y)|`)**: Mean `0.0066` (max `0.0134`)
