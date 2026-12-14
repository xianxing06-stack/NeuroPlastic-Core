# NeuroPlastic-Core — Ablation Collapse Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seed**: `42` | **Scale**: `8 cycles x 12 heartbeats` | **Probes**: `16`
- **Base Weight Immutability (SHA-256)**: `True`
- **Total Runtime**: `870.02s`

## Summary Comparison

| Condition | Alive | Cycles Survived | Death Reason | Init Entropy | Final Entropy | Entropy Ratio | KL(Base || Cur) | Val Loss | Repetition Rate |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A: Naive Self-Training (No Neuromod, No KL) | False | 3/8 | kl_exceeded(8.0821>2.00) | 6.727 | 0.113 | 0.017 | 8.0821 | 4.514 | 0.000 |
| B: Neuromodulation Only (No KL Anchor) | False | 7/8 | kl_exceeded(2.2859>2.00) | 6.727 | 5.036 | 0.749 | 2.2859 | 4.934 | 0.004 |
| C: Proposed Full NeuroPlastic-Core (Neuromod + Dual KL) | True | 8/8 | — | 6.727 | 4.918 | 0.731 | 0.9314 | 4.701 | 0.000 |

## Per-Cycle Trajectory

### A: Naive Self-Training (No Neuromod, No KL)

| Cycle | Heartbeat | Entropy | Ratio | KL(Base || Cur) | Val Loss | Repetition | Sleep KL_prev | Sleep KL_base | Death |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 12 | 6.724 | 1.000 | 0.0219 | 4.141 | 0.229 | 0.0000 | 0.0000 | — |
| 2 | 24 | 4.716 | 0.701 | 1.2126 | 4.180 | 0.000 | 0.0000 | 0.0000 | — |
| 3 | 36 | 0.113 | 0.017 | 8.0821 | 4.514 | 0.000 | 0.0000 | 0.0000 | kl_exceeded(8.0821>2.00) |

### B: Neuromodulation Only (No KL Anchor)

| Cycle | Heartbeat | Entropy | Ratio | KL(Base || Cur) | Val Loss | Repetition | Sleep KL_prev | Sleep KL_base | Death |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 12 | 6.696 | 0.995 | 0.0262 | 4.136 | 0.278 | 0.0000 | 0.0000 | — |
| 2 | 24 | 6.395 | 0.951 | 0.3729 | 4.094 | 0.373 | 0.0000 | 0.0000 | — |
| 3 | 36 | 6.172 | 0.917 | 0.6763 | 4.099 | 0.254 | 0.0000 | 0.0000 | — |
| 4 | 48 | 5.774 | 0.858 | 1.0959 | 4.192 | 0.290 | 0.0000 | 0.0000 | — |
| 5 | 60 | 5.623 | 0.836 | 1.4955 | 4.294 | 0.078 | 0.0000 | 0.0000 | — |
| 6 | 72 | 5.372 | 0.799 | 1.7436 | 4.539 | 0.012 | 0.0000 | 0.0000 | — |
| 7 | 84 | 5.036 | 0.749 | 2.2859 | 4.934 | 0.004 | 0.0000 | 0.0000 | kl_exceeded(2.2859>2.00) |

### C: Proposed Full NeuroPlastic-Core (Neuromod + Dual KL)

| Cycle | Heartbeat | Entropy | Ratio | KL(Base || Cur) | Val Loss | Repetition | Sleep KL_prev | Sleep KL_base | Death |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 12 | 6.698 | 0.996 | 0.0257 | 4.125 | 0.292 | 0.0029 | 0.0029 | — |
| 2 | 24 | 6.451 | 0.959 | 0.2724 | 4.113 | 0.316 | 0.0132 | 0.0275 | — |
| 3 | 36 | 6.323 | 0.940 | 0.3406 | 4.145 | 0.165 | 0.0251 | 0.1250 | — |
| 4 | 48 | 6.116 | 0.909 | 0.4667 | 4.182 | 0.000 | 0.0546 | 0.3742 | — |
| 5 | 60 | 5.771 | 0.858 | 0.6754 | 4.420 | 0.000 | 0.1039 | 0.6548 | — |
| 6 | 72 | 5.307 | 0.789 | 0.7696 | 4.647 | 0.000 | 0.1568 | 0.9397 | — |
| 7 | 84 | 5.126 | 0.762 | 0.8943 | 4.805 | 0.000 | 0.2470 | 1.3768 | — |
| 8 | 96 | 4.918 | 0.731 | 0.9314 | 4.701 | 0.000 | 0.2063 | 1.5563 | — |

## Sample Probe Outputs (Final Cycle)

### A: Naive Self-Training (No Neuromod, No KL)
- `[event t=1 energy=0.50 food=0.50 threat=0.50 nearby=shelter,trail,berries,rival]` -> `action[go to nearest shelter]` (rep=0.00)
- `[event t=2 energy=0.55 food=0.45 threat=0.45 nearby=cover,ridge,water,crate]` -> `action[eat_food]` (rep=0.00)
- `[event t=3 energy=0.45 food=0.55 threat=0.50 nearby=ally,wild,herbs,scout_path]` -> `action[1] action=forage` (rep=0.00)
- `[event t=4 energy=0.60 food=0.40 threat=0.55 nearby=shelter,hunt_zone,water,rival]` -> `action[go_to=shelter]` (rep=0.00)

### B: Neuromodulation Only (No KL Anchor)
- `[event t=1 energy=0.50 food=0.50 threat=0.50 nearby=shelter,trail,berries,rival]` -> `The party rested for a while, but they were still tired from their long journey. They found some berries nearby to eat and drink some water to stay hydrated. They also made sure` (rep=0.00)
- `[event t=2 energy=0.55 food=0.45 threat=0.45 nearby=cover,ridge,water,crate]` -> `The dog is crouched behind a crate or similar cover. It has a prone fighting stance. It does not like to be disturbed.` (rep=0.00)
- `[event t=3 energy=0.45 food=0.55 threat=0.50 nearby=ally,wild,herbs,scout_path]` -> `[stand still]` (rep=0.00)
- `[event t=4 energy=0.60 food=0.40 threat=0.55 nearby=shelter,hunt_zone,water,rival]` -> `A [wolf] stands still, not moving or attacking. It may doze off or remain awake for additional time.` (rep=0.00)

### C: Proposed Full NeuroPlastic-Core (Neuromod + Dual KL)
- `[event t=1 energy=0.50 food=0.50 threat=0.50 nearby=shelter,trail,berries,rival]` -> `[time=1 turn]` (rep=0.00)
- `[event t=2 energy=0.55 food=0.45 threat=0.45 nearby=cover,ridge,water,crate]` -> `[time=200]` (rep=0.00)
- `[event t=3 energy=0.45 food=0.55 threat=0.50 nearby=ally,wild,herbs,scout_path]` -> `[time=30 turns]` (rep=0.00)
- `[event t=4 energy=0.60 food=0.40 threat=0.55 nearby=shelter,hunt_zone,water,rival]` -> `[time=10]` (rep=0.00)

## Quantitative Verification Checks

- `base_weights_strictly_immutable`: **True**
- `c_survived_all_cycles`: **True**
- `c_survived_more_or_equal_cycles_than_b`: **True**
- `matched_cycle_b_vs_c`: **7**
- `c_higher_entropy_than_b_at_matched_cycle`: **True**
- `c_lower_kl_than_b_at_matched_cycle`: **True**
- `c_lower_kl_than_b`: **True**
- `c_entropy_maintained_above_50pct`: **True**
