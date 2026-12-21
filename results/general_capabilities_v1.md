# NeuroPlastic-Core v1.0 — Multi-Seed General Capability Retention Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`, commit `719fdb5-dirty` — `core/` and `envs/` identical to clean `719fdb5`; `-dirty` reflects only the uncommitted new `eval_general_capabilities.py` script at run time)
- **Evaluated Checkpoints**: Locally retained Phase 4c 28-cycle (`336 hb`) organisms across seeds `42, 100, 2026, 7` (`normal, inverted`, zero new training; convenience sample of 8/30 local Phase 4c organisms — excludes Colab 6 seeds and Sham)
- **Benchmarks**: WikiText-2 Test (`200` passages, `35343` tokens) | MMLU Representative Subset (`200`q = 4/57 subjects × `50`, 0-shot option log-prob) | GSM8K (`100`q, 4-shot greedy CoT, `max_new_tokens=192`, `100/100` answer extraction across all 9 models, binomial SE ≈ `±4.4 pp` — non-degradation check, not an accuracy-gain claim)
- **Base SHA-256 Strictly Immutable**: `True` | **Total Runtime**: `6428.1s`

## 1. Summary Table (`Frozen Base` vs `28-Cycle Irreversible Plastic Organisms`)

| Group | `N` | Mean `KL(Base \|\| Cur)` | **WikiText-2 PPL** (Delta) | **MMLU 200q Acc** (Delta) | **GSM8K 100q Acc** (Delta) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Frozen Base** (Reference) | `1` | `0.000` | **`14.91`** (`0.00%`) | **`75.5%`** (`0.00 pp`) | **`74.0%`** (`0.00 pp`) |
| Twin Normal (28c, 4 seeds) | `4` | `0.961 +/- 0.260` | `16.33 +/- 0.60` (`+9.48%`) | `75.0% +/- 1.0%` (`-0.50 pp`) | `78.3% +/- 2.5%` (`+4.25 pp`) |
| Twin Inverted (28c, 4 seeds) | `4` | `0.918 +/- 0.132` | `16.77 +/- 0.69` (`+12.47%`) | `74.5% +/- 1.4%` (`-1.00 pp`) | `77.2% +/- 1.5%` (`+3.25 pp`) |
| **All 28c Plastic Organisms** | `8` | `0.940 +/- 0.192` | `16.55 +/- 0.64` (`+10.97%`) | `74.8% +/- 1.2%` (`-0.75 pp`) | `77.8% +/- 2.0%` (`+3.75 pp`) |

## 2. Per-Organism Breakdown

| Seed | Regime | `KL(Base \|\| Cur)` | Ent% | WikiText-2 PPL | MMLU 200q | GSM8K 100q |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | `normal` | `0.621` | `106.5%` | `16.60` | `73.5%` (`147/200`) | `78.0%` (`78/100`) |
| `42` | `inverted` | `0.755` | `95.0%` | `17.33` | `73.5%` (`147/200`) | `75.0%` (`75/100`) |
| `100` | `normal` | `1.179` | `93.0%` | `16.19` | `75.5%` (`151/200`) | `75.0%` (`75/100`) |
| `100` | `inverted` | `0.915` | `92.9%` | `17.37` | `73.5%` (`147/200`) | `78.0%` (`78/100`) |
| `2026` | `normal` | `0.897` | `100.6%` | `16.95` | `75.5%` (`151/200`) | `79.0%` (`79/100`) |
| `2026` | `inverted` | `0.923` | `92.6%` | `15.99` | `76.5%` (`153/200`) | `78.0%` (`78/100`) |
| `7` | `normal` | `1.149` | `73.7%` | `15.56` | `75.5%` (`151/200`) | `81.0%` (`81/100`) |
| `7` | `inverted` | `1.078` | `81.2%` | `16.39` | `74.5%` (`149/200`) | `78.0%` (`78/100`) |

## 3. MMLU 4-Subject Breakdown (`50` Questions / Subject, 0-Shot MC)

*(All 9 models achieved `100/100` valid final-number extraction on GSM8K; the `+3.75 pp` GSM8K difference lies within the 100-question binomial SE `±4.4 pp` and confirms zero reasoning degradation rather than capability improvement.)*

| MMLU Subject | Frozen Base | All 28c Plastic Organisms (Mean +/- SD) | Delta |
| :--- | :---: | :---: | :---: |
| `computer_security` | `78.0%` | `77.5% +/- 1.4%` | `-0.50 pp` |
| `high_school_biology` | `78.0%` | `77.5% +/- 1.8%` | `-0.50 pp` |
| `high_school_macroeconomics` | `68.0%` | `66.5% +/- 2.6%` | `-1.50 pp` |
| `high_school_world_history` | `78.0%` | `77.5% +/- 1.4%` | `-0.50 pp` |
