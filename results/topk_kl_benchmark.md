# NeuroPlastic-Core — Top-k + Tail KL Anchor Benchmark

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Replay Batch**: `24` items | **Top-k**: `k=128` + 1 tail bin (vs `V=151,936`)

| Mode | Cold Sleep (ms) | Warm Sleep (ms) | Cache (24 items) | Projected Cache (500 items) |
| :--- | :---: | :---: | :---: | :---: |
| Full-Vocab Exact KL (`k=0`) | `7141.4` | `6089.8` | `68.39 MB` | `1424.8 MB` |
| **Top-128 + Tail KL** | **`6628.7`** (`1.08x`) | **`6038.2`** (`1.01x`) | **`0.1729 MB`** (`396x` smaller) | **`3.60 MB`** |

- **Numerical Fidelity**: Exact mean KL `0.00649` vs Top-128 mean KL `0.00462` | Capture Ratio **`71.31%`** | MAE `0.001861` | Pearson **`r = 0.978411`**
