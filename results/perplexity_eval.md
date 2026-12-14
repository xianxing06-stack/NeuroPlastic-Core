# NeuroPlastic-Core — General Language Perplexity Retention

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Corpus**: 20 general English passages (627 tokens) + 10 general Japanese passages (469 tokens), zero overlap with `SurvivalEnv`.

| Organism | English PPL | Delta vs Base | Japanese PPL | Delta vs Base | Combined PPL | Delta vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base | `9.98` | `0.00%` | `8.83` | `0.00%` | `9.47` | `0.00%` |
| Twin A (Env A: Sanctuary) | `10.02` | `+0.45%` | `8.83` | `+0.03%` | `9.50` | `+0.27%` |
| Twin B (Env B: Frontier) | `10.06` | `+0.82%` | `8.88` | `+0.57%` | `9.54` | `+0.71%` |
