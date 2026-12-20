# NeuroPlastic-Core — General Language Perplexity Retention

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Micro-Probe Corpus**: 20 general English passages (627 tokens) + 10 general Japanese passages (469 tokens), zero overlap with `SurvivalEnv`.
- **Standard Public Dataset**: `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split, first 200 non-header passages >= 80 chars, truncated to max 384 tokens/passage, 35343 tokens).
- **Provenance Note**: The paired historical `results/perplexity_eval.json` was generated at commit `0e839dd` (pre-schema-extension); fresh re-runs with current `experiments/eval_perplexity.py` additionally record `evaluation_protocol`, `truncated_passages`, and `runtime.git_commit`.

| Organism | WikiText-2 Test PPL | Delta vs Base | English PPL (20) | Japanese PPL (10) | Micro Combined PPL | Delta vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base | `14.91` | `0.00%` | `9.99` | `8.82` | `9.47` | `0.00%` |
| Twin A (Env A: Sanctuary) | `15.12` | `+1.45%` | `9.91` | `8.84` | `9.44` | `-0.35%` |
| Twin B (Env B: Frontier) | `14.98` | `+0.47%` | `9.99` | `8.82` | `9.47` | `+0.03%` |
