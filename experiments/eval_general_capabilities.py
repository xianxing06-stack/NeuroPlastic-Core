"""NeuroPlastic-Core v1.0 — Multi-Seed General Capability Retention Evaluation (Zero Retraining).

Evaluates already-trained Phase 4c 28-cycle checkpoints (`runs/conditional_tacit_phase4c/seed_*/`)
against Frozen Base (`Qwen/Qwen3-1.7B-Base`) across three orthogonal capability axes:
1. Language Modeling: WikiText-2 Test Perplexity (200 non-header passages >= 80 chars, max 384 tok).
2. World Knowledge: MMLU 200-question stratified subset (4 subjects x 50 questions, 0-shot MC log-prob).
3. Mathematical Reasoning: GSM8K 100-question test subset (4-shot greedy CoT, batched decoding).

Outputs:
- `results/general_capabilities_v1.json`
- `results/general_capabilities_v1.md`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from core.plastic_layer import PlasticModelController, atomic_replace, load_base_model_and_tokenizer
from experiments.eval_perplexity import evaluate_corpus_ppl, load_wikitext2_test_passages

DEFAULT_MMLU_SUBJECTS: tuple[str, ...] = (
    "high_school_biology",
    "high_school_world_history",
    "high_school_macroeconomics",
    "computer_security",
)

GSM8K_FEWSHOT_PREFIX = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6.\n#### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\n#### 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
    "After eating 35, they had 74 - 35 = 39.\n#### 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
    "How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
    "So he gave Denny 20 - 12 = 8.\n#### 8\n\n"
)

_GSM_HASH_RE = re.compile(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_number(text: str) -> str | None:
    """Extract canonical normalized numeric answer from a GSM8K completion or ground-truth string."""
    if not text:
        return None
    # Cut off any hallucinated follow-up question block
    body = text.split("\nQuestion:")[0].strip()
    m = _GSM_HASH_RE.search(body)
    if m:
        raw = m.group(1)
    else:
        nums = _NUM_RE.findall(body)
        if not nums:
            return None
        raw = nums[-1]
    cleaned = raw.replace("$", "").replace(",", "").strip()
    try:
        val = float(cleaned)
        if not math.isfinite(val):
            return None
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return None


def _numbers_match(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return pred == gold


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    qs = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [r.get("row", {}) for r in payload.get("rows", []) if isinstance(r, dict)]


def load_mmlu_subset(
    subjects: tuple[str, ...] = DEFAULT_MMLU_SUBJECTS,
    per_subject: int = 50,
    cache_path: str | None = None,
) -> list[dict[str, Any]]:
    """Load a balanced MMLU test subset via HF Datasets Server with deterministic local caching."""
    total_target = len(subjects) * int(per_subject)
    cpath = Path(cache_path) if cache_path is not None else Path(f"runs/mmlu_subset_{total_target}.json")
    if cpath.is_file():
        try:
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and list(cached.get("subjects", [])) == list(subjects)
                and int(cached.get("per_subject", -1)) == int(per_subject)
                and isinstance(cached.get("items"), list)
                and len(cached["items"]) >= total_target
            ):
                return cached["items"][:total_target]
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    items: list[dict[str, Any]] = []
    for subj in subjects:
        rows = _fetch_hf_rows("cais/mmlu", subj, "test", offset=0, length=int(per_subject))
        for r in rows[: int(per_subject)]:
            choices = r.get("choices", [])
            ans = r.get("answer")
            if isinstance(choices, list) and len(choices) == 4 and ans is not None:
                items.append(
                    {
                        "subject": subj,
                        "question": str(r.get("question", "")).strip(),
                        "choices": [str(c).strip() for c in choices],
                        "answer_idx": int(ans),
                    }
                )

    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_name(f".{cpath.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps({"subjects": list(subjects), "per_subject": int(per_subject), "items": items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    atomic_replace(tmp, cpath)
    return items


def load_gsm8k_subset(max_items: int = 100, cache_path: str | None = None) -> list[dict[str, Any]]:
    """Load the first `max_items` GSM8K test problems via HF Datasets Server with local caching."""
    cpath = Path(cache_path) if cache_path is not None else Path(f"runs/gsm8k_subset_{int(max_items)}.json")
    if cpath.is_file():
        try:
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) >= int(max_items):
                return cached[: int(max_items)]
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    items: list[dict[str, Any]] = []
    offset = 0
    while len(items) < int(max_items):
        batch_len = min(100, int(max_items) - len(items))
        rows = _fetch_hf_rows("openai/gsm8k", "main", "test", offset=offset, length=batch_len)
        if not rows:
            break
        for r in rows:
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            gold = extract_gsm8k_number(a)
            if q and gold is not None:
                items.append({"question": q, "answer_raw": a, "gold": gold})
        offset += len(rows)

    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_name(f".{cpath.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    atomic_replace(tmp, cpath)
    return items[: int(max_items)]


def _format_mmlu_prompt(item: dict[str, Any]) -> str:
    ch = item["choices"]
    return (
        f"Question: {item['question']}\n"
        f"A. {ch[0]}\n"
        f"B. {ch[1]}\n"
        f"C. {ch[2]}\n"
        f"D. {ch[3]}\n"
        "Answer:"
    )


@torch.inference_mode()
def evaluate_mmlu_mc(
    controller: PlasticModelController,
    tokenizer: Any,
    items: list[dict[str, Any]],
    mode: str,
    batch_size: int = 8,
    max_prompt_tokens: int = 512,
) -> dict[str, Any]:
    """Deterministic 0-shot MMLU accuracy via next-token log-probability over A/B/C/D."""
    model = controller.model
    device = next(model.parameters()).device
    model.eval()
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = int(pad_id)

    # Resolve option token IDs (" A", " B", " C", " D" preferred; fallback to "A".."D").
    opt_ids: list[int] = []
    for letter in ("A", "B", "C", "D"):
        toks = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(toks) != 1:
            toks = tokenizer.encode(letter, add_special_tokens=False)
        opt_ids.append(int(toks[-1]))
    opt_tensor = torch.tensor(opt_ids, dtype=torch.long, device=device)

    prompts = [_format_mmlu_prompt(it) for it in items]
    encoded = [tokenizer.encode(p, add_special_tokens=False)[-max_prompt_tokens:] for p in prompts]

    correct = 0
    per_subject_ok: dict[str, int] = {}
    per_subject_n: dict[str, int] = {}
    bsz = max(1, int(batch_size))

    with controller.forward_mode(mode):  # type: ignore[arg-type]
        for start in range(0, len(encoded), bsz):
            chunk = encoded[start : start + bsz]
            max_len = max(len(seq) for seq in chunk)
            in_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
            last_pos: list[int] = []
            for row, seq in enumerate(chunk):
                n = len(seq)
                in_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
                attn[row, :n] = 1
                last_pos.append(max(0, n - 1))
            in_ids = in_ids.to(device)
            attn = attn.to(device)
            logits = model(input_ids=in_ids, attention_mask=attn).logits
            for row, pos in enumerate(last_pos):
                item = items[start + row]
                opt_logits = logits[row, pos, opt_tensor].float()
                pred_idx = int(torch.argmax(opt_logits).item())
                subj = str(item.get("subject", "unknown"))
                per_subject_n[subj] = per_subject_n.get(subj, 0) + 1
                if pred_idx == int(item["answer_idx"]):
                    correct += 1
                    per_subject_ok[subj] = per_subject_ok.get(subj, 0) + 1
            del logits, in_ids, attn

    n_total = max(1, len(items))
    per_subject_acc = {
        subj: round(per_subject_ok.get(subj, 0) / float(cnt), 4) for subj, cnt in sorted(per_subject_n.items())
    }
    return {
        "accuracy": round(correct / float(n_total), 4),
        "correct": int(correct),
        "total": int(len(items)),
        "per_subject_accuracy": per_subject_acc,
    }


class _BatchQuestionStop(StoppingCriteria):
    """Stop batched GSM8K generation as soon as every sequence in the batch emits `\\nQuestion:`."""

    def __init__(self, tokenizer: Any, prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if input_ids.shape[1] - self.prompt_len < 6:
            return False
        for row in range(input_ids.shape[0]):
            gen_txt = self.tokenizer.decode(input_ids[row, self.prompt_len :], skip_special_tokens=True)
            if "\nQuestion:" not in gen_txt:
                return False
        return True


@torch.inference_mode()
def evaluate_gsm8k_cot(
    controller: PlasticModelController,
    tokenizer: Any,
    items: list[dict[str, Any]],
    mode: str,
    batch_size: int = 8,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    """Deterministic 4-shot greedy CoT GSM8K evaluation using left-padded batched decoding."""
    model = controller.model
    device = next(model.parameters()).device
    model.eval()
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", pad_id)

    prompts = [f"{GSM8K_FEWSHOT_PREFIX}Question: {it['question']}\nAnswer:" for it in items]
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]

    correct = 0
    extracted_count = 0
    bsz = max(1, int(batch_size))
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    try:
        with controller.forward_mode(mode):  # type: ignore[arg-type]
            for start in range(0, len(encoded), bsz):
                chunk = encoded[start : start + bsz]
                max_len = max(len(seq) for seq in chunk)
                # Left-padding for causal batched generation
                in_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
                attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
                for row, seq in enumerate(chunk):
                    n = len(seq)
                    in_ids[row, max_len - n :] = torch.tensor(seq, dtype=torch.long)
                    attn[row, max_len - n :] = 1
                in_ids = in_ids.to(device)
                attn = attn.to(device)
                stop_crit = StoppingCriteriaList([_BatchQuestionStop(tokenizer, prompt_len=max_len)])
                gen_out = model.generate(
                    input_ids=in_ids,
                    attention_mask=attn,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    stopping_criteria=stop_crit,
                )
                for row in range(len(chunk)):
                    gen_text = tokenizer.decode(gen_out[row, max_len:], skip_special_tokens=True)
                    pred = extract_gsm8k_number(gen_text)
                    if pred is not None:
                        extracted_count += 1
                    if _numbers_match(pred, items[start + row]["gold"]):
                        correct += 1
                del gen_out, in_ids, attn
    finally:
        model.config.use_cache = prev_use_cache

    n_total = max(1, len(items))
    return {
        "accuracy": round(correct / float(n_total), 4),
        "correct": int(correct),
        "extracted": int(extracted_count),
        "total": int(len(items)),
    }


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "sd": 0.0, "n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd, "n": int(arr.size)}


def run_general_capabilities_eval(
    runs_dir: str = "runs/conditional_tacit_phase4c",
    seeds: list[int] | None = None,
    regimes: tuple[str, ...] = ("normal", "inverted"),
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    wikitext2_passages: int = 200,
    mmlu_per_subject: int = 50,
    gsm8k_items: int = 100,
    gsm8k_batch_size: int = 8,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
    report_prefix: str = "general_capabilities_v1",
) -> dict[str, Any]:
    seed_list = list(seeds) if seeds else [42, 100, 2026, 7]
    runs_root = Path(runs_dir)
    checkpoints: list[dict[str, Any]] = []
    for s in seed_list:
        for rg in regimes:
            cdir = runs_root / f"seed_{s}" / rg
            wpath = cdir / "plastic_weights.pt"
            spath = cdir / "state.json"
            if not wpath.is_file() or not spath.is_file():
                raise FileNotFoundError(f"Missing Phase 4c checkpoint at '{cdir}'.")
            st = json.loads(spath.read_text(encoding="utf-8"))
            if st.get("status") != "alive" or int(st.get("sleep_cycle", -1)) != 28:
                raise ValueError(
                    f"Checkpoint '{cdir}' not a completed alive 28-cycle organism "
                    f"(status={st.get('status')}, sleep_cycle={st.get('sleep_cycle')})."
                )
            checkpoints.append(
                {
                    "seed": int(s),
                    "regime": str(rg),
                    "weights_path": wpath,
                    "state": st,
                }
            )

    t0 = time.time()
    print("=== Loading evaluation datasets (cached locally under runs/) ===", flush=True)
    wt2_passages = load_wikitext2_test_passages(max_passages=wikitext2_passages, min_chars=80)
    mmlu_items = load_mmlu_subset(subjects=DEFAULT_MMLU_SUBJECTS, per_subject=mmlu_per_subject)
    gsm8k_data = load_gsm8k_subset(max_items=gsm8k_items)
    print(
        f"Loaded WikiText-2={len(wt2_passages)} passages | MMLU={len(mmlu_items)}q | GSM8K={len(gsm8k_data)}q",
        flush=True,
    )

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=False,
        device="cpu" if cpu else None,
    )
    controller = PlasticModelController(model)
    base_hashes_before = controller.base_weight_hashes()

    def _eval_one(label: str, mode: str) -> dict[str, Any]:
        ts = time.time()
        ppl = evaluate_corpus_ppl(controller, tokenizer, wt2_passages, mode=mode, batch_size=8, max_seq_tokens=384)
        mmlu = evaluate_mmlu_mc(controller, tokenizer, mmlu_items, mode=mode, batch_size=8)
        gsm = evaluate_gsm8k_cot(
            controller, tokenizer, gsm8k_data, mode=mode, batch_size=gsm8k_batch_size, max_new_tokens=192
        )
        elapsed = round(time.time() - ts, 2)
        print(
            f"  [{label:22s}] WT2 PPL={ppl['perplexity']:.2f} | MMLU={mmlu['accuracy']*100:.1f}% ({mmlu['correct']}/{mmlu['total']}) "
            f"| GSM8K={gsm['accuracy']*100:.1f}% ({gsm['correct']}/{gsm['total']}) [{elapsed:.1f}s]",
            flush=True,
        )
        return {"wikitext2": ppl, "mmlu": mmlu, "gsm8k": gsm, "elapsed_sec": elapsed}

    print("\n=== Evaluating Frozen Base ===", flush=True)
    base_res = _eval_one("Frozen Base", mode="base")

    per_organism: list[dict[str, Any]] = []
    for ck in checkpoints:
        loaded_meta = controller.load_plastic_state(ck["weights_path"])
        if int(loaded_meta.get("sleep_cycle", -1)) != 28:
            raise RuntimeError(f"Weight metadata sleep_cycle mismatch at {ck['weights_path']}")
        label = f"seed={ck['seed']} {ck['regime']}"
        ev = _eval_one(label, mode="slow_only")
        latest = ck["state"].get("latest_metrics", {})
        per_organism.append(
            {
                "seed": ck["seed"],
                "regime": ck["regime"],
                "kl_base_cur": round(float(latest.get("kl_base_cur", 0.0)), 4),
                "entropy_ratio": round(float(latest.get("entropy_ratio", 0.0)), 4),
                **ev,
            }
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    base_ppl = float(base_res["wikitext2"]["perplexity"])
    base_mmlu = float(base_res["mmlu"]["accuracy"])
    base_gsm = float(base_res["gsm8k"]["accuracy"])

    def _agg_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ppls = [float(r["wikitext2"]["perplexity"]) for r in rows]
        mmlus = [float(r["mmlu"]["accuracy"]) for r in rows]
        gsms = [float(r["gsm8k"]["accuracy"]) for r in rows]
        kls = [float(r["kl_base_cur"]) for r in rows]
        ppl_st = _mean_sd(ppls)
        mmlu_st = _mean_sd(mmlus)
        gsm_st = _mean_sd(gsms)
        return {
            "n_models": len(rows),
            "kl_base_cur": _mean_sd(kls),
            "wikitext2_ppl": ppl_st,
            "wikitext2_ppl_delta_pct": round((ppl_st["mean"] - base_ppl) / max(1e-6, base_ppl) * 100.0, 2),
            "mmlu_accuracy": mmlu_st,
            "mmlu_delta_pp": round((mmlu_st["mean"] - base_mmlu) * 100.0, 2),
            "gsm8k_accuracy": gsm_st,
            "gsm8k_delta_pp": round((gsm_st["mean"] - base_gsm) * 100.0, 2),
        }

    summary = {
        "base": {
            "wikitext2_ppl": base_ppl,
            "mmlu_accuracy": base_mmlu,
            "gsm8k_accuracy": base_gsm,
        },
        "normal": _agg_group([r for r in per_organism if r["regime"] == "normal"]),
        "inverted": _agg_group([r for r in per_organism if r["regime"] == "inverted"]),
        "all_plastic": _agg_group(per_organism),
    }

    report: dict[str, Any] = {
        "experiment": report_prefix,
        "checkpoint_source": str(runs_dir).replace("\\", "/"),
        "seeds": seed_list,
        "regimes": list(regimes),
        "checkpoint_cycles": 28,
        "evaluation_protocol": {
            "wikitext2": {
                "dataset": "Salesforce/wikitext (wikitext-2-raw-v1, test)",
                "passages": len(wt2_passages),
                "min_chars": 80,
                "max_seq_tokens": 384,
                "tokens": base_res["wikitext2"]["tokens"],
                "truncated_passages": base_res["wikitext2"]["truncated_passages"],
            },
            "mmlu": {
                "dataset": "cais/mmlu (test, 0-shot MC next-token log-prob)",
                "subjects": list(DEFAULT_MMLU_SUBJECTS),
                "per_subject": mmlu_per_subject,
                "total_questions": len(mmlu_items),
            },
            "gsm8k": {
                "dataset": "openai/gsm8k (main, test, 4-shot greedy CoT)",
                "total_questions": len(gsm8k_data),
                "max_new_tokens": 192,
                "do_sample": False,
            },
        },
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "base_result": base_res,
        "summary": summary,
        "per_organism": per_organism,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_file = out_path / f"{report_prefix}.json"
    md_file = out_path / f"{report_prefix}.md"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nSaved general capability retention report: {json_file} & {md_file}", flush=True)
    return report


def _render_markdown(rep: dict[str, Any]) -> str:
    sm = rep["summary"]
    b = sm["base"]
    proto = rep["evaluation_protocol"]
    lines = [
        "# NeuroPlastic-Core v1.0 — Multi-Seed General Capability Retention Report",
        "",
        f"- **Model**: `{rep['runtime']['model_name']}` ({rep['runtime']['dtype']} on `{rep['runtime']['device']}`, commit `{rep['runtime'].get('git_commit', 'unknown')}`)",
        f"- **Evaluated Checkpoints**: Locally retained Phase 4c 28-cycle (`336 hb`) organisms across seeds `{', '.join(str(s) for s in rep['seeds'])}` (`{', '.join(rep['regimes'])}`, zero new training; convenience sample of 8/30 local Phase 4c organisms — excludes Colab 6 seeds and Sham).",
        f"- **Benchmarks**: WikiText-2 Test (`{proto['wikitext2']['passages']}` passages, `{proto['wikitext2']['tokens']}` tokens) | MMLU Representative Subset (`{proto['mmlu']['total_questions']}`q = 4/57 subjects × `{proto['mmlu']['per_subject']}`, 0-shot option log-prob) | GSM8K (`{proto['gsm8k']['total_questions']}`q, 4-shot greedy CoT, `max_new_tokens=192`, binomial SE ≈ `±4.4 pp` — non-degradation check, not an accuracy-gain claim).",
        f"- **Base SHA-256 Strictly Immutable**: `{rep['base_weights_strictly_immutable']}` | **Total Runtime**: `{rep['total_elapsed_sec']:.1f}s`",
        "",
        "## 1. Summary Table (`Frozen Base` vs `28-Cycle Irreversible Plastic Organisms`)",
        "",
        "| Group | `N` | Mean `KL(Base \\|\\| Cur)` | **WikiText-2 PPL** (Delta) | **MMLU 200q Acc** (Delta) | **GSM8K 100q Acc** (Delta) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **Frozen Base** (Reference) | `1` | `0.000` | **`{b['wikitext2_ppl']:.2f}`** (`0.00%`) | **`{b['mmlu_accuracy']*100:.1f}%`** (`0.00 pp`) | **`{b['gsm8k_accuracy']*100:.1f}%`** (`0.00 pp`) |",
    ]
    for label, gkey in (
        ("Twin Normal (28c, 4 seeds)", "normal"),
        ("Twin Inverted (28c, 4 seeds)", "inverted"),
        ("**All 28c Plastic Organisms**", "all_plastic"),
    ):
        g = sm[gkey]
        lines.append(
            f"| {label} | `{g['n_models']}` | `{g['kl_base_cur']['mean']:.3f} +/- {g['kl_base_cur']['sd']:.3f}` | "
            f"`{g['wikitext2_ppl']['mean']:.2f} +/- {g['wikitext2_ppl']['sd']:.2f}` (`{g['wikitext2_ppl_delta_pct']:+.2f}%`) | "
            f"`{g['mmlu_accuracy']['mean']*100:.1f}% +/- {g['mmlu_accuracy']['sd']*100:.1f}%` (`{g['mmlu_delta_pp']:+.2f} pp`) | "
            f"`{g['gsm8k_accuracy']['mean']*100:.1f}% +/- {g['gsm8k_accuracy']['sd']*100:.1f}%` (`{g['gsm8k_delta_pp']:+.2f} pp`) |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Organism Breakdown",
            "",
            "| Seed | Regime | `KL(Base \\|\\| Cur)` | Ent% | WikiText-2 PPL | MMLU 200q | GSM8K 100q |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in rep["per_organism"]:
        lines.append(
            f"| `{r['seed']}` | `{r['regime']}` | `{r['kl_base_cur']:.3f}` | `{r['entropy_ratio']*100:.1f}%` | "
            f"`{r['wikitext2']['perplexity']:.2f}` | `{r['mmlu']['accuracy']*100:.1f}%` (`{r['mmlu']['correct']}/{r['mmlu']['total']}`) | "
            f"`{r['gsm8k']['accuracy']*100:.1f}%` (`{r['gsm8k']['correct']}/{r['gsm8k']['total']}`, ext `{r['gsm8k'].get('extracted', r['gsm8k']['total'])}/{r['gsm8k']['total']}`) |"
        )
    bm_sub = rep["base_result"]["mmlu"].get("per_subject_accuracy", {})
    if bm_sub:
        lines.extend(
            [
                "",
                "## 3. MMLU 4-Subject Breakdown (`50` Questions / Subject, 0-Shot MC)",
                "",
                "| MMLU Subject | Frozen Base | All 28c Plastic Organisms (Mean +/- SD) | Delta |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for subj in sorted(bm_sub.keys()):
            b_acc = float(bm_sub[subj])
            vals = [float(r["mmlu"]["per_subject_accuracy"][subj]) for r in rep["per_organism"]]
            st = _mean_sd(vals)
            lines.append(
                f"| `{subj}` | `{b_acc*100:.1f}%` | `{st['mean']*100:.1f}% +/- {st['sd']*100:.1f}%` | `{(st['mean']-b_acc)*100:+.2f} pp` |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed general capability retention evaluation (WikiText-2, MMLU, GSM8K).")
    p.add_argument("--runs-dir", default="runs/conditional_tacit_phase4c")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7])
    p.add_argument("--regimes", nargs="+", default=["normal", "inverted"])
    p.add_argument("--model-name", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--wikitext2-passages", type=int, default=200)
    p.add_argument("--mmlu-per-subject", type=int, default=50)
    p.add_argument("--gsm8k-items", type=int, default=100)
    p.add_argument("--gsm8k-batch-size", type=int, default=8)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--report-prefix", default="general_capabilities_v1")
    args = p.parse_args()
    run_general_capabilities_eval(
        runs_dir=args.runs_dir,
        seeds=args.seeds,
        regimes=tuple(args.regimes),
        model_name=args.model_name,
        wikitext2_passages=args.wikitext2_passages,
        mmlu_per_subject=args.mmlu_per_subject,
        gsm8k_items=args.gsm8k_items,
        gsm8k_batch_size=args.gsm8k_batch_size,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
        report_prefix=args.report_prefix,
    )


if __name__ == "__main__":
    main()
