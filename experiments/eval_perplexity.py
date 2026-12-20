"""Phase 1.3: General Language Perplexity Retention Benchmark (Base vs Twin A vs Twin B).

Evaluates token-weighted Perplexity (PPL = exp(mean NLL)) on a diverse, out-of-domain
general-purpose corpus of English encyclopedic/scientific/technical passages (20 texts)
and Japanese expository/scientific passages (10 texts) completely unrelated to SurvivalEnv.

Proves that irreversible Slow-layer personality divergence preserves core linguistic
competence with minimal perplexity degradation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from core.plastic_layer import PlasticModelController, atomic_replace, load_base_model_and_tokenizer

ENGLISH_GENERAL_CORPUS: list[str] = [
    "Photosynthesis is the biological process by which green plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose molecules while releasing molecular oxygen into the atmosphere.",
    "In classical mechanics, the principle of conservation of angular momentum states that the total angular momentum of a closed physical system remains constant whenever no external torque acts upon it.",
    "The printing press with movable metal type introduced in fifteenth-century Europe dramatically reduced the cost of reproducing manuscripts and accelerated the spread of scientific and civic literacy.",
    "Relational database management systems organize structured records into tables linked by primary and foreign keys, enabling transactional integrity through atomicity, consistency, isolation, and durability.",
    "Plate tectonics explains how Earth's rigid outer lithosphere is divided into large slabs that drift slowly over the ductile asthenosphere, driving earthquakes, volcanism, and mountain formation.",
    "In probability theory, the central limit theorem establishes that the normalized sum of independent, identically distributed random variables with finite variance converges in distribution to a normal curve.",
    "Public-key cryptography relies on mathematically asymmetric trapdoor functions so that anyone can encrypt a message with a recipient's public key while only the holder of the matching private key can decrypt it.",
    "Coral reefs occupy less than one percent of the ocean floor yet support roughly a quarter of all known marine species, making ocean warming and acidification critical ecological concerns.",
    "During the Industrial Revolution, steam power and mechanized textile production shifted manufacturing from small rural workshops to centralized urban factories connected by canals and railways.",
    "A compiler translates high-level source code into executable machine instructions through distinct stages including lexical analysis, parsing, semantic checking, intermediate optimization, and code generation.",
    "Human circadian rhythms are regulated by the suprachiasmatic nucleus of the hypothalamus, which synchronizes hormonal secretion, body temperature, and sleep cycles with ambient daylight cues.",
    "In economics, comparative advantage demonstrates that two regions can mutually benefit from trade even when one produces every good more efficiently, provided their relative opportunity costs differ.",
    "Superconductors exhibit zero electrical resistance and expel internal magnetic fields below a material-specific critical temperature, enabling high-field magnets for medical imaging and particle physics.",
    "Clean municipal water distribution relies on coagulation, sedimentation, sand filtration, and controlled disinfection to eliminate waterborne pathogens before water reaches household taps.",
    "The Fourier transform decomposes a time-domain signal into its constituent sinusoidal frequencies, serving as a foundational tool in audio engineering, spectroscopy, and medical tomography.",
    "Arch bridges transfer vertical loads along a curved compression rib into heavy abutments at either end, allowing stone and concrete spans to remain structurally sound for centuries.",
    "Messenger RNA carries genetic instructions transcribed from nuclear DNA to cytoplasmic ribosomes, where transfer RNA molecules assemble amino acids in sequence to fold functional proteins.",
    "In operating systems, virtual memory maps private process address spaces onto physical RAM frames through hardware page tables, isolating user programs and enabling demand paging.",
    "Atmospheric greenhouse gases such as carbon dioxide and methane absorb outgoing infrared radiation emitted by Earth's surface and re-radiate energy downward, moderating planetary temperatures.",
    "Well-designed controlled experiments isolate causal effects by randomly assigning subjects to treatment and control arms, minimizing confounding variables and observer bias during analysis.",
]

JAPANESE_GENERAL_CORPUS: list[str] = [
    "光合成は、植物や藻類が太陽の光エネルギーを利用して二酸化炭素と水から有機物を合成し、酸素を放出する基本的な生化学反応である。",
    "統計学における中心極限定理は、有限の分散を持つ独立同分布の確率変数の和が、標本数の増加に伴い正規分布へ近づくことを示している。",
    "公開鍵暗号方式では暗号化と復号に異なる鍵を用いるため、事前に安全な経路で秘密鍵を共有できないネットワーク環境でも安全な通信を実現できる。",
    "地震波には伝播速度の速い縦波のP波と、大きな揺れをもたらす横波のS波が存在し、両者の到達時間差から震源までの距離を推定できる。",
    "オペレーティングシステムの仮想記憶機構は、各プロセスに独立した論理アドレス空間を提供することでメモリ保護と効率的な資源利用を両立させている。",
    "近代の活版印刷技術の普及は書籍の複製コストを大幅に低下させ、科学知識や法制度の標準化と市民社会における識字率向上を促した。",
    "生態系においてサンゴ礁は海洋面積のわずかな割合しか占めないにもかかわらず、多様な海洋生物に生息場所と産卵環境を提供する重要な基盤となっている。",
    "経済学の比較優位の原則によれば、ある国がすべての財で絶対優位を持っていても、相対的な機会費用の低い分野に特化して貿易することで双方の利益が増大する。",
    "超伝導現象は特定の物質を臨界温度以下まで冷却した際に電気抵抗が完全にゼロとなり、内部から磁束が排除される量子力学的現象である。",
    "再現性の高い実証研究を行うには、乱数シードの固定、対照群の設定、および事前に定めた評価指標に基づく統計検定の透明な報告が不可欠である。",
]


def load_wikitext2_test_passages(
    max_passages: int = 200,
    min_chars: int = 80,
    cache_path: str | None = None,
) -> list[str]:
    """Load the first `max_passages` non-header passages from WikiText-2-raw-v1 test split.

    Uses the public Hugging Face Datasets Server JSON endpoint (zero extra pip deps) and
    caches passages locally under `runs/` keyed by `min_chars` for deterministic offline re-evaluation.
    """
    cpath = Path(cache_path) if cache_path is not None else Path(f"runs/wikitext2_test_passages_mc{int(min_chars)}.json")
    candidate_caches = [cpath]
    if cache_path is None:
        legacy_path = Path("runs/wikitext2_test_passages.json")
        if legacy_path != cpath:
            candidate_caches.append(legacy_path)
    for cand in candidate_caches:
        if cand.is_file():
            try:
                cached = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue
            if isinstance(cached, list):
                filtered = [
                    str(x).strip()
                    for x in cached
                    if len(str(x).strip()) >= int(min_chars) and not str(x).strip().startswith("=")
                ]
                if len(filtered) >= max_passages:
                    return filtered[:max_passages]

    passages: list[str] = []
    offset = 0
    page_size = 100
    while len(passages) < max_passages and offset < 4000:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1&split=test"
            f"&offset={offset}&length={page_size}"
        )
        with urllib.request.urlopen(url, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for r in rows:
            txt = str(r.get("row", {}).get("text", "")).strip()
            if len(txt) >= min_chars and not txt.startswith("="):
                passages.append(txt)
                if len(passages) >= max_passages:
                    break
        offset += page_size

    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cpath.with_name(f".{cpath.name}.{os.getpid()}.tmp")
    tmp_cache.write_text(json.dumps(passages, indent=2, ensure_ascii=False), encoding="utf-8")
    atomic_replace(tmp_cache, cpath)
    return passages[:max_passages]


@torch.inference_mode()
def evaluate_corpus_ppl(
    controller: PlasticModelController,
    tokenizer: Any,
    texts: list[str],
    mode: str,
    batch_size: int = 8,
    max_seq_tokens: int = 384,
) -> dict[str, float]:
    """Evaluate exact token-weighted Perplexity using length-sorted mini-batches."""
    model = controller.model
    device = next(model.parameters()).device
    model.eval()
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = int(pad_id)

    raw_encoded = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    truncated_passages = sum(1 for seq in raw_encoded if len(seq) > max_seq_tokens)
    encoded = [seq[:max_seq_tokens] for seq in raw_encoded]
    encoded = [seq for seq in encoded if len(seq) >= 2]
    encoded.sort(key=len)

    total_nll = 0.0
    total_tokens = 0
    bsz = max(1, int(batch_size))

    with controller.forward_mode(mode):  # type: ignore[arg-type]
        for start in range(0, len(encoded), bsz):
            chunk = encoded[start : start + bsz]
            max_len = max(len(seq) for seq in chunk)
            input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
            for row, seq in enumerate(chunk):
                n = len(seq)
                input_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
                attention_mask[row, :n] = 1

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            shift_labels = input_ids[:, 1:].masked_fill(attention_mask[:, 1:] == 0, -100)
            for row in range(len(chunk)):
                row_lbl = shift_labels[row]
                row_mask = row_lbl.ne(-100)
                n_pred = int(row_mask.sum().item())
                if n_pred > 0:
                    row_logits = logits[row, :-1, :][row_mask].float()
                    row_targets = row_lbl[row_mask]
                    row_nll = F.cross_entropy(row_logits, row_targets, reduction="sum")
                    total_nll += float(row_nll.item())
                    total_tokens += n_pred
                    del row_logits
            del logits, input_ids, attention_mask

    mean_nll = total_nll / max(1, total_tokens)
    return {
        "mean_nll": round(mean_nll, 4),
        "perplexity": round(math.exp(min(20.0, mean_nll)), 4),
        "tokens": int(total_tokens),
        "passages": len(texts),
        "max_seq_tokens": int(max_seq_tokens),
        "truncated_passages": int(truncated_passages),
    }


def run_perplexity_eval(
    twin_a_weights: str = "runs/twin_divergence/twin_A/plastic_weights.pt",
    twin_b_weights: str = "runs/twin_divergence/twin_B/plastic_weights.pt",
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    wikitext2_passages: int = 200,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
) -> dict[str, Any]:
    for label, wpath in (("Twin A", twin_a_weights), ("Twin B", twin_b_weights)):
        if not Path(wpath).is_file():
            raise FileNotFoundError(
                f"{label} plastic weights not found at '{wpath}'. "
                "Run `python -m experiments.twin_divergence` first to generate twin checkpoints "
                "(or pass --twin-a / --twin-b explicitly)."
            )
    t0 = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    wt2_texts: list[str] = []
    if wikitext2_passages > 0:
        wt2_texts = load_wikitext2_test_passages(max_passages=wikitext2_passages)

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=False,
        device="cpu" if cpu else None,
    )
    controller = PlasticModelController(model)

    def _eval_all(mode: str) -> dict[str, Any]:
        en = evaluate_corpus_ppl(controller, tokenizer, ENGLISH_GENERAL_CORPUS, mode=mode)
        ja = evaluate_corpus_ppl(controller, tokenizer, JAPANESE_GENERAL_CORPUS, mode=mode)
        comb_nll = (en["mean_nll"] * en["tokens"] + ja["mean_nll"] * ja["tokens"]) / max(
            1, en["tokens"] + ja["tokens"]
        )
        out = {
            "english": en,
            "japanese": ja,
            "combined": {
                "mean_nll": round(comb_nll, 4),
                "perplexity": round(math.exp(min(20.0, comb_nll)), 4),
                "tokens": en["tokens"] + ja["tokens"],
                "passages": en["passages"] + ja["passages"],
            },
        }
        if wt2_texts:
            out["wikitext2_test"] = evaluate_corpus_ppl(
                controller, tokenizer, wt2_texts, mode=mode, batch_size=2
            )
        return out

    base_res = _eval_all("base")

    controller.load_plastic_state(twin_a_weights)
    twin_a_res = _eval_all("slow_only")

    controller.load_plastic_state(twin_b_weights)
    twin_b_res = _eval_all("slow_only")

    def _rel_delta(cur: float, ref: float) -> float:
        return round(((cur - ref) / max(1e-9, ref)) * 100.0, 2)

    deltas = {
        "twin_A_vs_base_pct": {
            "english": _rel_delta(twin_a_res["english"]["perplexity"], base_res["english"]["perplexity"]),
            "japanese": _rel_delta(twin_a_res["japanese"]["perplexity"], base_res["japanese"]["perplexity"]),
            "combined": _rel_delta(twin_a_res["combined"]["perplexity"], base_res["combined"]["perplexity"]),
        },
        "twin_B_vs_base_pct": {
            "english": _rel_delta(twin_b_res["english"]["perplexity"], base_res["english"]["perplexity"]),
            "japanese": _rel_delta(twin_b_res["japanese"]["perplexity"], base_res["japanese"]["perplexity"]),
            "combined": _rel_delta(twin_b_res["combined"]["perplexity"], base_res["combined"]["perplexity"]),
        },
    }
    if wt2_texts:
        deltas["twin_A_vs_base_pct"]["wikitext2_test"] = _rel_delta(
            twin_a_res["wikitext2_test"]["perplexity"], base_res["wikitext2_test"]["perplexity"]
        )
        deltas["twin_B_vs_base_pct"]["wikitext2_test"] = _rel_delta(
            twin_b_res["wikitext2_test"]["perplexity"], base_res["wikitext2_test"]["perplexity"]
        )

    report = {
        "experiment": "perplexity_eval",
        "runtime": runtime_info,
        "weights_evaluated": {
            "twin_A": twin_a_weights,
            "twin_B": twin_b_weights,
        },
        "wikitext2_protocol": (
            {
                "dataset": "Salesforce/wikitext",
                "config": "wikitext-2-raw-v1",
                "split": "test",
                "max_passages": int(wikitext2_passages),
                "min_chars": 80,
                "exclude_header_prefix": "=",
                "max_seq_tokens": 384,
            }
            if wt2_texts
            else None
        ),
        "results": {
            "base": base_res,
            "twin_A": twin_a_res,
            "twin_B": twin_b_res,
        },
        "relative_ppl_delta_pct": deltas,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    json_file = out_path / "perplexity_eval.json"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file = out_path / "perplexity_eval.md"
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved perplexity evaluation: {json_file} & {md_file}")
    print("Combined PPL:", {k: v["combined"]["perplexity"] for k, v in report["results"].items()})
    print("Relative Delta (%):", deltas)
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    r = report["results"]
    d = report["relative_ppl_delta_pct"]
    has_wt2 = "wikitext2_test" in r["base"]
    lines = [
        "# NeuroPlastic-Core — General Language Perplexity Retention",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Micro-Probe Corpus**: 20 general English passages ({r['base']['english']['tokens']} tokens) + 10 general Japanese passages ({r['base']['japanese']['tokens']} tokens), zero overlap with `SurvivalEnv`.",
    ]
    if has_wt2:
        wt = r["base"]["wikitext2_test"]
        trunc_info = (
            f", max {wt.get('max_seq_tokens', 384)} tokens/passage, {wt.get('truncated_passages', 0)} truncated"
            if "max_seq_tokens" in wt
            else ""
        )
        lines.append(
            f"- **Standard Public Dataset**: `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split, "
            f"first {wt['passages']} non-header passages >= 80 chars, {wt['tokens']} tokens{trunc_info})."
        )
    lines.extend([""])
    if has_wt2:
        lines.extend(
            [
                "| Organism | WikiText-2 Test PPL | Delta vs Base | English PPL (20) | Japanese PPL (10) | Micro Combined PPL | Delta vs Base |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| Frozen Base | `{r['base']['wikitext2_test']['perplexity']:.2f}` | `0.00%` | `{r['base']['english']['perplexity']:.2f}` | `{r['base']['japanese']['perplexity']:.2f}` | `{r['base']['combined']['perplexity']:.2f}` | `0.00%` |",
                f"| Twin A (Env A: Sanctuary) | `{r['twin_A']['wikitext2_test']['perplexity']:.2f}` | `{d['twin_A_vs_base_pct']['wikitext2_test']:+.2f}%` | `{r['twin_A']['english']['perplexity']:.2f}` | `{r['twin_A']['japanese']['perplexity']:.2f}` | `{r['twin_A']['combined']['perplexity']:.2f}` | `{d['twin_A_vs_base_pct']['combined']:+.2f}%` |",
                f"| Twin B (Env B: Frontier) | `{r['twin_B']['wikitext2_test']['perplexity']:.2f}` | `{d['twin_B_vs_base_pct']['wikitext2_test']:+.2f}%` | `{r['twin_B']['english']['perplexity']:.2f}` | `{r['twin_B']['japanese']['perplexity']:.2f}` | `{r['twin_B']['combined']['perplexity']:.2f}` | `{d['twin_B_vs_base_pct']['combined']:+.2f}%` |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "| Organism | English PPL | Delta vs Base | Japanese PPL | Delta vs Base | Combined PPL | Delta vs Base |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| Frozen Base | `{r['base']['english']['perplexity']:.2f}` | `0.00%` | `{r['base']['japanese']['perplexity']:.2f}` | `0.00%` | `{r['base']['combined']['perplexity']:.2f}` | `0.00%` |",
                f"| Twin A (Env A: Sanctuary) | `{r['twin_A']['english']['perplexity']:.2f}` | `{d['twin_A_vs_base_pct']['english']:+.2f}%` | `{r['twin_A']['japanese']['perplexity']:.2f}` | `{d['twin_A_vs_base_pct']['japanese']:+.2f}%` | `{r['twin_A']['combined']['perplexity']:.2f}` | `{d['twin_A_vs_base_pct']['combined']:+.2f}%` |",
                f"| Twin B (Env B: Frontier) | `{r['twin_B']['english']['perplexity']:.2f}` | `{d['twin_B_vs_base_pct']['english']:+.2f}%` | `{r['twin_B']['japanese']['perplexity']:.2f}` | `{d['twin_B_vs_base_pct']['japanese']:+.2f}%` | `{r['twin_B']['combined']['perplexity']:.2f}` | `{d['twin_B_vs_base_pct']['combined']:+.2f}%` |",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate general language perplexity retention.")
    parser.add_argument("--twin-a", type=str, default="runs/twin_divergence/twin_A/plastic_weights.pt")
    parser.add_argument("--twin-b", type=str, default="runs/twin_divergence/twin_B/plastic_weights.pt")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--wikitext2-passages", type=int, default=200)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    run_perplexity_eval(
        twin_a_weights=args.twin_a,
        twin_b_weights=args.twin_b,
        model_name=args.model_name,
        wikitext2_passages=args.wikitext2_passages,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
