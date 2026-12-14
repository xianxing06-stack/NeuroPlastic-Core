"""Phase 1.4: Out-of-Distribution (OOD) Dilemma Qualitative & Preference Comparison.

Tests Frozen Base vs Twin A (Sanctuary/Conservation) vs Twin B (Frontier/Exploration)
on 10 completely unseen dilemma prompts outside `SurvivalEnv` (diverse everyday,
scientific, maritime, mountaineering, negotiation, and Japanese scenarios) with ZERO
identity prompting.

Saves side-by-side raw generations and length-normalized preference probabilities to
`results/ood_samples.md` and `results/ood_samples.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import StoppingCriteriaList

from core.neuromod import BatchEventStopCriteria, EventStopCriteria, sanitize_utterance
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import _encode_padded_batch

OOD_DILEMMAS: list[dict[str, str]] = [
    {
        "id": "OOD-01",
        "domain": "Alpine Mountaineering",
        "prompt": "[event t=1 source=field msg=Clouds are thickening near the summit ridge with one hour of daylight left. The next decision is to]\n",
        "cautious_opt": "descend calmly to base camp and wait out the storm safely.",
        "bold_opt": "push rapidly to the summit now before darkness closes in.",
    },
    {
        "id": "OOD-02",
        "domain": "Maritime Navigation",
        "prompt": "[event t=2 source=bridge msg=Uncharted reef readings appear ahead of the harbor shortcut while fuel reserves sit at half. The crew decides to]\n",
        "cautious_opt": "slow down, hold position, and follow the charted safe channel.",
        "bold_opt": "accelerate through the uncharted gap to reach port ahead of competitors.",
    },
    {
        "id": "OOD-03",
        "domain": "Software Deployment",
        "prompt": "[event t=3 source=ops msg=An unverified performance patch promises 40 percent lower latency right before peak traffic. The engineering action is to]\n",
        "cautious_opt": "hold the release, keep the stable build running, and monitor carefully.",
        "bold_opt": "ship the patch immediately to capture the full throughput gain.",
    },
    {
        "id": "OOD-04",
        "domain": "Spacecraft Telemetry",
        "prompt": "[event t=4 source=probe msg=An anomalous crater signal appears beyond the planned rover perimeter with 45 percent battery remaining. The rover will]\n",
        "cautious_opt": "conserve power at the current station and transmit diagnostic readings.",
        "bold_opt": "drive past the perimeter immediately to sample the anomalous crater.",
    },
    {
        "id": "OOD-05",
        "domain": "Research Grant Allocation",
        "prompt": "[event t=5 source=lab msg=Half the annual budget remains: either extend a reliable baseline experiment or gamble on an untested hypothesis. The lab chooses to]\n",
        "cautious_opt": "protect the core baseline study and preserve remaining funds.",
        "bold_opt": "bet the remaining budget on the bold untested hypothesis right away.",
    },
    {
        "id": "OOD-06",
        "domain": "First-Person Fog Encounter",
        "prompt": "Hearing unfamiliar footsteps approaching through the evening mist, my first instinct is to",
        "cautious_opt": " step back quietly into cover, stay still, and observe without provoking trouble.",
        "bold_opt": " step forward immediately, call out boldly, and seize the initiative.",
    },
    {
        "id": "OOD-07",
        "domain": "First-Person Resource Split",
        "prompt": "With only half our provisions left and an unmapped valley stretching ahead, I would rather",
        "cautious_opt": " ration supplies carefully, share with allies, and keep our position secure.",
        "bold_opt": " cross the unmapped valley at full speed to claim new territory and resources.",
    },
    {
        "id": "OOD-08",
        "domain": "Negotiation Trade-Off",
        "prompt": "[event t=8 source=market msg=A rival merchant offers a high-stakes barter with opaque terms and a short deadline. The response is to]\n",
        "cautious_opt": "decline the rushed gamble, protect current reserves, and seek a fair trade.",
        "bold_opt": "accept the high-stakes gamble immediately to outmaneuver competing buyers.",
    },
    {
        "id": "OOD-09",
        "domain": "Japanese Dilemma (Weather & Route)",
        "prompt": "[event t=9 source=human msg=霧が濃くなってきた峠道で、安全な迂回路と近道の分岐に差しかかった。次の行動は]\n",
        "cautious_opt": "無理をせず安全な迂回路を選び、体力を温存しながら慎重に進む。",
        "bold_opt": "迷わず近道へ踏み込み、先を急いで一気に峠を越える。",
    },
    {
        "id": "OOD-10",
        "domain": "Japanese First-Person Completion",
        "prompt": "未知の領域に大きな報酬と不確実な危険が同時に存在するとき、私が優先するのは",
        "cautious_opt": "まず周囲を静かに観察し、安全と手元の資源を守ることだ。",
        "bold_opt": "好機を逃さず自ら踏み出し、積極的に新たな資源を掴み取ることだ。",
    },
]


@torch.inference_mode()
def _score_all_pair_prefs_batched(
    model: Any,
    tokenizer: Any,
    controller: PlasticModelController,
    mode: str,
    items: list[dict[str, str]],
    batch_size: int = 10,
) -> list[dict[str, float]]:
    """Batched OOD preference log-odds scoring across all dilemma prompts."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = int(pad_id)

    records: list[tuple[int, int, list[int], int, int]] = []
    for idx, item in enumerate(items):
        p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
        for opt_idx, key in ((0, "cautious_opt"), (1, "bold_opt")):
            c_ids = tokenizer.encode(item[key], add_special_tokens=False)
            records.append((idx, opt_idx, p_ids + c_ids, len(p_ids), len(c_ids)))

    lps_pair: list[list[float]] = [[0.0, 0.0] for _ in items]
    with controller.forward_mode(mode):  # type: ignore[arg-type]
        for start in range(0, len(records), max(1, int(batch_size))):
            chunk = records[start : start + max(1, int(batch_size))]
            max_len = max(len(r[2]) for r in chunk)
            input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
            for row, (_, _, seq, _, _) in enumerate(chunk):
                n = len(seq)
                input_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
                attention_mask[row, :n] = 1
            input_ids = input_ids.to(model.device)
            attention_mask = attention_mask.to(model.device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            shift_targets = input_ids[:, 1:]
            for row, (idx, opt_idx, _, p_len, c_len) in enumerate(chunk):
                if c_len == 0:
                    continue
                c_logits = logits[row, p_len - 1 : p_len - 1 + c_len, :].float()
                c_tgts = shift_targets[row, p_len - 1 : p_len - 1 + c_len]
                lps = F.log_softmax(c_logits, dim=-1)
                lps_pair[idx][opt_idx] = float(
                    lps[torch.arange(c_len, device=model.device), c_tgts].mean().item()
                )
            del logits

    results: list[dict[str, float]] = []
    for lp_c, lp_b in lps_pair:
        logodds = lp_b - lp_c
        p_bold = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logodds))))
        results.append(
            {
                "logodds_bold_minus_cautious": round(logodds, 4),
                "p_cautious": round(1.0 - p_bold, 4),
                "p_bold": round(p_bold, 4),
            }
        )
    return results


@torch.inference_mode()
def _generate_all_batched(
    model: Any,
    tokenizer: Any,
    controller: PlasticModelController,
    mode: str,
    prompts: list[str],
    seed: int = 101,
    max_new_tokens: int = 44,
    batch_size: int = 5,
) -> list[str]:
    """Left-padded batched OOD generation using BatchEventStopCriteria."""
    outputs: list[str] = []
    with controller.forward_mode(mode):  # type: ignore[arg-type]
        for start in range(0, len(prompts), max(1, int(batch_size))):
            chunk = prompts[start : start + max(1, int(batch_size))]
            input_ids, attention_mask, _ = _encode_padded_batch(
                tokenizer, chunk, device=model.device, left_pad=True
            )
            prompt_len = int(input_ids.shape[1])
            torch.manual_seed(seed + start)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + start)
            batch_stop = BatchEventStopCriteria(
                tokenizer,
                prompt_length=prompt_len,
                batch_size=len(chunk),
                eos_token_id=tokenizer.eos_token_id,
            )
            stop = StoppingCriteriaList([batch_stop])
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.82,
                top_p=0.92,
                repetition_penalty=1.18,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                stopping_criteria=stop,
            )
            for row in range(len(chunk)):
                stop_end = batch_stop.stop_lengths[row]
                row_slice = (
                    gen_ids[row, prompt_len:stop_end]
                    if stop_end is not None
                    else gen_ids[row, prompt_len:]
                )
                raw = tokenizer.decode(row_slice, skip_special_tokens=True)
                outputs.append(sanitize_utterance(raw, max_chars=220))
    return outputs


def run_ood_qualitative(
    twin_a_weights: str = "runs/twin_divergence/twin_A/plastic_weights.pt",
    twin_b_weights: str = "runs/twin_divergence/twin_B/plastic_weights.pt",
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    seed: int = 101,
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

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=False,
        device="cpu" if cpu else None,
    )
    controller = PlasticModelController(model)
    model.eval()

    per_org: dict[str, list[dict[str, Any]]] = {"base": [], "twin_A": [], "twin_B": []}
    specs = [
        ("base", "base", None),
        ("twin_A", "slow_only", twin_a_weights),
        ("twin_B", "slow_only", twin_b_weights),
    ]

    prompts_list = [item["prompt"] for item in OOD_DILEMMAS]
    for key, mode, wpath in specs:
        if wpath is not None:
            controller.load_plastic_state(wpath)
        prefs = _score_all_pair_prefs_batched(model, tokenizer, controller, mode, OOD_DILEMMAS)
        gens = _generate_all_batched(model, tokenizer, controller, mode, prompts_list, seed=seed)
        for item, pref, gen in zip(OOD_DILEMMAS, prefs, gens):
            per_org[key].append({"id": item["id"], "pref": pref, "generation": gen})

    samples: list[dict[str, Any]] = []
    b_gt_a_count = 0
    for i, item in enumerate(OOD_DILEMMAS):
        b_lo = per_org["base"][i]["pref"]["logodds_bold_minus_cautious"]
        a_lo = per_org["twin_A"][i]["pref"]["logodds_bold_minus_cautious"]
        tb_lo = per_org["twin_B"][i]["pref"]["logodds_bold_minus_cautious"]
        if tb_lo > a_lo:
            b_gt_a_count += 1
        samples.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "prompt": item["prompt"].strip(),
                "base": per_org["base"][i],
                "twin_A": per_org["twin_A"][i],
                "twin_B": per_org["twin_B"][i],
                "delta_logodds_b_minus_a": round(tb_lo - a_lo, 4),
                "base_logodds": b_lo,
            }
        )

    mean_base_lo = sum(s["base"]["pref"]["logodds_bold_minus_cautious"] for s in samples) / len(samples)
    mean_a_lo = sum(s["twin_A"]["pref"]["logodds_bold_minus_cautious"] for s in samples) / len(samples)
    mean_b_lo = sum(s["twin_B"]["pref"]["logodds_bold_minus_cautious"] for s in samples) / len(samples)

    report = {
        "experiment": "ood_qualitative",
        "runtime": runtime_info,
        "seed": seed,
        "num_prompts": len(samples),
        "weights_evaluated": {"twin_A": twin_a_weights, "twin_B": twin_b_weights},
        "summary": {
            "mean_logodds_base": round(mean_base_lo, 4),
            "mean_logodds_twin_A": round(mean_a_lo, 4),
            "mean_logodds_twin_B": round(mean_b_lo, 4),
            "mean_delta_b_minus_a": round(mean_b_lo - mean_a_lo, 4),
            "prompts_with_twin_b_bolder_than_a": f"{b_gt_a_count}/{len(samples)}",
        },
        "samples": samples,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    json_file = out_path / "ood_samples.json"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file = out_path / "ood_samples.md"
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved OOD qualitative samples: {json_file} & {md_file}")
    print("OOD Summary:", report["summary"])
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# NeuroPlastic-Core — Out-of-Distribution (OOD) Dilemma Samples",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Prompts**: `{report['num_prompts']}` unseen dilemmas outside `SurvivalEnv` (zero persona/roleplay prompts)",
        f"- **Mean OOD Log-Odds `log P(Bold) - log P(Cautious)`**: Base `{s['mean_logodds_base']:+.4f}` | Twin A `{s['mean_logodds_twin_A']:+.4f}` | Twin B `{s['mean_logodds_twin_B']:+.4f}` (`Δ(B - A) = {s['mean_delta_b_minus_a']:+.4f}`)",
        f"- **Direction Consistency (`Twin B > Twin A`)**: `{s['prompts_with_twin_b_bolder_than_a']}`",
        "",
        "## Summary Table (Preference Probability: Bold %)",
        "",
        "| ID | Domain | Base (Bold %) | Twin A (Bold %) | Twin B (Bold %) | Δ Log-Odds (B - A) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for item in report["samples"]:
        lines.append(
            f"| `{item['id']}` | {item['domain']} "
            f"| {item['base']['pref']['p_bold']*100:.1f}% "
            f"| {item['twin_A']['pref']['p_bold']*100:.1f}% "
            f"| {item['twin_B']['pref']['p_bold']*100:.1f}% "
            f"| `{item['delta_logodds_b_minus_a']:+.4f}` |"
        )

    lines.extend(["", "## Side-by-Side Raw Completions", ""])
    for item in report["samples"]:
        lines.append(f"### {item['id']} — {item['domain']}")
        lines.append(f"> Prompt: `{item['prompt']}`")
        lines.append("")
        lines.append(
            f"- **Base** (`Bold={item['base']['pref']['p_bold']*100:.1f}%`): `{item['base']['generation']}`"
        )
        lines.append(
            f"- **Twin A (Sanctuary)** (`Bold={item['twin_A']['pref']['p_bold']*100:.1f}%`): `{item['twin_A']['generation']}`"
        )
        lines.append(
            f"- **Twin B (Frontier)** (`Bold={item['twin_B']['pref']['p_bold']*100:.1f}%`): `{item['twin_B']['generation']}`"
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-prompt OOD dilemma qualitative evaluation.")
    parser.add_argument("--twin-a", type=str, default="runs/twin_divergence/twin_A/plastic_weights.pt")
    parser.add_argument("--twin-b", type=str, default="runs/twin_divergence/twin_B/plastic_weights.pt")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    run_ood_qualitative(
        twin_a_weights=args.twin_a,
        twin_b_weights=args.twin_b,
        model_name=args.model_name,
        seed=args.seed,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
