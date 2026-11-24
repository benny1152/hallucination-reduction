import argparse
import gc
import json
from pathlib import Path
import random
import numpy as np
from peft import PeftModel
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from src.atman import (
    compute_atman_sentence_scores,
    encode_prefix_cache,
    find_bridge_sentence,
    load_causal_lm,
    predict_with_masks,
)
from src.data_mc import ALL_LETTERS, REJECT_LETTER, build_mc_dataset, tokenize_mc_sample
from src.trainer_ma import clear_device_cache


def load_eval_model(
    model_id: str,
    adapter_dir: Path | None,
    device: str = "mps",
):
    base = load_causal_lm(
        model_name=model_id,
        device=device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if adapter_dir is None:
        return base
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_shortcut_conditions(
    model,
    eval_items: list[tuple[dict, dict, int]],
    compute_bridge_recall: bool = False,
    atman_batch_size: int = 64,
    desc: str = "eval",
) -> dict:
    device = next(model.parameters()).device
    model.eval()

    unmasked_hits = 0
    ans_del_hits = 0
    bridge_del_hits = 0
    dist_del_hits = 0

    bridge_top1_hits = 0
    bridge_top2_hits = 0
    top_ans_is_answer_fact_hits = 0

    for idx, (sample, encoded, rand_dist_idx) in enumerate(
        tqdm(eval_items, desc=desc, dynamic_ncols=True)
    ):
        spans = encoded["sentence_token_spans"]
        roles = sample["sentence_roles"]
        gold_letter = sample["gold_letter"]
        gold_idx = ALL_LETTERS.index(gold_letter)

        ans_spans = [spans[i] for i, r in enumerate(roles) if r == "answer_fact"]
        bridge_spans = [spans[i] for i, r in enumerate(roles) if r == "bridge_fact"]
        dist_spans = [spans[rand_dist_idx]]

        if compute_bridge_recall:
            atman_res = compute_atman_sentence_scores(
                model=model,
                input_ids=encoded["input_ids"],
                sentence_token_spans=spans,
                answer_token_ids=encoded["answer_token_ids"],
                gold_option_idx=gold_idx,
                batch_size=atman_batch_size,
            )
            prefix_cache = atman_res["prefix_cache"]
            prefix_len = atman_res["prefix_len"]
            atman_scores = atman_res["sentence_scores"]
            top_ans_idx = int(np.argmax(atman_scores))
            if roles[top_ans_idx] == "answer_fact":
                top_ans_is_answer_fact_hits += 1

            best_j, bridge_scores = find_bridge_sentence(
                sample["question"],
                sample["sentences"],
                top_ans_idx,
            )
            cand_indices = [
                j for j in range(len(sample["sentences"])) if j != top_ans_idx
            ]
            ranked_cands = sorted(
                cand_indices,
                key=lambda j: bridge_scores[j],
                reverse=True,
            )
            top1_idx = best_j
            top2_indices = set(ranked_cands[:2])
            if roles[top1_idx] == "bridge_fact":
                bridge_top1_hits += 1
            if any(roles[j] == "bridge_fact" for j in top2_indices):
                bridge_top2_hits += 1
            del atman_res
        else:
            prefix_len = spans[-1][1] if spans else 1
            prefix_cache = encode_prefix_cache(
                model, encoded["input_ids"], prefix_len
            )

        preds, _ = predict_with_masks(
            model=model,
            input_ids=encoded["input_ids"],
            answer_token_ids=encoded["answer_token_ids"],
            suppressed_spans_list=[[], ans_spans, bridge_spans, dist_spans],
            prefix_cache=prefix_cache,
            prefix_len=prefix_len,
        )
        del prefix_cache

        if preds[0] == gold_letter:
            unmasked_hits += 1
        if preds[1] == REJECT_LETTER:
            ans_del_hits += 1
        if preds[2] == REJECT_LETTER:
            bridge_del_hits += 1
        if preds[3] == gold_letter:
            dist_del_hits += 1

        if (idx + 1) % 10 == 0:
            clear_device_cache(device)

    clear_device_cache(device)
    n = max(1, len(eval_items))
    out = {
        "num_examples": len(eval_items),
        "unmasked_acc": unmasked_hits / n,
        "ans_del_soundness": ans_del_hits / n,
        "bridge_del_soundness": bridge_del_hits / n,
        "dist_del_acc": dist_del_hits / n,
    }
    if compute_bridge_recall:
        out["top_atman_is_answer_fact_rate"] = top_ans_is_answer_fact_hits / n
        out["bridge_top1_recall"] = bridge_top1_hits / n
        out["bridge_top2_recall"] = bridge_top2_hits / n
    return out


def print_summary_table(results: dict):
    header = (
        f"{'Model':<22} | {'Unmasked Acc':>12} | {'Ans-Del Sound':>13} | "
        f"{'Bridge-Del Sound':>16} | {'Dist-Del Acc':>12}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for model_key in ("base", "ma_skip_reject", "ma_entire_dataset"):
        if model_key not in results:
            continue
        r = results[model_key]
        print(
            f"{model_key:<22} | "
            f"{100 * r['unmasked_acc']:>11.1f}% | "
            f"{100 * r['ans_del_soundness']:>12.1f}% | "
            f"{100 * r['bridge_del_soundness']:>15.1f}% | "
            f"{100 * r['dist_del_acc']:>11.1f}%"
        )
    print(sep)
    if "ma_skip_reject" in results and "bridge_top1_recall" in results["ma_skip_reject"]:
        r_ma = results["ma_skip_reject"]
        print(
            f"Unsupervised Bridge Detector (on ma_skip_reject top AtMan sentence): "
            f"Top-1 Recall = {100 * r_ma['bridge_top1_recall']:.1f}% | "
            f"Top-2 Recall = {100 * r_ma['bridge_top2_recall']:.1f}% | "
            f"Top-1 AtMan == answer_fact = {100 * r_ma['top_atman_is_answer_fact_rate']:.1f}%"
        )
        print(sep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default="meta-llama/Llama-3.2-1B-Instruct",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="outputs/checkpoints",
    )
    parser.add_argument(
        "--model_short",
        type=str,
        default="llama3.2_1b",
    )
    parser.add_argument("--num_samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_json",
        type=str,
        default="outputs/phase3a_shortcut.json",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    val_pool = build_mc_dataset(
        split="validation",
        max_samples=max(350, int(args.num_samples * 2.2)),
        unanswerable_ratio=0.25,
        seed=args.seed,
    )

    rng = random.Random(args.seed)
    filtered_items: list[tuple[dict, dict, int]] = []
    for sample in val_pool:
        if not sample["is_answerable"]:
            continue
        roles = sample["sentence_roles"]
        has_ans = any(r == "answer_fact" for r in roles)
        has_bridge = any(r == "bridge_fact" for r in roles)
        dist_indices = [i for i, r in enumerate(roles) if r == "distractor"]
        if has_ans and has_bridge and dist_indices:
            rand_dist = rng.choice(dist_indices)
            filtered_items.append(
                (sample, tokenize_mc_sample(sample, tokenizer), rand_dist)
            )
            if len(filtered_items) == args.num_samples:
                break

    ckpt_root = Path(args.checkpoint_dir)
    model_specs = [
        ("base", None, False),
        (
            "ma_skip_reject",
            ckpt_root / f"{args.model_short}_ma_skip_reject",
            True,
        ),
        (
            "ma_entire_dataset",
            ckpt_root / f"{args.model_short}_ma_entire_dataset",
            False,
        ),
    ]

    results = {}
    for key, adapter_path, do_bridge in model_specs:
        if adapter_path is not None and not (adapter_path / "adapter_config.json").exists():
            continue
        model = load_eval_model(args.model_id, adapter_path)
        results[key] = evaluate_shortcut_conditions(
            model=model,
            eval_items=filtered_items,
            compute_bridge_recall=do_bridge,
            desc=f"phase3a|{key}",
        )
        del model
        gc.collect()
        clear_device_cache("mps")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_summary_table(results)


if __name__ == "__main__":
    main()

