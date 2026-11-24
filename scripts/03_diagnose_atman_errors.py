import argparse
import gc
import json
from pathlib import Path
from peft import PeftModel
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from src.atman import (
    build_merlin_morgana_masks,
    compute_atman_sentence_scores,
    load_causal_lm,
)
from src.data_mc import ALL_LETTERS, build_mc_dataset, tokenize_mc_sample
from src.trainer_ma import clear_device_cache

ROLE_CATEGORIES = ["answer_fact", "bridge_fact", "distractor"]


def load_audit_model(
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
def diagnose_model_atman(
    model,
    ans_items: list[tuple[dict, dict]],
    mask_ratio_x: float = 0.6,
    atman_batch_size: int = 64,
    desc: str = "audit",
) -> dict:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    true_2hop_list: list[int] = []
    answer_only_list: list[int] = []
    fully_masked_list: list[int] = []
    distractor_beats_list: list[float] = []

    pooled_scores: dict[str, list[float]] = {k: [] for k in ROLE_CATEGORIES}
    per_example_records: list[dict] = []

    for idx, (sample, encoded) in enumerate(
        tqdm(ans_items, desc=desc, dynamic_ncols=True)
    ):
        gold_idx = ALL_LETTERS.index(sample["gold_letter"])
        atman_res = compute_atman_sentence_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=encoded["sentence_token_spans"],
            answer_token_ids=encoded["answer_token_ids"],
            gold_option_idx=gold_idx,
            batch_size=atman_batch_size,
        )
        scores = atman_res["sentence_scores"]
        roles = sample["sentence_roles"]

        mm = build_merlin_morgana_masks(
            sentence_scores=scores,
            sentence_token_spans=encoded["sentence_token_spans"],
            mask_ratio_x=mask_ratio_x,
            seq_len=len(encoded["input_ids"]),
            has_gold_answer=sample["has_gold_answer"],
            dtype=dtype,
            device=device,
        )
        del atman_res

        mo_kept = set(mm["morgana_kept_indices"])
        ans_indices = [i for i, r in enumerate(roles) if r == "answer_fact"]
        bridge_indices = [i for i, r in enumerate(roles) if r == "bridge_fact"]
        supp_indices = [
            i for i, r in enumerate(roles) if r in ("answer_fact", "bridge_fact")
        ]
        dist_indices = [i for i, r in enumerate(roles) if r == "distractor"]

        all_supp_in_mo = bool(supp_indices) and all(i in mo_kept for i in supp_indices)
        any_ans_in_mo = any(i in mo_kept for i in ans_indices)
        any_bridge_masked = any(i not in mo_kept for i in bridge_indices) or any(
            i not in mo_kept for i in supp_indices
        )

        true_2hop = 1 if all_supp_in_mo else 0
        answer_only = (
            1 if (not true_2hop and any_ans_in_mo and any_bridge_masked) else 0
        )
        fully_masked = 1 - true_2hop - answer_only

        if supp_indices and dist_indices:
            min_supp_score = min(scores[i] for i in supp_indices)
            beats = sum(1 for i in dist_indices if scores[i] > min_supp_score)
            dist_beats_rate = beats / len(dist_indices)
        else:
            dist_beats_rate = 0.0

        ex_cat_means: dict[str, float | None] = {}
        for cat in ROLE_CATEGORIES:
            cat_vals = [float(scores[i]) for i, r in enumerate(roles) if r == cat]
            pooled_scores[cat].extend(cat_vals)
            ex_cat_means[cat] = sum(cat_vals) / len(cat_vals) if cat_vals else None

        true_2hop_list.append(true_2hop)
        answer_only_list.append(answer_only)
        fully_masked_list.append(fully_masked)
        distractor_beats_list.append(dist_beats_rate)

        per_example_records.append(
            {
                "id": sample["id"],
                "true_2hop_leakage": true_2hop,
                "answer_only_leakage": answer_only,
                "fully_masked_support": fully_masked,
                "distractor_beats_support_rate": dist_beats_rate,
                "mean_scores": ex_cat_means,
            }
        )

        if (idx + 1) % 10 == 0:
            clear_device_cache(device)

    clear_device_cache(device)
    n = max(1, len(ans_items))
    mean_scores_by_cat = {
        cat: (sum(vals) / len(vals) if vals else 0.0)
        for cat, vals in pooled_scores.items()
    }

    return {
        "num_examples": len(ans_items),
        "true_2hop_leakage_rate": sum(true_2hop_list) / n,
        "answer_only_leakage_rate": sum(answer_only_list) / n,
        "fully_masked_support_rate": sum(fully_masked_list) / n,
        "distractor_beats_support_rate": sum(distractor_beats_list) / n,
        "mean_atman_score_by_category": mean_scores_by_cat,
        "pooled_scores_by_category": pooled_scores,
        "examples": per_example_records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default="meta-llama/Llama-3.2-1B-Instruct",
    )
    parser.add_argument(
        "--ma_checkpoint",
        type=str,
        default="outputs/checkpoints/llama3.2_1b_ma_skip_reject",
    )
    parser.add_argument("--num_samples", type=int, default=150)
    parser.add_argument("--mask_ratio_x", type=float, default=0.6)
    parser.add_argument("--atman_batch_size", type=int, default=64)
    parser.add_argument(
        "--output_json",
        type=str,
        default="results/atman_audit.json",
    )
    args = parser.parse_args()

    out_json_path = Path(args.output_json)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    val_samples = build_mc_dataset(
        split="validation",
        max_samples=max(200, int(args.num_samples * 1.4)),
        unanswerable_ratio=0.25,
        seed=42,
    )
    ans_samples = [s for s in val_samples if s["is_answerable"]][: args.num_samples]
    ans_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in ans_samples]

    audit_data = {}
    base_model = load_audit_model(args.model_id, None)
    audit_data["base"] = diagnose_model_atman(
        model=base_model,
        ans_items=ans_items,
        mask_ratio_x=args.mask_ratio_x,
        atman_batch_size=args.atman_batch_size,
        desc="base|atman_audit",
    )
    del base_model
    gc.collect()
    clear_device_cache("mps")

    ma_ckpt = Path(args.ma_checkpoint)
    if (ma_ckpt / "adapter_config.json").exists():
        ma_model = load_audit_model(args.model_id, ma_ckpt)
        audit_data["ma_skip_reject"] = diagnose_model_atman(
            model=ma_model,
            ans_items=ans_items,
            mask_ratio_x=args.mask_ratio_x,
            atman_batch_size=args.atman_batch_size,
            desc="ma_skip_reject|atman_audit",
        )
        del ma_model
        gc.collect()
        clear_device_cache("mps")

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    for key, res in audit_data.items():
        print(
            f"[{key}] 2hop_leak={res['true_2hop_leakage_rate']:.3f} "
            f"ans_only_leak={res['answer_only_leakage_rate']:.3f} "
            f"fully_masked={res['fully_masked_support_rate']:.3f} "
            f"dist_beats_supp={res['distractor_beats_support_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
