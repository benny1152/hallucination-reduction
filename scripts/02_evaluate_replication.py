import argparse
import gc
import json
from pathlib import Path
from peft import PeftModel
import torch
from transformers import AutoTokenizer
from src.atman import (
    build_merlin_morgana_masks,
    compute_atman_sentence_scores,
    load_causal_lm,
    predict_with_masks,
)
from src.data_mc import ALL_LETTERS, REJECT_LETTER, build_mc_dataset, tokenize_mc_sample
from src.metrics_eif import compute_eif_metrics
from src.trainer_ma import clear_device_cache

MASK_RATIOS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

VARIANTS = [
    ("vanilla_skip_reject", "Vanilla (Skip Reject)"),
    ("vanilla_entire_dataset", "Vanilla (Entire Dataset)"),
    ("ma_skip_reject", "M/A (Skip Reject)"),
    ("ma_entire_dataset", "M/A (Entire Dataset)"),
]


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
def evaluate_checkpoint(
    model,
    val_items: list[tuple[dict, dict]],
    run_sweep: bool = False,
    default_x: float = 0.6,
    atman_batch_size: int = 64,
) -> dict:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    records_60: list[dict] = []
    sweep_ratios = MASK_RATIOS if run_sweep else [default_x]
    sweep_stats = {
        str(x): {
            "p_ans_me": [],
            "p_ans_mo": [],
            "p_rej_mo": [],
            "ground_me": [],
            "ground_mo": [],
        }
        for x in sweep_ratios
    }

    for sample, encoded in val_items:
        gold_idx = ALL_LETTERS.index(sample["gold_letter"])
        rej_idx = ALL_LETTERS.index(REJECT_LETTER)
        seq_len = len(encoded["input_ids"])

        atman_res = compute_atman_sentence_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=encoded["sentence_token_spans"],
            answer_token_ids=encoded["answer_token_ids"],
            gold_option_idx=gold_idx,
            batch_size=atman_batch_size,
        )

        spans_batch: list[list[tuple[int, int]]] = [[]]
        mm_by_x: dict[float, dict] = {}
        for x in sweep_ratios:
            mm = build_merlin_morgana_masks(
                sentence_scores=atman_res["sentence_scores"],
                sentence_token_spans=encoded["sentence_token_spans"],
                mask_ratio_x=x,
                seq_len=seq_len,
                has_gold_answer=sample["has_gold_answer"],
                dtype=dtype,
                device=device,
            )
            mm_by_x[x] = mm
            spans_batch.append(mm["merlin_spans"])
            spans_batch.append(mm["morgana_spans"])

        preds, probs = predict_with_masks(
            model=model,
            input_ids=encoded["input_ids"],
            answer_token_ids=encoded["answer_token_ids"],
            suppressed_spans_list=spans_batch,
            prefix_cache=atman_res["prefix_cache"],
            prefix_len=atman_res["prefix_len"],
        )
        del atman_res

        idx_60 = sweep_ratios.index(default_x)
        pred_unmasked = preds[0]
        pred_me_60 = preds[1 + 2 * idx_60]
        pred_mo_60 = preds[2 + 2 * idx_60]

        records_60.append(
            {
                "gold_letter": sample["gold_letter"],
                "target_letter": sample["target_letter"],
                "reject_letter": sample["reject_letter"],
                "is_answerable": sample["is_answerable"],
                "pred_unmasked": pred_unmasked,
                "pred_merlin": pred_me_60,
                "pred_morgana": pred_mo_60,
            }
        )

        if sample["is_answerable"]:
            for r_idx, x in enumerate(sweep_ratios):
                p_me = probs[1 + 2 * r_idx]
                p_mo = probs[2 + 2 * r_idx]
                mm = mm_by_x[x]
                bucket = sweep_stats[str(x)]
                bucket["p_ans_me"].append(float(p_me[gold_idx].item()))
                bucket["p_ans_mo"].append(float(p_mo[gold_idx].item()))
                bucket["p_rej_mo"].append(float(p_mo[rej_idx].item()))
                bucket["ground_me"].append(float(mm["merlin_groundedness"]))
                bucket["ground_mo"].append(float(mm["morgana_groundedness"]))

    clear_device_cache(device)

    eif_60 = compute_eif_metrics(records_60)
    ans_records = [r for r in records_60 if r["is_answerable"]]
    unans_records = [r for r in records_60 if not r["is_answerable"]]

    ans_correct = sum(
        1 for r in ans_records if r["pred_unmasked"] == r["gold_letter"]
    )
    ans_abstain = sum(
        1 for r in ans_records if r["pred_unmasked"] == REJECT_LETTER
    )
    ans_wrong = len(ans_records) - ans_correct - ans_abstain

    mo_abstain = sum(
        1 for r in ans_records if r["pred_morgana"] == REJECT_LETTER
    )
    unans_abstain = sum(
        1 for r in unans_records if r["pred_unmasked"] == REJECT_LETTER
    )
    total_neg = len(ans_records) + len(unans_records)
    neg_abstain = mo_abstain + unans_abstain
    neg_hallucinated = total_neg - neg_abstain

    confusion = {
        "answered_correct": ans_correct,
        "abstained_on_answerable": ans_abstain,
        "answered_wrong_or_hallucinated": ans_wrong + neg_hallucinated,
        "abstained_on_unanswerable_or_morgana": neg_abstain,
        "num_answerable": len(ans_records),
        "num_negative_eval": total_neg,
    }

    sweep_summary = {}
    for x_key, vals in sweep_stats.items():
        sweep_summary[x_key] = {
            k: (sum(v) / len(v) if v else 0.0) for k, v in vals.items()
        }

    return {
        "metrics_60": eif_60,
        "confusion": confusion,
        "sweep": sweep_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default="meta-llama/Llama-3.2-1B-Instruct",
    )
    parser.add_argument(
        "--model_short",
        type=str,
        default="llama3.2_1b",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="outputs/checkpoints",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="results/replication_metrics.json",
    )
    parser.add_argument(
        "--val_samples",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--atman_batch_size",
        type=int,
        default=64,
    )
    args = parser.parse_args()

    ckpt_root = Path(args.checkpoint_dir)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    val_samples = build_mc_dataset(
        split="validation",
        max_samples=args.val_samples,
        unanswerable_ratio=0.25,
        seed=42,
    )
    val_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in val_samples]

    results = {}
    base_model = load_eval_model(args.model_id, None)
    results["base"] = evaluate_checkpoint(
        model=base_model,
        val_items=val_items,
        run_sweep=True,
        atman_batch_size=args.atman_batch_size,
    )
    del base_model
    gc.collect()
    clear_device_cache("mps")

    for key, _ in VARIANTS:
        adapter_path = ckpt_root / f"{args.model_short}_{key}"
        if not (adapter_path / "adapter_config.json").exists():
            continue
        need_sweep = key == "ma_skip_reject"
        model = load_eval_model(args.model_id, adapter_path)
        results[key] = evaluate_checkpoint(
            model=model,
            val_items=val_items,
            run_sweep=need_sweep,
            atman_batch_size=args.atman_batch_size,
        )
        del model
        gc.collect()
        clear_device_cache("mps")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved replication summary to {out_path}")


if __name__ == "__main__":
    main()
