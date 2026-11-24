import argparse
import gc
import json
from pathlib import Path
import random
import time
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from src.atman import (
    build_merlin_morgana_masks,
    compute_atman_sentence_scores,
    load_causal_lm,
)
from src.data_mc import ALL_LETTERS, build_mc_dataset, tokenize_mc_sample
from src.sap_prover import (
    compute_attn_1pass_scores,
    compute_sap_1pass_scores,
    fit_sap_mass_mean,
)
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


def score_prover_metrics(
    all_examples_scores: list[tuple[dict, list[tuple[int, int]], list[float]]],
    latencies_ms: list[float],
    mask_ratio_x: float = 0.6,
) -> dict:
    y_true_all: list[int] = []
    y_score_all: list[float] = []

    ans_top2_hits = 0
    bridge_top2_hits = 0
    ans_c_me_hits = 0
    bridge_c_me_hits = 0
    merlin_2hop_hits = 0
    dist_beats_list: list[float] = []

    for sample, spans, scores in all_examples_scores:
        roles = sample["sentence_roles"]
        num_sents = len(scores)
        for j, r in enumerate(roles):
            y_true_all.append(1 if r in ("answer_fact", "bridge_fact") else 0)
            y_score_all.append(float(scores[j]))

        sorted_idx = sorted(range(num_sents), key=lambda i: scores[i], reverse=True)
        top2_set = set(sorted_idx[:2])

        mm = build_merlin_morgana_masks(
            sentence_scores=scores,
            sentence_token_spans=spans,
            mask_ratio_x=mask_ratio_x,
            seq_len=spans[-1][1] if spans else 1,
            has_gold_answer=sample["has_gold_answer"],
        )
        me_kept = set(mm["merlin_kept_indices"])

        ans_indices = [i for i, r in enumerate(roles) if r == "answer_fact"]
        bridge_indices = [i for i, r in enumerate(roles) if r == "bridge_fact"]
        supp_indices = ans_indices + bridge_indices
        dist_indices = [i for i, r in enumerate(roles) if r == "distractor"]

        if any(i in top2_set for i in ans_indices):
            ans_top2_hits += 1
        if any(i in top2_set for i in bridge_indices):
            bridge_top2_hits += 1

        has_ans_me = any(i in me_kept for i in ans_indices)
        has_bridge_me = any(i in me_kept for i in bridge_indices)
        if has_ans_me:
            ans_c_me_hits += 1
        if has_bridge_me:
            bridge_c_me_hits += 1
        if has_ans_me and has_bridge_me:
            merlin_2hop_hits += 1

        if supp_indices and dist_indices:
            min_supp = min(scores[i] for i in supp_indices)
            beats = sum(1 for i in dist_indices if scores[i] > min_supp)
            dist_beats_list.append(beats / len(dist_indices))

    n = max(1, len(all_examples_scores))
    auroc = (
        float(roc_auc_score(y_true_all, y_score_all))
        if len(set(y_true_all)) > 1
        else 0.5
    )

    return {
        "prover_latency_ms_per_example": (
            sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
        ),
        "support_auroc": auroc,
        "answer_fact_top2_recall": ans_top2_hits / n,
        "bridge_fact_top2_recall": bridge_top2_hits / n,
        "answer_fact_c_me_recall": ans_c_me_hits / n,
        "bridge_fact_c_me_recall": bridge_c_me_hits / n,
        "dist_beats_supp": (
            sum(dist_beats_list) / len(dist_beats_list) if dist_beats_list else 0.0
        ),
        "merlin_2hop_groundedness": merlin_2hop_hits / n,
    }


@torch.no_grad()
def benchmark_model_provers(
    model,
    calib_items: list[tuple[dict, dict]],
    val_items: list[tuple[dict, dict]],
    mask_ratio_x: float = 0.6,
    atman_batch_size: int = 64,
    model_tag: str = "base",
) -> dict:
    device = next(model.parameters()).device
    model.eval()

    t_fit0 = time.perf_counter()
    w_sap = fit_sap_mass_mean(model, calib_items)
    sap_fit_sec = time.perf_counter() - t_fit0
    clear_device_cache(device)

    atman_records: list[tuple[dict, list[tuple[int, int]], list[float]]] = []
    atman_latencies: list[float] = []

    attn_records: list[tuple[dict, list[tuple[int, int]], list[float]]] = []
    attn_latencies: list[float] = []

    c_attn_records: list[tuple[dict, list[tuple[int, int]], list[float]]] = []
    c_attn_latencies: list[float] = []

    sap_records: list[tuple[dict, list[tuple[int, int]], list[float]]] = []
    sap_latencies: list[float] = []

    for idx, (sample, encoded) in enumerate(
        tqdm(val_items, desc=f"prover_bench|{model_tag}", dynamic_ncols=True)
    ):
        spans = encoded["sentence_token_spans"]
        gold_idx = ALL_LETTERS.index(sample["gold_letter"])

        t0 = time.perf_counter()
        atman_res = compute_atman_sentence_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=spans,
            answer_token_ids=encoded["answer_token_ids"],
            gold_option_idx=gold_idx,
            batch_size=atman_batch_size,
        )
        atman_ms = (time.perf_counter() - t0) * 1000.0
        atman_records.append((sample, spans, atman_res["sentence_scores"]))
        atman_latencies.append(atman_ms)
        del atman_res

        sap_res = compute_sap_1pass_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=spans,
            w_sap=w_sap,
            need_prefix_cache=False,
        )
        sap_records.append((sample, spans, sap_res["sentence_scores"]))
        sap_latencies.append(sap_res["latency_ms"])

        attn_res = compute_attn_1pass_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=spans,
        )
        attn_records.append((sample, spans, attn_res["sentence_scores"]))
        attn_latencies.append(attn_res["latency_ms"])
        c_attn_records.append((sample, spans, attn_res["c_attn_scores"]))
        c_attn_latencies.append(attn_res["latency_ms"])

        if (idx + 1) % 8 == 0:
            clear_device_cache(device)

    clear_device_cache(device)

    return {
        "sap_calibration_fit_seconds": sap_fit_sec,
        "atman_mpass": score_prover_metrics(
            atman_records, atman_latencies, mask_ratio_x=mask_ratio_x
        ),
        "attn_1pass": score_prover_metrics(
            attn_records, attn_latencies, mask_ratio_x=mask_ratio_x
        ),
        "c_attn_1pass": score_prover_metrics(
            c_attn_records, c_attn_latencies, mask_ratio_x=mask_ratio_x
        ),
        "sap_mass_mean_1pass": score_prover_metrics(
            sap_records, sap_latencies, mask_ratio_x=mask_ratio_x
        ),
    }


def print_prover_benchmark_table(results: dict):
    header = (
        f"{'Model / Prover':<34} | {'Lat(ms)':>8} | {'AUROC':>6} | "
        f"{'AnsTop2':>7} | {'BrdgTop2':>8} | {'BrdgInMe':>8} | "
        f"{'Dist>Supp':>9} | {'2HopGrnd':>8}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for model_key, m_res in results.items():
        for prover_key in (
            "atman_mpass",
            "attn_1pass",
            "c_attn_1pass",
            "sap_mass_mean_1pass",
        ):
            if prover_key not in m_res:
                continue
            p = m_res[prover_key]
            tag = f"{model_key}:{prover_key}"
            print(
                f"{tag:<34} | "
                f"{p['prover_latency_ms_per_example']:>8.1f} | "
                f"{p['support_auroc']:>6.3f} | "
                f"{100 * p['answer_fact_top2_recall']:>6.1f}% | "
                f"{100 * p['bridge_fact_top2_recall']:>7.1f}% | "
                f"{100 * p['bridge_fact_c_me_recall']:>7.1f}% | "
                f"{100 * p['dist_beats_supp']:>8.1f}% | "
                f"{100 * p['merlin_2hop_groundedness']:>7.1f}%"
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
        "--ma_checkpoint",
        type=str,
        default="outputs/checkpoints/llama3.2_1b_ma_skip_reject",
    )
    parser.add_argument("--calib_samples", type=int, default=200)
    parser.add_argument("--val_samples", type=int, default=150)
    parser.add_argument("--mask_ratio_x", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_json",
        type=str,
        default="outputs/phase4_prover_benchmark.json",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    raw_train = build_mc_dataset(
        split="train",
        max_samples=1000,
        unanswerable_ratio=0.25,
        seed=args.seed,
    )
    calib_samples = [s for s in raw_train if s["is_answerable"]][: args.calib_samples]
    calib_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in calib_samples]

    raw_val = build_mc_dataset(
        split="validation",
        max_samples=max(350, int(args.val_samples * 2.2)),
        unanswerable_ratio=0.25,
        seed=args.seed,
    )
    val_samples: list[dict] = []
    for s in raw_val:
        if not s["is_answerable"]:
            continue
        roles = s["sentence_roles"]
        if any(r == "answer_fact" for r in roles) and any(
            r == "bridge_fact" for r in roles
        ):
            val_samples.append(s)
            if len(val_samples) == args.val_samples:
                break
    val_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in val_samples]

    results = {}
    base_model = load_eval_model(args.model_id, None)
    results["base"] = benchmark_model_provers(
        model=base_model,
        calib_items=calib_items,
        val_items=val_items,
        mask_ratio_x=args.mask_ratio_x,
        model_tag="base",
    )
    del base_model
    gc.collect()
    clear_device_cache("mps")

    ma_ckpt = Path(args.ma_checkpoint)
    if (ma_ckpt / "adapter_config.json").exists():
        ma_model = load_eval_model(args.model_id, ma_ckpt)
        results["ma_skip_reject"] = benchmark_model_provers(
            model=ma_model,
            calib_items=calib_items,
            val_items=val_items,
            mask_ratio_x=args.mask_ratio_x,
            model_tag="ma_skip_reject",
        )
        del ma_model
        gc.collect()
        clear_device_cache("mps")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_prover_benchmark_table(results)


if __name__ == "__main__":
    main()

