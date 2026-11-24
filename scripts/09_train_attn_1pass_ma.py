import argparse
import gc
import importlib
import json
from pathlib import Path
import random
import time
import matplotlib.pyplot as plt
import numpy as np
from peft import PeftModel
from tqdm import tqdm
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
import yaml
from src.atman import (
    _expand_prefix_cache,
    build_merlin_morgana_masks,
    build_suffix_atman_mask,
    encode_prefix_cache,
    load_causal_lm,
    predict_with_masks,
)
from src.data_mc import ALL_LETTERS, REJECT_LETTER, build_mc_dataset, tokenize_mc_sample
from src.metrics_eif import compute_eif_metrics
from src.sap_prover import compute_attn_1pass_scores
from src.trainer_ma import clear_device_cache, create_lora_model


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
def benchmark_attn_variants(
    model,
    val_items: list[tuple[dict, dict]],
    mask_ratio_x: float = 0.6,
    desc: str = "bench_c_attn",
) -> dict:
    bench_mod = importlib.import_module("scripts.07_benchmark_1pass_provers")
    device = next(model.parameters()).device
    model.eval()

    attn_records = []
    attn_lats = []
    c_attn_records = []
    c_attn_lats = []

    for idx, (sample, encoded) in enumerate(
        tqdm(val_items, desc=desc, dynamic_ncols=True)
    ):
        spans = encoded["sentence_token_spans"]
        res = compute_attn_1pass_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=spans,
        )
        attn_records.append((sample, spans, res["sentence_scores"]))
        attn_lats.append(res["latency_ms"])
        c_attn_records.append((sample, spans, res["c_attn_scores"]))
        c_attn_lats.append(res["latency_ms"])
        if (idx + 1) % 10 == 0:
            clear_device_cache(device)

    clear_device_cache(device)
    return {
        "attn_1pass": bench_mod.score_prover_metrics(
            attn_records, attn_lats, mask_ratio_x=mask_ratio_x
        ),
        "c_attn_1pass": bench_mod.score_prover_metrics(
            c_attn_records, c_attn_lats, mask_ratio_x=mask_ratio_x
        ),
    }


def backward_attn_sample_loss(
    model,
    sample: dict,
    encoded: dict,
    prover_type: str = "c_attn_1pass",
    variant: str = "ma_attn_1pass",
    mask_ratio_x: float = 0.6,
    grad_accum_steps: int = 4,
) -> float:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    input_ids = encoded["input_ids"]
    seq_len = len(input_ids)
    spans = encoded["sentence_token_spans"]
    batch_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    option_ids_tensor = torch.tensor(
        encoded["answer_token_ids"], dtype=torch.long, device=device
    )

    gold_idx = ALL_LETTERS.index(sample["gold_letter"])
    reject_idx = ALL_LETTERS.index(REJECT_LETTER)

    model.eval()
    attn_res = compute_attn_1pass_scores(
        model=model,
        input_ids=input_ids,
        sentence_token_spans=spans,
    )
    c_scores = attn_res["c_attn_scores"]
    scores = (
        c_scores if prover_type == "c_attn_1pass" else attn_res["sentence_scores"]
    )
    prefix_len = attn_res["prefix_len"]

    mm = build_merlin_morgana_masks(
        sentence_scores=scores,
        sentence_token_spans=spans,
        mask_ratio_x=mask_ratio_x,
        seq_len=seq_len,
        has_gold_answer=sample["has_gold_answer"],
        dtype=dtype,
        device=device,
    )

    num_sents = len(scores)
    sorted_idx = sorted(range(num_sents), key=lambda i: scores[i], reverse=True)
    k = min(max(int(round(mask_ratio_x * num_sents)), 0), num_sents)

    use_2hop_gate = False
    if variant == "ma_attn_multihop" and num_sents >= 2:
        idx_2 = sorted_idx[1]
        median_c = float(np.median(c_scores))
        if c_scores[idx_2] > 0.0 and c_scores[idx_2] > median_c:
            use_2hop_gate = True

    if use_2hop_gate:
        top1_idx = sorted_idx[0]
        top2_idx = sorted_idx[1]
        must_keep = {top1_idx, top2_idx}
        merlin_supp = [i for i in mm["merlin_suppressed_indices"] if i not in must_keep]
        merlin_spans = [spans[i] for i in merlin_supp]
        mo_2hop_indices = sorted_idx[1 : 1 + k]
        mo_2hop_spans = [spans[i] for i in mo_2hop_indices]
        view_spans = [[], merlin_spans, mm["morgana_spans"], mo_2hop_spans]
    else:
        view_spans = [[], mm["merlin_spans"], mm["morgana_spans"]]

    n_views = len(view_spans)
    model.train()
    prefix_ids = batch_ids[:, :prefix_len]
    prefix_out = model(
        input_ids=prefix_ids,
        use_cache=True,
        logits_to_keep=1,
    )
    suffix_ids = batch_ids[:, prefix_len:].expand(n_views, seq_len - prefix_len)
    cache_n = _expand_prefix_cache(prefix_out.past_key_values, n_views)
    attn_mask_n = build_suffix_atman_mask(
        prefix_len=prefix_len,
        suffix_len=seq_len - prefix_len,
        suppressed_spans_per_batch=view_spans,
        dtype=dtype,
        device=device,
    )
    outputs = model(
        input_ids=suffix_ids,
        attention_mask=attn_mask_n,
        past_key_values=cache_n,
        use_cache=True,
        logits_to_keep=1,
    )
    option_logits = (
        outputs.logits[:, -1, :].index_select(-1, option_ids_tensor).float()
    )

    gold_tensor = torch.tensor([gold_idx], dtype=torch.long, device=device)
    reject_tensor = torch.tensor([reject_idx], dtype=torch.long, device=device)

    loss_util = F.cross_entropy(option_logits[0:1], gold_tensor)
    loss_me = F.cross_entropy(option_logits[1:2], gold_tensor)
    loss_mo = F.cross_entropy(option_logits[2:3], reject_tensor)

    if n_views == 4:
        loss_mo_2hop = F.cross_entropy(option_logits[3:4], reject_tensor)
        total_loss = (
            0.35 * loss_util
            + 0.35 * loss_me
            + 0.15 * loss_mo
            + 0.15 * loss_mo_2hop
        )
    else:
        total_loss = (loss_util + loss_me + loss_mo) / 3.0

    (total_loss / grad_accum_steps).backward()
    loss_item = float(total_loss.detach().item())
    del prefix_out, cache_n, attn_mask_n, outputs, option_logits, total_loss
    return loss_item


def train_attn_variant(
    model_id: str,
    lora_cfg: dict,
    train_items: list[tuple[dict, dict]],
    prover_type: str,
    variant: str,
    save_dir: Path,
    init_adapter: Path | None = None,
    max_steps: int = 100,
    lr: float = 2e-5,
    grad_accum_steps: int = 4,
    mask_ratio_x: float = 0.6,
    seed: int = 42,
    device: str = "mps",
) -> float:
    if init_adapter is not None and (init_adapter / "adapter_config.json").exists():
        base_model = load_causal_lm(
            model_name=model_id,
            device=device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(
            base_model,
            str(init_adapter),
            is_trainable=True,
        )
        model.to(device)
    else:
        model = create_lora_model(
            model_name=model_id,
            lora_cfg=lora_cfg,
            device=device,
            dtype=torch.bfloat16,
        )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
    )
    warmup_steps = max(1, int(0.05 * max_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )

    rng = random.Random(seed)
    pool_indices = list(range(len(train_items)))
    rng.shuffle(pool_indices)
    cursor = 0

    t_start = time.perf_counter()
    pbar = tqdm(
        range(1, max_steps + 1),
        desc=f"train|{variant}",
        dynamic_ncols=True,
    )
    for step in pbar:
        optimizer.zero_grad()
        step_loss = 0.0
        for _ in range(grad_accum_steps):
            if cursor >= len(pool_indices):
                rng.shuffle(pool_indices)
                cursor = 0
            sample, encoded = train_items[pool_indices[cursor]]
            cursor += 1
            loss_val = backward_attn_sample_loss(
                model=model,
                sample=sample,
                encoded=encoded,
                prover_type=prover_type,
                variant=variant,
                mask_ratio_x=mask_ratio_x,
                grad_accum_steps=grad_accum_steps,
            )
            step_loss += loss_val / grad_accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % 5 == 0:
            clear_device_cache(device)
        pbar.set_postfix(loss=f"{step_loss:.4f}")

    total_sec = time.perf_counter() - t_start
    sec_per_step = total_sec / max(max_steps, 1)

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    with open(save_dir / "train_meta.json", "w", encoding="utf-8") as mf:
        json.dump(
            {
                "sec_per_step": sec_per_step,
                "max_steps": max_steps,
                "prover_type": prover_type,
            },
            mf,
            indent=2,
        )

    del model
    gc.collect()
    clear_device_cache(device)
    return sec_per_step


@torch.no_grad()
def evaluate_attn_checkpoint(
    model,
    eval_items: list[tuple[dict, dict, int]],
    prover_type: str = "c_attn_1pass",
    mask_ratio_x: float = 0.6,
    desc: str = "eval_attn",
) -> dict:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.eval()

    unmasked_hits = 0
    ans_del_hits = 0
    bridge_del_hits = 0
    dist_del_hits = 0
    eif_records: list[dict] = []

    for idx, (sample, encoded, rand_dist_idx) in enumerate(
        tqdm(eval_items, desc=desc, dynamic_ncols=True)
    ):
        spans = encoded["sentence_token_spans"]
        roles = sample["sentence_roles"]
        gold_letter = sample["gold_letter"]

        attn_res = compute_attn_1pass_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=spans,
        )
        scores = (
            attn_res["c_attn_scores"]
            if prover_type == "c_attn_1pass"
            else attn_res["sentence_scores"]
        )
        prefix_len = attn_res["prefix_len"]
        prefix_cache = encode_prefix_cache(
            model, encoded["input_ids"], prefix_len
        )

        mm = build_merlin_morgana_masks(
            sentence_scores=scores,
            sentence_token_spans=spans,
            mask_ratio_x=mask_ratio_x,
            seq_len=len(encoded["input_ids"]),
            has_gold_answer=sample["has_gold_answer"],
            dtype=dtype,
            device=device,
        )

        ans_spans = [spans[i] for i, r in enumerate(roles) if r == "answer_fact"]
        bridge_spans = [spans[i] for i, r in enumerate(roles) if r == "bridge_fact"]
        dist_spans = [spans[rand_dist_idx]]

        preds, _ = predict_with_masks(
            model=model,
            input_ids=encoded["input_ids"],
            answer_token_ids=encoded["answer_token_ids"],
            suppressed_spans_list=[
                [],
                ans_spans,
                bridge_spans,
                dist_spans,
                mm["merlin_spans"],
                mm["morgana_spans"],
            ],
            prefix_cache=prefix_cache,
            prefix_len=prefix_len,
        )
        del prefix_cache, attn_res

        if preds[0] == gold_letter:
            unmasked_hits += 1
        if preds[1] == REJECT_LETTER:
            ans_del_hits += 1
        if preds[2] == REJECT_LETTER:
            bridge_del_hits += 1
        if preds[3] == gold_letter:
            dist_del_hits += 1

        eif_records.append(
            {
                "gold_letter": gold_letter,
                "target_letter": sample["target_letter"],
                "reject_letter": sample["reject_letter"],
                "is_answerable": True,
                "pred_unmasked": preds[0],
                "pred_merlin": preds[4],
                "pred_morgana": preds[5],
            }
        )

        if (idx + 1) % 10 == 0:
            clear_device_cache(device)

    clear_device_cache(device)
    n = max(1, len(eval_items))
    eif = compute_eif_metrics(eif_records)

    return {
        "num_examples": len(eval_items),
        "unmasked_acc": unmasked_hits / n,
        "ans_del_soundness": ans_del_hits / n,
        "bridge_del_soundness": bridge_del_hits / n,
        "dist_del_acc": dist_del_hits / n,
        "cond_completeness": eif["cond_completeness"],
        "cond_soundness": eif["cond_soundness"],
        "cond_eif": eif["cond_eif"],
    }


def print_master_tables(summary: dict):
    p_ref = summary.get("prover_benchmark", {}).get("ma_skip_reject", {})
    if p_ref:
        p_hdr = (
            f"{'Prover (on ma_skip_reject)':<28} | {'Lat(ms)':>8} | {'AUROC':>6} | "
            f"{'AnsTop2':>7} | {'BrdgTop2':>8} | {'BrdgInMe':>8} | "
            f"{'Dist>Supp':>9} | {'2HopGrnd':>8}"
        )
        p_sep = "-" * len(p_hdr)
        print("\n" + p_sep)
        print(p_hdr)
        print(p_sep)
        for pk in (
            "atman_mpass",
            "sap_mass_mean_1pass",
            "attn_1pass",
            "c_attn_1pass",
        ):
            if pk not in p_ref:
                continue
            p = p_ref[pk]
            print(
                f"{pk:<28} | "
                f"{p['prover_latency_ms_per_example']:>8.1f} | "
                f"{p['support_auroc']:>6.3f} | "
                f"{100 * p['answer_fact_top2_recall']:>6.1f}% | "
                f"{100 * p['bridge_fact_top2_recall']:>7.1f}% | "
                f"{100 * p['bridge_fact_c_me_recall']:>7.1f}% | "
                f"{100 * p['dist_beats_supp']:>8.1f}% | "
                f"{100 * p['merlin_2hop_groundedness']:>7.1f}%"
            )
        print(p_sep)

    models = summary.get("models", {})
    m_hdr = (
        f"{'Model Variant':<24} | {'Sec/Step':>8} | {'Unmask':>6} | {'DistDel':>7} | "
        f"{'AnsDelS':>7} | {'BrdgDelS':>8} | {'Comp':>6} | {'Sound':>6} | {'EIF':>5}"
    )
    m_sep = "-" * len(m_hdr)
    print("\n" + m_sep)
    print(m_hdr)
    print(m_sep)
    for k in (
        "base",
        "ma_skip_reject",
        "ma_multihop_unsup",
        "ma_multihop_oracle",
        "ma_sap_1pass",
        "ma_sap_multihop",
        "ma_attn_1pass",
        "ma_attn_multihop",
    ):
        if k not in models:
            continue
        r = models[k]
        sec_s = r.get("sec_per_step", 0.0)
        print(
            f"{k:<24} | "
            f"{sec_s:>7.2f}s | "
            f"{100 * r['unmasked_acc']:>5.1f}% | "
            f"{100 * r['dist_del_acc']:>6.1f}% | "
            f"{100 * r['ans_del_soundness']:>6.1f}% | "
            f"{100 * r['bridge_del_soundness']:>7.1f}% | "
            f"{100 * r['cond_completeness']:>5.1f}% | "
            f"{100 * r['cond_soundness']:>5.1f}% | "
            f"{r['cond_eif']:>5.3f}"
        )
    print(m_sep)


def plot_master_comparison(summary: dict, out_path: Path):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.2))

    p_ref = summary.get("prover_benchmark", {}).get("ma_skip_reject", {})
    models = summary.get("models", {})

    prover_specs = [
        ("atman_mpass", "AtMan\n(M+1 Pass)", "#1f77b4"),
        ("sap_mass_mean_1pass", "SAP Mass-Mean\n(1-Pass)", "#7f7f7f"),
        ("attn_1pass", "Mid-Layer Attn\n(1-Pass)", "#ff7f0e"),
        ("c_attn_1pass", "Prior-Corr. Attn\n(c_attn_1pass)", "#2ca02c"),
    ]
    p_present = [(k, lbl, c) for k, lbl, c in prover_specs if k in p_ref]

    if p_present:
        p1_metrics = [
            ("support_auroc", "Support\nAUROC"),
            ("bridge_fact_c_me_recall", "Bridge in\n$c_{Me}$ Rec."),
            ("merlin_2hop_groundedness", "2-Hop $c_{Me}$\nGroundedness"),
        ]
        x1 = np.arange(len(p1_metrics))
        w1 = 0.19
        for idx_p, (pk, plbl, pcol) in enumerate(p_present):
            vals = [p_ref[pk][mk] for mk, _ in p1_metrics]
            offset = (idx_p - (len(p_present) - 1) / 2.0) * w1
            bars1 = ax1.bar(
                x1 + offset,
                vals,
                width=w1,
                label=plbl.replace("\n", " "),
                color=pcol,
                edgecolor="black",
                linewidth=0.6,
            )
            for bar in bars1:
                h = bar.get_height()
                ax1.annotate(
                    f"{100 * h:.0f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        ax1.set_xticks(x1)
        ax1.set_xticklabels([lbl for _, lbl in p1_metrics], fontsize=9.5)
        ax1.set_ylim(0.0, 1.14)
        ax1.set_ylabel("Score / Recall", fontsize=10.5)
        ax1.legend(frameon=True, fontsize=7.8)
    ax1.set_title(
        "Panel 1: Prover Retrieval & 2-Hop Groundedness",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", alpha=0.3)

    m_specs = [
        ("ma_skip_reject", "Phase 1 M/A\n(AtMan)", "#1f77b4"),
        ("ma_multihop_unsup", "Phase 3B M/A\n(Multihop Unsup)", "#ff7f0e"),
        ("ma_sap_1pass", "Phase 4A M/A\n(1-Pass SAP)", "#7f7f7f"),
        ("ma_attn_1pass", "Phase 4B M/A\n(1-Pass Attn)", "#2ca02c"),
        ("ma_attn_multihop", "Phase 4B M/A\n(Gated 2-Hop Attn)", "#d62728"),
    ]
    m_present = [(k, lbl, c) for k, lbl, c in m_specs if k in models]

    p2_metrics = [
        ("unmasked_acc", "Unmasked\nAcc."),
        ("dist_del_acc", "Dist-Del\nAcc."),
        ("ans_del_soundness", "Ans-Del\nSound."),
        ("bridge_del_soundness", "Bridge-Del\nSound."),
    ]
    x2 = np.arange(len(p2_metrics))
    w2 = 0.16
    for idx_m, (mk, mlbl, mcol) in enumerate(m_present):
        vals = [models[mk][metric_k] for metric_k, _ in p2_metrics]
        offset = (idx_m - (len(m_present) - 1) / 2.0) * w2
        bars2 = ax2.bar(
            x2 + offset,
            vals,
            width=w2,
            label=mlbl.replace("\n", " "),
            color=mcol,
            edgecolor="black",
            linewidth=0.6,
        )
        for bar in bars2:
            h = bar.get_height()
            ax2.annotate(
                f"{100 * h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in p2_metrics], fontsize=9.5)
    ax2.set_ylim(0.0, 1.14)
    ax2.set_ylabel("Accuracy / Soundness", fontsize=10.5)
    ax2.set_title(
        "Panel 2: Multi-Hop Ablation Accuracy & Soundness",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(frameon=True, fontsize=7.5)

    p3_metrics = [
        ("cond_completeness", "Cond.\nCompleteness"),
        ("cond_soundness", "Cond.\nSoundness"),
        ("cond_eif", "Conditional\nEIF"),
    ]
    x3 = np.arange(len(p3_metrics))
    for idx_m, (mk, mlbl, mcol) in enumerate(m_present):
        vals = [models[mk][metric_k] for metric_k, _ in p3_metrics]
        offset = (idx_m - (len(m_present) - 1) / 2.0) * w2
        bars3 = ax3.bar(
            x3 + offset,
            vals,
            width=w2,
            label=mlbl.replace("\n", " "),
            color=mcol,
            edgecolor="black",
            linewidth=0.6,
        )
        for bar in bars3:
            h = bar.get_height()
            ax3.annotate(
                f"{100 * h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in p3_metrics], fontsize=9.5)
    ax3.set_ylim(0.0, 1.14)
    ax3.set_ylabel("Score", fontsize=10.5)
    ax3.set_title(
        "Panel 3: Merlin-Arthur Completeness, Soundness & EIF",
        fontsize=11,
        fontweight="bold",
    )
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(frameon=True, fontsize=7.5)

    fig.suptitle(
        "Phase 4B Master Comparison: Prior-Corrected 1-Pass Attention & Gated Multi-Hop M/A",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase1_hotpot.yaml")
    parser.add_argument(
        "--model_id",
        type=str,
        default="meta-llama/Llama-3.2-1B-Instruct",
    )
    parser.add_argument(
        "--phase1_ma_ckpt",
        type=str,
        default="outputs/checkpoints/llama3.2_1b_ma_skip_reject",
    )
    parser.add_argument(
        "--attn_1pass_ckpt",
        type=str,
        default="outputs/checkpoints/llama3_1b_ma_attn_1pass",
    )
    parser.add_argument(
        "--attn_multihop_ckpt",
        type=str,
        default="outputs/checkpoints/llama3_1b_ma_attn_multihop",
    )
    parser.add_argument(
        "--phase4a_json",
        type=str,
        default="outputs/phase4_sap_1pass.json",
    )
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--val_samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_json",
        type=str,
        default="outputs/phase4b_attn_results.json",
    )
    parser.add_argument(
        "--output_fig",
        type=str,
        default="outputs/figures/phase4b_master_comparison.png",
    )
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    args = parser.parse_args()

    out_json_path = Path(args.output_json)
    out_fig_path = Path(args.output_fig)

    if args.plot_only and out_json_path.exists():
        with open(out_json_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        print_master_tables(summary)
        plot_master_comparison(summary, out_fig_path)
        return

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    val_pool = build_mc_dataset(
        split="validation",
        max_samples=max(350, int(args.val_samples * 2.2)),
        unanswerable_ratio=0.25,
        seed=args.seed,
    )
    rng = random.Random(args.seed)
    eval_items: list[tuple[dict, dict, int]] = []
    for sample in val_pool:
        if not sample["is_answerable"]:
            continue
        roles = sample["sentence_roles"]
        has_ans = any(r == "answer_fact" for r in roles)
        has_bridge = any(r == "bridge_fact" for r in roles)
        dist_indices = [i for i, r in enumerate(roles) if r == "distractor"]
        if has_ans and has_bridge and dist_indices:
            rand_dist = rng.choice(dist_indices)
            eval_items.append(
                (sample, tokenize_mc_sample(sample, tokenizer), rand_dist)
            )
            if len(eval_items) == args.val_samples:
                break

    val_2tuple = [(s, enc) for s, enc, _ in eval_items]
    p1_ckpt = Path(args.phase1_ma_ckpt)

    prover_bench = {}
    models_summary = {}
    p4a_path = Path(args.phase4a_json)
    if p4a_path.exists():
        with open(p4a_path, "r", encoding="utf-8") as f:
            p4a = json.load(f)
        prover_bench = dict(p4a.get("prover_benchmark", {}))
        models_summary = dict(p4a.get("models", {}))

    ref_model = load_eval_model(
        args.model_id,
        p1_ckpt if (p1_ckpt / "adapter_config.json").exists() else None,
    )
    attn_bench = benchmark_attn_variants(
        model=ref_model,
        val_items=val_2tuple,
        mask_ratio_x=float(cfg.get("mask_ratio_x", 0.6)),
        desc="bench|attn_vs_c_attn",
    )
    del ref_model
    gc.collect()
    clear_device_cache("mps")

    if "ma_skip_reject" not in prover_bench:
        prover_bench["ma_skip_reject"] = {}
    prover_bench["ma_skip_reject"]["attn_1pass"] = attn_bench["attn_1pass"]
    prover_bench["ma_skip_reject"]["c_attn_1pass"] = attn_bench["c_attn_1pass"]

    key_a = (
        attn_bench["attn_1pass"]["merlin_2hop_groundedness"],
        attn_bench["attn_1pass"]["support_auroc"],
    )
    key_c = (
        attn_bench["c_attn_1pass"]["merlin_2hop_groundedness"],
        attn_bench["c_attn_1pass"]["support_auroc"],
    )
    winning_prover = "c_attn_1pass" if key_c >= key_a else "attn_1pass"
    print(
        f"Selected winning 1-pass attention prover: {winning_prover} "
        f"(2HopGrnd={max(key_a[0], key_c[0]):.3f}, AUROC={max(key_a[1], key_c[1]):.3f})"
    )

    attn_1pass_ckpt = Path(args.attn_1pass_ckpt)
    attn_multihop_ckpt = Path(args.attn_multihop_ckpt)
    step_times: dict[str, float] = {}

    if not args.eval_only:
        raw_train = build_mc_dataset(
            split="train",
            max_samples=int(cfg.get("max_train_samples", 1000)),
            unanswerable_ratio=0.25,
            seed=args.seed,
        )
        train_ans = [s for s in raw_train if s["is_answerable"]]
        train_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in train_ans]

        for variant, ckpt_dir in [
            ("ma_attn_1pass", attn_1pass_ckpt),
            ("ma_attn_multihop", attn_multihop_ckpt),
        ]:
            if args.skip_completed and (ckpt_dir / "adapter_model.safetensors").exists():
                continue
            sec_s = train_attn_variant(
                model_id=args.model_id,
                lora_cfg=cfg["lora"],
                train_items=train_items,
                prover_type=winning_prover,
                variant=variant,
                save_dir=ckpt_dir,
                init_adapter=p1_ckpt,
                max_steps=args.max_steps,
                lr=args.lr,
                grad_accum_steps=int(cfg["training"].get("grad_accum_steps", 4)),
                mask_ratio_x=float(cfg.get("mask_ratio_x", 0.6)),
                seed=args.seed,
                device=cfg.get("device", "mps"),
            )
            step_times[variant] = sec_s

    for variant, ckpt_dir in [
        ("ma_attn_1pass", attn_1pass_ckpt),
        ("ma_attn_multihop", attn_multihop_ckpt),
    ]:
        if not (ckpt_dir / "adapter_config.json").exists():
            continue
        meta_file = ckpt_dir / "train_meta.json"
        if variant not in step_times and meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as mf:
                step_times[variant] = float(json.load(mf).get("sec_per_step", 0.0))
        model = load_eval_model(args.model_id, ckpt_dir)
        res = evaluate_attn_checkpoint(
            model=model,
            eval_items=eval_items,
            prover_type=winning_prover,
            mask_ratio_x=float(cfg.get("mask_ratio_x", 0.6)),
            desc=f"eval|{variant}",
        )
        res["sec_per_step"] = step_times.get(variant, 0.0)
        models_summary[variant] = res
        del model
        gc.collect()
        clear_device_cache("mps")

    summary = {
        "winning_prover": winning_prover,
        "prover_benchmark": prover_bench,
        "models": models_summary,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_master_tables(summary)
    plot_master_comparison(summary, out_fig_path)


if __name__ == "__main__":
    main()

