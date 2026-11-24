import argparse
import gc
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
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
ROLE_LABELS = {
    "answer_fact": "Answer Fact",
    "bridge_fact": "Bridge Fact",
    "distractor": "Distractor",
}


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

    for idx, (sample, encoded) in enumerate(tqdm(ans_items, desc=desc, dynamic_ncols=True)):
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
        supp_indices = [i for i, r in enumerate(roles) if r in ("answer_fact", "bridge_fact")]
        dist_indices = [i for i, r in enumerate(roles) if r == "distractor"]

        all_supp_in_mo = bool(supp_indices) and all(i in mo_kept for i in supp_indices)
        any_ans_in_mo = any(i in mo_kept for i in ans_indices)
        any_bridge_masked = any(i not in mo_kept for i in bridge_indices) or any(
            i not in mo_kept for i in supp_indices
        )

        true_2hop = 1 if all_supp_in_mo else 0
        answer_only = 1 if (not true_2hop and any_ans_in_mo and any_bridge_masked) else 0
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


def plot_phase2a_audit(audit_data: dict, out_path: Path):
    model_Specs = [
        ("base", "Base Model\n(Llama-3.2-1B)"),
        ("ma_skip_reject", "M/A Trained\n(ma_skip_reject)"),
    ]
    present = [(k, lbl) for k, lbl in model_Specs if k in audit_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    x_pos = np.arange(len(present))
    bar_width = 0.48

    fully_masked_vals = [
        audit_data[k]["fully_masked_support_rate"] for k, _ in present
    ]
    bridge_masked_vals = [
        audit_data[k]["answer_only_leakage_rate"] for k, _ in present
    ]
    true_leak_vals = [
        audit_data[k]["true_2hop_leakage_rate"] for k, _ in present
    ]

    b1 = ax1.bar(
        x_pos,
        fully_masked_vals,
        width=bar_width,
        label="Fully Masked Support",
        color="#2ca02c",
        edgecolor="black",
        linewidth=0.7,
    )
    b2 = ax1.bar(
        x_pos,
        bridge_masked_vals,
        width=bar_width,
        bottom=fully_masked_vals,
        label="Bridge Masked Only (Answer-Only Leakage)",
        color="#ffbb78",
        edgecolor="black",
        linewidth=0.7,
    )
    bottom_2 = [a + b for a, b in zip(fully_masked_vals, bridge_masked_vals)]
    b3 = ax1.bar(
        x_pos,
        true_leak_vals,
        width=bar_width,
        bottom=bottom_2,
        label="True 2-Hop Leakage",
        color="#d62728",
        edgecolor="black",
        linewidth=0.7,
    )

    for bars, bottoms in [
        (b1, [0.0] * len(present)),
        (b2, fully_masked_vals),
        (b3, bottom_2),
    ]:
        for bar, bot in zip(bars, bottoms):
            h = bar.get_height()
            if h >= 0.04:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bot + h / 2.0,
                    f"{100.0 * h:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="black",
                )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=10.5)
    ax1.set_ylabel("Fraction of Answerable Queries", fontsize=11)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_title(
        "Panel 1: Decomposition of Morgana ($c_{Mo}$) Masking Outcomes ($x=0.6$)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    cat_positions = np.arange(len(ROLE_CATEGORIES))
    offsets = [-0.18, 0.18] if len(present) == 2 else [0.0]
    model_colors = {"base": "#7f7f7f", "ma_skip_reject": "#1f77b4"}

    for m_idx, (m_key, _) in enumerate(present):
        pooled = audit_data[m_key]["pooled_scores_by_category"]
        data_series = [pooled[c] for c in ROLE_CATEGORIES]
        pos = cat_positions + offsets[m_idx]
        bp = ax2.boxplot(
            data_series,
            positions=pos,
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.5},
        )
        fill_color = model_colors.get(m_key, "#1f77b4")
        for patch in bp["boxes"]:
            patch.set_facecolor(fill_color)
            patch.set_alpha(0.8)
            patch.set_edgecolor("black")

    ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax2.set_xticks(cat_positions)
    ax2.set_xticklabels([ROLE_LABELS[c] for c in ROLE_CATEGORIES], fontsize=10.5)
    ax2.set_ylabel("AtMan Sentence Score $\\Delta P(a_{true})$", fontsize=11)
    ax2.set_title(
        "Panel 2: AtMan Score Distribution by Sentence Role",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", alpha=0.3)

    legend_handles = [
        Patch(
            facecolor=model_colors.get(k, "#1f77b4"),
            edgecolor="black",
            alpha=0.8,
            label=lbl.replace("\n", " "),
        )
        for k, lbl in present
    ]
    ax2.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=9)

    fig.suptitle(
        "Phase 2A Diagnostic: Where Sentence-Level AtMan Fails on Multi-Hop HotpotQA",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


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
    parser.add_argument(
        "--num_samples",
        type=int,
        default=150,
    )
    parser.add_argument(
        "--mask_ratio_x",
        type=float,
        default=0.6,
    )
    parser.add_argument(
        "--atman_batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="outputs/phase2a_audit.json",
    )
    parser.add_argument(
        "--output_fig",
        type=str,
        default="outputs/figures/phase2a_atman_audit.png",
    )
    parser.add_argument(
        "--plot_only",
        action="store_true",
    )
    args = parser.parse_args()

    out_json_path = Path(args.output_json)
    out_fig_path = Path(args.output_fig)

    if args.plot_only and out_json_path.exists():
        with open(out_json_path, "r", encoding="utf-8") as f:
            audit_data = json.load(f)
    else:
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
            f"dist_beats_supp={res['distractor_beats_support_rate']:.3f} "
            f"means={res['mean_atman_score_by_category']}"
        )

    plot_phase2a_audit(audit_data, out_fig_path)


if __name__ == "__main__":
    main()

