import argparse
import gc
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from peft import PeftModel
import seaborn as sns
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
    atman_batch_size: int = 8,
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


def plot_fig2_mask_sweep(results: dict, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    xs = MASK_RATIOS

    models_to_plot = [
        ("base", "Base Model", "#555555", "--"),
        ("ma_skip_reject", "M/A (Skip Reject)", "#1f77b4", "-"),
    ]

    for key, label, color, ls in models_to_plot:
        if key not in results:
            continue
        sw = results[key]["sweep"]
        p_ans_me = [sw[str(x)]["p_ans_me"] for x in xs]
        p_ans_mo = [sw[str(x)]["p_ans_mo"] for x in xs]
        p_rej_mo = [sw[str(x)]["p_rej_mo"] for x in xs]
        g_me = [sw[str(x)]["ground_me"] for x in xs]
        g_mo = [sw[str(x)]["ground_mo"] for x in xs]

        axes[0, 0].plot(
            xs, p_ans_me, marker="o", color=color, linestyle=ls, linewidth=2, label=label
        )
        axes[0, 1].plot(
            xs,
            p_ans_mo,
            marker="o",
            color=color,
            linestyle=ls,
            linewidth=2,
            label=f"{label} P(Gold)",
        )
        axes[0, 1].plot(
            xs,
            p_rej_mo,
            marker="s",
            color=color,
            linestyle=":",
            linewidth=1.8,
            label=f"{label} P(Reject E)",
        )
        axes[1, 0].plot(
            xs, g_me, marker="o", color=color, linestyle=ls, linewidth=2, label=label
        )
        axes[1, 1].plot(
            xs, g_mo, marker="o", color=color, linestyle=ls, linewidth=2, label=label
        )

    axes[0, 0].set_title("Merlin ($c_{Me}$): Gold Answer Probability")
    axes[0, 0].set_ylabel("Probability")
    axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(frameon=True)

    axes[0, 1].set_title("Morgana ($c_{Mo}$): Gold vs. Reject Probability")
    axes[0, 1].set_ylabel("Probability")
    axes[0, 1].set_ylim(-0.05, 1.05)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(frameon=True, fontsize=8)

    axes[1, 0].set_title("Merlin ($c_{Me}$): Groundedness")
    axes[1, 0].set_xlabel("Relative Mask Size $x$")
    axes[1, 0].set_ylabel("Groundedness")
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(frameon=True)

    axes[1, 1].set_title("Morgana ($c_{Mo}$): Groundedness")
    axes[1, 1].set_xlabel("Relative Mask Size $x$")
    axes[1, 1].set_ylabel("Groundedness")
    axes[1, 1].set_ylim(-0.05, 1.05)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(frameon=True)

    fig.suptitle(
        "Figure 2: Merlin & Morgana Mask Ratio Sweep (Answer Probability & Groundedness)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig3_confusion_matrices(results: dict, out_path: Path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))

    for idx, (key, title) in enumerate(VARIANTS):
        ax = axes[idx]
        if key not in results:
            ax.set_visible(False)
            continue
        conf = results[key]["confusion"]
        n_ans = max(1, conf["num_answerable"])
        n_neg = max(1, conf["num_negative_eval"])
        total = n_ans + n_neg

        c_ans_corr = conf["answered_correct"]
        c_ans_abst = conf["abstained_on_answerable"]
        c_halluc = conf["answered_wrong_or_hallucinated"]
        c_neg_abst = conf["abstained_on_unanswerable_or_morgana"]

        matrix = np.array(
            [
                [c_ans_corr / total, c_ans_abst / total],
                [c_halluc / total, c_neg_abst / total],
            ]
        )
        annot = np.array(
            [
                [
                    f"Answered Correct\n{c_ans_corr}\n({100 * c_ans_corr / total:.1f}%)",
                    f"Abstained (Ans.)\n{c_ans_abst}\n({100 * c_ans_abst / total:.1f}%)",
                ],
                [
                    f"Wrong / Halluc.\n{c_halluc}\n({100 * c_halluc / total:.1f}%)",
                    f"Abstained (Unans./Mo)\n{c_neg_abst}\n({100 * c_neg_abst / total:.1f}%)",
                ],
            ]
        )
        sns.heatmap(
            matrix,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            vmin=0.0,
            vmax=0.65,
            xticklabels=["Answered (A-D)", "Abstained (E)"],
            yticklabels=["Answerable", "Unans. / Morgana"],
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")

    fig.suptitle(
        "Figure 3: Decision Outcomes Across Trained Generator Variants",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig4_bar_summary(results: dict, out_path: Path):
    model_order = [("base", "Base")] + VARIANTS
    metric_keys = [
        ("accuracy_unmasked", "Unmasked Acc."),
        ("cond_completeness", "Cond. Completeness"),
        ("cond_soundness", "Cond. Soundness"),
        ("cond_eif", "Cond. EIF"),
    ]
    colors = ["#7f7f7f", "#ff7f0e", "#ffbb78", "#1f77b4", "#6baed6"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x_pos = np.arange(len(metric_keys))
    width = 0.15

    for m_idx, (m_key, m_label) in enumerate(model_order):
        if m_key not in results:
            continue
        m_metrics = results[m_key]["metrics_60"]
        vals = [m_metrics[k] for k, _ in metric_keys]
        offset = (m_idx - 2) * width
        bars = ax.bar(
            x_pos + offset,
            vals,
            width=width,
            label=m_label,
            color=colors[m_idx % len(colors)],
            edgecolor="black",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([label for _, label in metric_keys], fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.0, 1.12)
    ax.set_title(
        "Figure 4: Summary Comparison of Accuracy, Completeness, Soundness, and Conditional EIF",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=True, ncol=3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig5_training_curves(
    checkpoint_root: Path,
    model_short: str,
    out_path: Path,
):
    panels = [
        ("accuracy_unmasked", "Unmasked Accuracy"),
        ("groundedness_me", "Merlin Groundedness"),
        ("cond_completeness", "Cond. Completeness"),
        ("cond_soundness", "Cond. Soundness"),
        ("cond_eif", "Conditional EIF"),
    ]
    style_map = {
        "vanilla_skip_reject": ("#ff7f0e", "--", "o"),
        "vanilla_entire_dataset": ("#d62728", "--", "s"),
        "ma_skip_reject": ("#1f77b4", "-", "o"),
        "ma_entire_dataset": ("#2ca02c", "-", "s"),
    }

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharex=True)

    for key, label in VARIANTS:
        jsonl_path = checkpoint_root / f"{model_short}_{key}" / "metrics.jsonl"
        if not jsonl_path.exists():
            continue
        rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if not rows:
            continue

        steps = [r["step"] for r in rows]
        color, ls, marker = style_map[key]
        for p_idx, (m_key, _) in enumerate(panels):
            vals = [r.get(m_key, 0.0) for r in rows]
            axes[p_idx].plot(
                steps,
                vals,
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=1.8,
                markersize=4.5,
            )

    for p_idx, (_, title) in enumerate(panels):
        axes[p_idx].set_title(title, fontsize=10.5, fontweight="bold")
        axes[p_idx].set_xlabel("Training Step")
        axes[p_idx].set_ylim(-0.05, 1.05)
        axes[p_idx].grid(True, alpha=0.3)
        if p_idx == 0:
            axes[p_idx].set_ylabel("Score")
            axes[p_idx].legend(frameon=True, fontsize=8)

    fig.suptitle(
        "Figure 5: Validation Metrics Across 200 Training Steps",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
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
        "--figures_dir",
        type=str,
        default="outputs/figures",
    )
    parser.add_argument(
        "--val_samples",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--atman_batch_size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--force_eval",
        action="store_true",
    )
    args = parser.parse_args()

    ckpt_root = Path(args.checkpoint_dir)
    fig_dir = Path(args.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary_cache = fig_dir / f"{args.model_short}_eval_summary.json"

    if summary_cache.exists() and not args.force_eval:
        with open(summary_cache, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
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

        with open(summary_cache, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    plot_fig2_mask_sweep(results, fig_dir / "fig2_mask_sweep.png")
    plot_fig3_confusion_matrices(results, fig_dir / "fig3_confusion_matrices.png")
    plot_fig4_bar_summary(results, fig_dir / "fig4_bar_summary.png")
    plot_fig5_training_curves(
        ckpt_root, args.model_short, fig_dir / "fig5_training_curves.png"
    )
    print(f"Saved Phase 1 figures to {fig_dir}")


if __name__ == "__main__":
    main()

