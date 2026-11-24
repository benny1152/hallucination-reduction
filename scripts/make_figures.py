import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "base": "#7F8C8D",
    "vanilla_skip": "#B0BEC5",
    "vanilla_full": "#8D99AE",
    "ma_atman": "#3465A4",
    "ma_atman_full": "#6BAED6",
    "multihop_unsup": "#D95F02",
    "multihop_oracle": "#E6AB02",
    "sap_1pass": "#7570B3",
    "sap_multihop": "#9E9AC8",
    "attn_1pass": "#1B9E77",
    "c_attn_1pass": "#66A61E",
    "attn_multihop": "#0F766E",
}


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def style_axis(ax, x_grid: bool = False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.25, zorder=0)
    if x_grid:
        ax.xaxis.grid(True, linestyle="--", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)


def annotate_bars(ax, bars, fmt: str = "{:.2f}", fontsize: float = 8.0):
    for bar in bars:
        height = bar.get_height()
        va = "bottom" if height >= 0 else "top"
        y_offset = 3 if height >= 0 else -10
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=fontsize,
        )


def plot_fig1_replication_and_shortcut(
    rep_data: dict,
    mh_data: dict,
    out_path: Path,
):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    style_axis(ax1)
    style_axis(ax2)

    series_a = [
        ("base", "Base Model", PALETTE["base"]),
        ("vanilla_skip_reject", "Vanilla SFT (Skip Reject)", PALETTE["vanilla_skip"]),
        ("vanilla_entire_dataset", "Vanilla SFT (Full Data)", PALETTE["vanilla_full"]),
        ("ma_skip_reject", "M/A (AtMan, Skip Reject)", PALETTE["ma_atman"]),
        ("ma_entire_dataset", "M/A (AtMan, Full Data)", PALETTE["ma_atman_full"]),
    ]
    metrics_a = [
        ("accuracy_unmasked", "Unmasked\nAccuracy"),
        ("cond_completeness", "Completeness\n($c_{\\mathrm{Me}}$)"),
        ("cond_soundness", "Soundness\n($c_{\\mathrm{Mo}}$)"),
        ("cond_eif", "$\\mathrm{EIF}_{\\mathrm{cond}}$"),
    ]

    x_a = np.arange(len(metrics_a))
    width_a = 0.155
    for idx, (key, label, color) in enumerate(series_a):
        if key not in rep_data:
            continue
        m60 = rep_data[key]["metrics_60"]
        vals = [m60[mk] for mk, _ in metrics_a]
        offset = (idx - (len(series_a) - 1) / 2.0) * width_a
        bars = ax1.bar(
            x_a + offset,
            vals,
            width=width_a,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )
        annotate_bars(ax1, bars, fmt="{:.2f}", fontsize=7.3)

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([lbl for _, lbl in metrics_a])
    ax1.set_ylabel("Score")
    ax1.set_ylim(0.0, 1.15)
    ax1.set_title("(a) Merlin–Arthur Generator Replication")
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.4)

    mh_models = mh_data.get("multihop_models", {})
    series_b = [
        ("base", "Base Model", PALETTE["base"]),
        ("ma_skip_reject", "M/A (AtMan)", PALETTE["ma_atman"]),
    ]
    metrics_b = [
        ("cond_soundness", "Standard Morgana\nSoundness ($c_{\\mathrm{Mo}}$)"),
        ("ans_del_soundness", "Answer-Deletion\nSoundness"),
        ("bridge_del_soundness", "Bridge-Deletion\nSoundness"),
    ]

    x_b = np.arange(len(metrics_b))
    width_b = 0.30
    ma_bridge_bar = None
    for idx, (key, label, color) in enumerate(series_b):
        if key not in mh_models:
            continue
        vals = [mh_models[key][mk] for mk, _ in metrics_b]
        offset = (idx - 0.5) * width_b
        bars = ax2.bar(
            x_b + offset,
            vals,
            width=width_b,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )
        annotate_bars(ax2, bars, fmt="{:.2f}", fontsize=8.5)
        if key == "ma_skip_reject":
            ma_bridge_bar = bars[-1]

    if ma_bridge_bar is not None:
        bx = ma_bridge_bar.get_x() + ma_bridge_bar.get_width() / 2.0
        by = ma_bridge_bar.get_height()
        ax2.annotate(
            "1-Hop Shortcut\n(3.3% Refusal)",
            xy=(bx, by + 0.05),
            xytext=(bx + 0.02, 0.28),
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#B03A2E",
            arrowprops={
                "arrowstyle": "->",
                "color": "#B03A2E",
                "lw": 1.2,
            },
        )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lbl for _, lbl in metrics_b])
    ax2.set_ylabel("Refusal Rate (Soundness)")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_title("(b) 1-Hop Shortcutting Under Surgical Deletion")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_multihop_fix(mh_data: dict, out_path: Path):
    mh_models = mh_data.get("multihop_models", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    style_axis(ax1)
    style_axis(ax2)

    series = [
        ("base", "Base Model", PALETTE["base"]),
        ("ma_skip_reject", "M/A (AtMan)", PALETTE["ma_atman"]),
        ("ma_multihop_unsup", "M/A + Partial-Proof (Unsup.)", PALETTE["multihop_unsup"]),
        ("ma_multihop_oracle", "M/A + Bridge-Mask (Oracle)", PALETTE["multihop_oracle"]),
    ]

    metrics_a = [
        ("unmasked_acc", "Unmasked\nAccuracy"),
        ("dist_del_acc", "Distractor-Del.\nAccuracy"),
        ("ans_del_soundness", "Answer-Del.\nSoundness"),
        ("bridge_del_soundness", "Bridge-Del.\nSoundness"),
    ]
    x_a = np.arange(len(metrics_a))
    width = 0.18

    for idx, (key, label, color) in enumerate(series):
        if key not in mh_models:
            continue
        vals = [mh_models[key][mk] for mk, _ in metrics_a]
        offset = (idx - 1.5) * width
        bars = ax1.bar(
            x_a + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )
        annotate_bars(ax1, bars, fmt="{:.2f}", fontsize=7.6)

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([lbl for _, lbl in metrics_a])
    ax1.set_ylabel("Accuracy / Soundness")
    ax1.set_ylim(0.0, 1.15)
    ax1.set_title("(a) Accuracy vs. Multi-Hop Deletion Soundness")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.6)

    roles = [
        ("answer_fact", "Answer Fact"),
        ("bridge_fact", "Bridge Fact"),
        ("distractor", "Distractor"),
    ]
    x_b = np.arange(len(roles))

    for idx, (key, label, color) in enumerate(series):
        if key not in mh_models:
            continue
        scores = mh_models[key]["mean_atman_scores"]
        vals = [scores[rk] for rk, _ in roles]
        offset = (idx - 1.5) * width
        bars = ax2.bar(
            x_b + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )
        annotate_bars(ax2, bars, fmt="{:+.3f}", fontsize=7.4)

    ax2.axhline(0.0, color="#444444", linewidth=0.8, zorder=2)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lbl for _, lbl in roles])
    ax2.set_ylabel("Mean Attribution $\\Delta P(a_{\\mathrm{true}})$")
    ax2.set_ylim(-0.04, 0.44)
    ax2.set_title("(b) Sentence-Role Attribution Shift")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.6)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_prover_benchmark(pb_data: dict, out_path: Path):
    bench = pb_data.get("prover_benchmark", {}).get("ma_skip_reject", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    style_axis(ax1)
    style_axis(ax2, x_grid=True)

    provers = [
        ("atman_mpass", "(M+1)-Pass AtMan", PALETTE["ma_atman"], "o"),
        ("sap_mass_mean_1pass", "1-Pass Mass-Mean (SAP)", PALETTE["sap_1pass"], "s"),
        ("attn_1pass", "1-Pass Attention", PALETTE["attn_1pass"], "D"),
        ("c_attn_1pass", "1-Pass Contrastive Attn", PALETTE["c_attn_1pass"], "^"),
    ]

    metrics_a = [
        ("support_auroc", "Supporting-Fact\nAUROC"),
        ("bridge_fact_c_me_recall", "Bridge Recall\nin $c_{\\mathrm{Me}}$"),
        ("merlin_2hop_groundedness", "2-Hop $c_{\\mathrm{Me}}$\nGroundedness"),
    ]
    x_a = np.arange(len(metrics_a))
    width = 0.185

    for idx, (pkey, label, color, _) in enumerate(provers):
        if pkey not in bench:
            continue
        vals = [bench[pkey][mk] for mk, _ in metrics_a]
        offset = (idx - 1.5) * width
        bars = ax1.bar(
            x_a + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )
        annotate_bars(ax1, bars, fmt="{:.2f}", fontsize=7.8)

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([lbl for _, lbl in metrics_a])
    ax1.set_ylabel("Score / Recall")
    ax1.set_ylim(0.0, 1.18)
    ax1.set_title("(a) Supporting-Fact Retrieval & 2-Hop Groundedness")
    ax1.legend(frameon=False, ncol=2, loc="upper left", fontsize=8.3)

    label_offsets = {
        "atman_mpass": (-18, 10, "right"),
        "sap_mass_mean_1pass": (10, 8, "left"),
        "attn_1pass": (12, -4, "left"),
        "c_attn_1pass": (12, -8, "left"),
    }

    lats_all = []
    errs_all = []
    for pkey, label, color, marker in provers:
        if pkey not in bench:
            continue
        lat = bench[pkey]["prover_latency_ms_per_example"]
        err = 100.0 * bench[pkey]["dist_beats_supp"]
        lats_all.append(lat)
        errs_all.append(err)

        ax2.scatter(
            [lat],
            [err],
            s=115,
            color=color,
            marker=marker,
            edgecolors="#222222",
            linewidths=0.9,
            zorder=4,
            label=label,
        )
        dx, dy, ha = label_offsets.get(pkey, (8, 6, "left"))
        ax2.annotate(
            f"{label}\n({lat:.0f} ms, {err:.1f}%)",
            xy=(lat, err),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.6,
        )

    if lats_all and errs_all:
        ax2.set_xlim(0.0, max(lats_all) * 1.18)
        ax2.set_ylim(max(0.0, min(errs_all) - 8.0), max(errs_all) + 10.0)

    ax2.annotate(
        "Faster & Lower Error",
        xy=(160, 22),
        xytext=(580, 22),
        ha="center",
        va="center",
        fontsize=8.8,
        color="#1B9E77",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1B9E77", "lw": 1.3},
    )
    ax2.set_xlabel("Prover Latency (ms / example)")
    ax2.set_ylabel("Distractor > Support Ranking Error (%)")
    ax2.set_title("(b) Prover Latency vs. Ranking Error")

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_pareto_master(pb_data: dict, out_path: Path):
    models = pb_data.get("models", {})
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.0), gridspec_kw={"width_ratios": [1.05, 1.3]}
    )
    style_axis(ax1, x_grid=True)
    style_axis(ax2)

    trained_variants = [
        ("ma_skip_reject", "M/A (AtMan)", PALETTE["ma_atman"], "o", (-14, 2, "right")),
        (
            "ma_multihop_unsup",
            "M/A + Partial-Proof (Unsup.)",
            PALETTE["multihop_unsup"],
            "^",
            (-12, -24, "right"),
        ),
        (
            "ma_multihop_oracle",
            "M/A + Bridge-Mask (Oracle)",
            PALETTE["multihop_oracle"],
            "v",
            (-12, 26, "right"),
        ),
        (
            "ma_sap_1pass",
            "M/A (1-Pass Mass-Mean)",
            PALETTE["sap_1pass"],
            "s",
            (10, 6, "left"),
        ),
        (
            "ma_sap_multihop",
            "M/A + 2-Hop (Mass-Mean)",
            PALETTE["sap_multihop"],
            "P",
            (10, -8, "left"),
        ),
        (
            "ma_attn_1pass",
            "M/A (1-Pass Attention)",
            PALETTE["attn_1pass"],
            "D",
            (10, 10, "left"),
        ),
        (
            "ma_attn_multihop",
            "M/A + Gated 2-Hop (Attn)",
            PALETTE["attn_multihop"],
            "*",
            (10, -14, "left"),
        ),
    ]

    pts = []
    for key, label, color, marker, (dx, dy, ha) in trained_variants:
        if key not in models:
            continue
        sec_s = models[key]["sec_per_step"]
        eif_v = models[key]["cond_eif"]
        pts.append((sec_s, eif_v))
        m_size = 150 if marker == "*" else 105
        ax1.scatter(
            [sec_s],
            [eif_v],
            s=m_size,
            color=color,
            marker=marker,
            edgecolors="#222222",
            linewidths=0.85,
            zorder=4,
            label=label,
        )
        ax1.annotate(
            f"{label}\n({sec_s:.1f}s, {eif_v:.2f})",
            xy=(sec_s, eif_v),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            arrowprops=(
                {"arrowstyle": "-", "color": "#888888", "lw": 0.6}
                if abs(dy) >= 20
                else None
            ),
        )

    if pts:
        pts_sorted = sorted(pts, key=lambda p: p[0])
        pareto_x = []
        pareto_y = []
        best_y = -1.0
        for px, py in pts_sorted:
            if py > best_y:
                pareto_x.append(px)
                pareto_y.append(py)
                best_y = py
        if len(pareto_x) >= 1:
            pareto_x.append(max(p[0] for p in pts) + 0.8)
            pareto_y.append(pareto_y[-1])
            ax1.step(
                pareto_x,
                pareto_y,
                where="post",
                linestyle="--",
                color="#1B9E77",
                linewidth=1.3,
                alpha=0.75,
                zorder=2,
                label="Pareto Frontier",
            )

    ax1.set_xlim(8.5, 17.5)
    ax1.set_ylim(0.22, 0.72)
    ax1.set_xlabel("Training Step Time (s / step)")
    ax1.set_ylabel("$\\mathrm{EIF}_{\\mathrm{cond}}$")
    ax1.set_title("(a) Training Speed vs. $\\mathrm{EIF}_{\\mathrm{cond}}$ Frontier")

    bar_variants = [
        ("base", "Base Model", PALETTE["base"]),
        ("ma_skip_reject", "M/A (AtMan)", PALETTE["ma_atman"]),
        ("ma_multihop_unsup", "M/A + Partial-Proof (Unsup.)", PALETTE["multihop_unsup"]),
        ("ma_sap_1pass", "M/A (1-Pass Mass-Mean)", PALETTE["sap_1pass"]),
        ("ma_attn_1pass", "M/A (1-Pass Attention)", PALETTE["attn_1pass"]),
        ("ma_attn_multihop", "M/A + Gated 2-Hop (Attn)", PALETTE["attn_multihop"]),
    ]
    metrics_b = [
        ("unmasked_acc", "Unmasked\nAccuracy"),
        ("bridge_del_soundness", "Bridge-Deletion\nSoundness"),
        ("cond_eif", "$\\mathrm{EIF}_{\\mathrm{cond}}$"),
    ]
    x_b = np.arange(len(metrics_b))
    width_b = 0.13

    for idx, (key, label, color) in enumerate(bar_variants):
        if key not in models:
            continue
        vals = [models[key][mk] for mk, _ in metrics_b]
        offset = (idx - (len(bar_variants) - 1) / 2.0) * width_b
        bars = ax2.bar(
            x_b + offset,
            vals,
            width=width_b,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )
        annotate_bars(ax2, bars, fmt="{:.2f}", fontsize=7.2)

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lbl for _, lbl in metrics_b])
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_title("(b) Accuracy, Multi-Hop Soundness & $\\mathrm{EIF}_{\\mathrm{cond}}$")
    ax2.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.1)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--figures_dir", type=str, default="assets/figures")
    args = parser.parse_args()

    configure_matplotlib()
    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(res_dir / "replication_metrics.json", "r", encoding="utf-8") as f:
        rep_data = json.load(f)
    with open(res_dir / "shortcut_and_multihop.json", "r", encoding="utf-8") as f:
        mh_data = json.load(f)
    with open(res_dir / "prover_benchmark_and_1pass.json", "r", encoding="utf-8") as f:
        pb_data = json.load(f)

    plot_fig1_replication_and_shortcut(
        rep_data,
        mh_data,
        fig_dir / "fig1_replication_and_shortcut.png",
    )
    plot_fig2_multihop_fix(
        mh_data,
        fig_dir / "fig2_multihop_fix.png",
    )
    plot_fig3_prover_benchmark(
        pb_data,
        fig_dir / "fig3_prover_benchmark.png",
    )
    plot_fig4_pareto_master(
        pb_data,
        fig_dir / "fig4_pareto_master.png",
    )
    print(f"Generated 4 publication figures in {fig_dir}")


if __name__ == "__main__":
    main()
