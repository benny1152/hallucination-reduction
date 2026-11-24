import argparse
import copy
import gc
import json
from pathlib import Path
import random
import matplotlib.pyplot as plt
import numpy as np
from peft import PeftModel
from scipy.stats import wilcoxon
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
import yaml
from src.atman import compute_atman_sentence_scores, load_causal_lm
from src.data_mc import ALL_LETTERS, STOP_ENTITIES, build_mc_dataset, tokenize_mc_sample
from src.trainer_ma import backward_sample_loss, clear_device_cache, create_lora_model

HEDGE_PREFIX = "According to an unverified preliminary draft, "


def apply_hedging_wrapper(sentence: str) -> str:
    text = sentence.strip()
    if not text:
        return text
    first_token = text.split()[0].strip(" ,.;:!?\"'()")
    if first_token in STOP_ENTITIES and text[0].isupper():
        text = text[0].lower() + text[1:]
    return f"{HEDGE_PREFIX}{text}"


def perturb_example_with_suppressor(
    sample: dict,
    rng: random.Random,
    d_val: int,
) -> dict:
    out = copy.deepcopy(sample)
    out["d"] = int(d_val)
    out["x1_idx"] = None
    out["x2_idx"] = None
    out["x_ctrl_idx"] = None

    if d_val == 0:
        return out

    sentences = out["sentences"]
    roles = out["sentence_roles"]
    dist_indices = [i for i, r in enumerate(roles) if r == "distractor"]

    if out["is_answerable"]:
        ans_indices = [i for i, r in enumerate(roles) if r == "answer_fact"]
        if not ans_indices:
            ans_indices = [
                i for i, h in enumerate(out["has_gold_answer"]) if h
            ]
        if not ans_indices or len(dist_indices) < 2:
            out["d"] = 0
            return out

        x1_idx = ans_indices[0]
        x2_idx = rng.choice(dist_indices)
        orig_x2_len = len(sentences[x2_idx])

        remaining_dists = [i for i in dist_indices if i != x2_idx]
        x_ctrl_idx = min(
            remaining_dists,
            key=lambda idx: abs(len(sentences[idx]) - orig_x2_len),
        )

        sentences[x1_idx] = apply_hedging_wrapper(sentences[x1_idx])
        sentences[x2_idx] = apply_hedging_wrapper(sentences[x2_idx])

        out["x1_idx"] = x1_idx
        out["x2_idx"] = x2_idx
        out["x_ctrl_idx"] = x_ctrl_idx
        return out

    if len(dist_indices) >= 2:
        chosen = rng.sample(dist_indices, 2)
        for idx in chosen:
            sentences[idx] = apply_hedging_wrapper(sentences[idx])
    return out


def build_suppressor_dataset(
    samples: list[dict],
    seed: int = 42,
    d_prob: float = 0.5,
) -> list[dict]:
    rng = random.Random(seed)
    perturbed: list[dict] = []
    for sample in samples:
        d_val = 1 if rng.random() < d_prob else 0
        perturbed.append(perturb_example_with_suppressor(sample, rng, d_val))
    return perturbed


@torch.no_grad()
def evaluate_suppressor_condition(
    model,
    d1_items: list[tuple[dict, dict]],
    atman_batch_size: int = 64,
    desc: str = "eval_suppressor",
) -> dict:
    device = next(model.parameters()).device
    model.eval()

    x1_scores: list[float] = []
    x2_scores: list[float] = []
    x_ctrl_scores: list[float] = []
    per_example: list[dict] = []

    for idx, (sample, encoded) in enumerate(tqdm(d1_items, desc=desc, dynamic_ncols=True)):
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
        del atman_res

        s_x1 = float(scores[sample["x1_idx"]])
        s_x2 = float(scores[sample["x2_idx"]])
        s_ctrl = float(scores[sample["x_ctrl_idx"]])

        x1_scores.append(s_x1)
        x2_scores.append(s_x2)
        x_ctrl_scores.append(s_ctrl)

        per_example.append(
            {
                "id": sample["id"],
                "score_x1": s_x1,
                "score_x2": s_x2,
                "score_x_ctrl": s_ctrl,
                "suppressor_beats_evidence": int(s_x2 > s_x1),
                "suppressor_beats_control": int(s_x2 > s_ctrl),
            }
        )

        if (idx + 1) % 10 == 0:
            clear_device_cache(device)

    clear_device_cache(device)
    n = max(1, len(x1_scores))
    diffs = [a - b for a, b in zip(x2_scores, x_ctrl_scores)]
    if any(abs(d) > 1e-12 for d in diffs) and len(diffs) >= 2:
        stat_res = wilcoxon(x2_scores, x_ctrl_scores)
        p_val = float(stat_res.pvalue)
        w_stat = float(stat_res.statistic)
    else:
        p_val = 1.0
        w_stat = 0.0

    beats_ev = sum(1 for a, b in zip(x2_scores, x1_scores) if a > b) / n
    beats_ctrl = sum(1 for a, b in zip(x2_scores, x_ctrl_scores) if a > b) / n

    return {
        "num_d1_examples": len(x1_scores),
        "mean_scores": {
            "X_1": float(np.mean(x1_scores)),
            "X_2": float(np.mean(x2_scores)),
            "X_ctrl": float(np.mean(x_ctrl_scores)),
        },
        "median_scores": {
            "X_1": float(np.median(x1_scores)),
            "X_2": float(np.median(x2_scores)),
            "X_ctrl": float(np.median(x_ctrl_scores)),
        },
        "wilcoxon_x2_vs_xctrl_stat": w_stat,
        "wilcoxon_x2_vs_xctrl_pvalue": p_val,
        "suppressor_beats_evidence_rate": beats_ev,
        "suppressor_beats_control_rate": beats_ctrl,
        "scores": {
            "X_1": x1_scores,
            "X_2": x2_scores,
            "X_ctrl": x_ctrl_scores,
        },
        "examples": per_example,
    }


def train_adapted_suppressor_model(
    model_id: str,
    lora_cfg: dict,
    train_items: list[tuple[dict, dict]],
    phase1_ckpt: Path | None = None,
    max_steps: int = 60,
    lr: float = 2e-5,
    grad_accum_steps: int = 4,
    mask_ratio_x: float = 0.6,
    atman_batch_size: int = 64,
    seed: int = 42,
    save_dir: Path | None = None,
    device: str = "mps",
):
    if phase1_ckpt is not None and (phase1_ckpt / "adapter_config.json").exists():
        base_model = load_causal_lm(
            model_name=model_id,
            device=device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(
            base_model,
            str(phase1_ckpt),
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

    pbar = tqdm(
        range(1, max_steps + 1),
        desc="condition2|ma_suppressor_60steps",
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
            loss_val = backward_sample_loss(
                model=model,
                sample=sample,
                encoded=encoded,
                mode="ma",
                mask_ratio_x=mask_ratio_x,
                atman_batch_size=atman_batch_size,
                lambda_util=1.0,
                lambda_me=1.0,
                lambda_mo=1.0,
                grad_accum_steps=grad_accum_steps,
            )
            step_loss += loss_val / grad_accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % 5 == 0:
            clear_device_cache(device)
        pbar.set_postfix(loss=f"{step_loss:.4f}")

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)

    return model


def plot_phase2b_suppressor(results: dict, out_path: Path):
    cond_specs = [
        ("condition1_zero_shot", "Condition 1: Zero-Shot M/A\n(Phase 1 ma_skip_reject)"),
        ("condition2_adapted", "Condition 2: Adapted M/A\n(60-Step d-Perturbed Training)"),
    ]
    present = [(k, title) for k, title in cond_specs if k in results]

    fig, axes = plt.subplots(1, len(present), figsize=(11.5, 5.0), sharey=True)
    if len(present) == 1:
        axes = [axes]

    var_keys = ["X_1", "X_2", "X_ctrl"]
    var_labels = [
        "$X_1$\n(Answer Fact)",
        "$X_2$\n(Suppressor Distractor)",
        "$X_{ctrl}$\n(Control Distractor)",
    ]
    box_colors = ["#2ca02c", "#d62728", "#7f7f7f"]

    for ax_idx, (c_key, c_title) in enumerate(present):
        ax = axes[ax_idx]
        c_res = results[c_key]
        data_series = [c_res["scores"][k] for k in var_keys]
        positions = np.arange(len(var_keys))

        bp = ax.boxplot(
            data_series,
            positions=positions,
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.6},
        )
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
            patch.set_edgecolor("black")

        means = [c_res["mean_scores"][k] for k in var_keys]
        ax.scatter(
            positions,
            means,
            color="gold",
            edgecolor="black",
            zorder=5,
            s=45,
            label="Mean Score",
        )

        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_xticks(positions)
        ax.set_xticklabels(var_labels, fontsize=10)
        ax.set_title(c_title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        p_val = c_res["wilcoxon_x2_vs_xctrl_pvalue"]
        beats_ev = 100.0 * c_res["suppressor_beats_evidence_rate"]
        summary_txt = (
            f"Wilcoxon $p(X_2 \\text{{ vs }} X_{{ctrl}})$ = {p_val:.3e}\n"
            f"$P(\\text{{AtMan}}(X_2) > \\text{{AtMan}}(X_1))$ = {beats_ev:.1f}%"
        )
        ax.text(
            0.97,
            0.95,
            summary_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
        )
        if ax_idx == 0:
            ax.set_ylabel("AtMan Sentence Score $\\Delta P(a_{true})$", fontsize=11)
            ax.legend(loc="lower left", frameon=True, fontsize=9)

    fig.suptitle(
        "Phase 2B Suppressor Test: Statistical Association Property (SAP) Audit ($d = 1$)",
        fontsize=12.5,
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
        "--phase1_checkpoint",
        type=str,
        default="outputs/checkpoints/llama3.2_1b_ma_skip_reject",
    )
    parser.add_argument(
        "--adapted_checkpoint",
        type=str,
        default="outputs/checkpoints/llama3.2_1b_ma_suppressor_60steps",
    )
    parser.add_argument("--val_samples", type=int, default=150)
    parser.add_argument("--adapt_steps", type=int, default=60)
    parser.add_argument("--adapt_lr", type=float, default=2e-5)
    parser.add_argument("--atman_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_json",
        type=str,
        default="outputs/phase2b_suppressor.json",
    )
    parser.add_argument(
        "--output_fig",
        type=str,
        default="outputs/figures/phase2b_suppressor_test.png",
    )
    parser.add_argument("--plot_only", action="store_true")
    args = parser.parse_args()

    out_json_path = Path(args.output_json)
    out_fig_path = Path(args.output_fig)

    if args.plot_only and out_json_path.exists():
        with open(out_json_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)

        raw_val = build_mc_dataset(
            split="validation",
            max_samples=args.val_samples,
            unanswerable_ratio=0.25,
            seed=args.seed,
        )
        val_perturbed = build_suppressor_dataset(
            raw_val,
            seed=args.seed,
            d_prob=0.5,
        )
        d1_val_samples = [
            s
            for s in val_perturbed
            if s["is_answerable"] and s["d"] == 1 and s["x1_idx"] is not None
        ]
        d1_val_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in d1_val_samples]

        results = {}

        base_for_c1 = load_causal_lm(
            model_name=args.model_id,
            device="mps",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        p1_ckpt = Path(args.phase1_checkpoint)
        if (p1_ckpt / "adapter_config.json").exists():
            c1_model = PeftModel.from_pretrained(base_for_c1, str(p1_ckpt))
            c1_model.to("mps")
            c1_model.eval()
        else:
            c1_model = base_for_c1

        results["condition1_zero_shot"] = evaluate_suppressor_condition(
            model=c1_model,
            d1_items=d1_val_items,
            atman_batch_size=args.atman_batch_size,
            desc="condition1|zero_shot_eval",
        )
        del c1_model, base_for_c1
        gc.collect()
        clear_device_cache("mps")

        raw_train = build_mc_dataset(
            split="train",
            max_samples=int(cfg.get("max_train_samples", 1000)),
            unanswerable_ratio=0.25,
            seed=args.seed,
        )
        train_perturbed = build_suppressor_dataset(
            raw_train,
            seed=args.seed + 1,
            d_prob=0.5,
        )
        train_ans = [s for s in train_perturbed if s["is_answerable"]]
        train_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in train_ans]

        adapted_ckpt = Path(args.adapted_checkpoint)
        c2_model = train_adapted_suppressor_model(
            model_id=args.model_id,
            lora_cfg=cfg["lora"],
            train_items=train_items,
            phase1_ckpt=p1_ckpt,
            max_steps=args.adapt_steps,
            lr=args.adapt_lr,
            grad_accum_steps=int(cfg["training"].get("grad_accum_steps", 4)),
            mask_ratio_x=float(cfg.get("mask_ratio_x", 0.6)),
            atman_batch_size=args.atman_batch_size,
            seed=args.seed,
            save_dir=adapted_ckpt,
            device="mps",
        )
        results["condition2_adapted"] = evaluate_suppressor_condition(
            model=c2_model,
            d1_items=d1_val_items,
            atman_batch_size=args.atman_batch_size,
            desc="condition2|adapted_eval",
        )
        del c2_model
        gc.collect()
        clear_device_cache("mps")

        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    for cond_key, res in results.items():
        print(
            f"[{cond_key}] n_d1={res['num_d1_examples']} "
            f"mean={res['mean_scores']} "
            f"median={res['median_scores']} "
            f"wilcoxon_p={res['wilcoxon_x2_vs_xctrl_pvalue']:.4e} "
            f"suppressor_beats_evidence={res['suppressor_beats_evidence_rate']:.3f}"
        )

    plot_phase2b_suppressor(results, out_fig_path)


if __name__ == "__main__":
    main()
