import argparse
import gc
import json
from pathlib import Path
import random
import matplotlib.pyplot as plt
import numpy as np
from peft import PeftModel
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
import yaml
from src.atman import (
    build_merlin_morgana_masks,
    compute_atman_sentence_scores,
    load_causal_lm,
    predict_with_masks,
)
from src.data_mc import ALL_LETTERS, REJECT_LETTER, build_mc_dataset, tokenize_mc_sample
from src.metrics_eif import compute_eif_metrics
from src.trainer_ma import (
    backward_multihop_sample_loss,
    clear_device_cache,
    create_lora_model,
)

ROLE_CATEGORIES = ["answer_fact", "bridge_fact", "distractor"]

MODEL_ORDER = [
    ("base", "Base"),
    ("ma_skip_reject", "Phase 1 M/A"),
    ("ma_multihop_unsup", "Multi-Hop M/A (Unsup)"),
    ("ma_multihop_oracle", "Multi-Hop M/A (Oracle)"),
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


def train_multihop_ma(
    model_id: str,
    lora_cfg: dict,
    train_items: list[tuple[dict, dict]],
    bridge_mode: str,
    save_dir: Path,
    init_adapter: Path | None = None,
    max_steps: int = 100,
    lr: float = 2e-5,
    grad_accum_steps: int = 4,
    mask_ratio_x: float = 0.6,
    atman_batch_size: int = 64,
    seed: int = 42,
    device: str = "mps",
):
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

    pbar = tqdm(
        range(1, max_steps + 1),
        desc=f"train|multihop_{bridge_mode}",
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
            loss_val = backward_multihop_sample_loss(
                model=model,
                sample=sample,
                encoded=encoded,
                bridge_mode=bridge_mode,
                mask_ratio_x=mask_ratio_x,
                atman_batch_size=atman_batch_size,
                grad_accum_steps=grad_accum_steps,
            )
            step_loss += loss_val / grad_accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % 5 == 0:
            clear_device_cache(device)
        pbar.set_postfix(loss=f"{step_loss:.4f}")

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    del model
    gc.collect()
    clear_device_cache(device)


@torch.no_grad()
def evaluate_multihop_model(
    model,
    eval_items: list[tuple[dict, dict, int]],
    mask_ratio_x: float = 0.6,
    atman_batch_size: int = 64,
    desc: str = "eval",
) -> dict:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.eval()

    unmasked_hits = 0
    ans_del_hits = 0
    bridge_del_hits = 0
    dist_del_hits = 0

    eif_records: list[dict] = []
    pooled_scores: dict[str, list[float]] = {c: [] for c in ROLE_CATEGORIES}
    dist_beats_list: list[float] = []

    for idx, (sample, encoded, rand_dist_idx) in enumerate(
        tqdm(eval_items, desc=desc, dynamic_ncols=True)
    ):
        spans = encoded["sentence_token_spans"]
        roles = sample["sentence_roles"]
        gold_letter = sample["gold_letter"]
        gold_idx = ALL_LETTERS.index(gold_letter)

        atman_res = compute_atman_sentence_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=spans,
            answer_token_ids=encoded["answer_token_ids"],
            gold_option_idx=gold_idx,
            batch_size=atman_batch_size,
        )
        scores = atman_res["sentence_scores"]
        prefix_cache = atman_res["prefix_cache"]
        prefix_len = atman_res["prefix_len"]

        mm = build_merlin_morgana_masks(
            sentence_scores=scores,
            sentence_token_spans=spans,
            mask_ratio_x=mask_ratio_x,
            seq_len=len(encoded["input_ids"]),
            has_gold_answer=sample["has_gold_answer"],
            dtype=dtype,
            device=device,
        )
        del atman_res

        for cat in ROLE_CATEGORIES:
            vals = [float(scores[i]) for i, r in enumerate(roles) if r == cat]
            pooled_scores[cat].extend(vals)

        supp_indices = [
            i for i, r in enumerate(roles) if r in ("answer_fact", "bridge_fact")
        ]
        dist_indices = [i for i, r in enumerate(roles) if r == "distractor"]
        if supp_indices and dist_indices:
            min_supp = min(scores[i] for i in supp_indices)
            beats = sum(1 for i in dist_indices if scores[i] > min_supp)
            dist_beats_list.append(beats / len(dist_indices))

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
        del prefix_cache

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
    eif_metrics = compute_eif_metrics(eif_records)
    mean_atman = {
        cat: (sum(vals) / len(vals) if vals else 0.0)
        for cat, vals in pooled_scores.items()
    }

    return {
        "num_examples": len(eval_items),
        "unmasked_acc": unmasked_hits / n,
        "ans_del_soundness": ans_del_hits / n,
        "bridge_del_soundness": bridge_del_hits / n,
        "dist_del_acc": dist_del_hits / n,
        "cond_completeness": eif_metrics["cond_completeness"],
        "cond_soundness": eif_metrics["cond_soundness"],
        "cond_eif": eif_metrics["cond_eif"],
        "dist_beats_supp": (
            sum(dist_beats_list) / len(dist_beats_list) if dist_beats_list else 0.0
        ),
        "mean_atman_scores": mean_atman,
    }


def print_phase3b_table(results: dict):
    header = (
        f"{'Model':<22} | {'Unmask':>6} | {'DistDel':>7} | {'AnsDelS':>7} | "
        f"{'BrdgDelS':>8} | {'Comp':>6} | {'Sound':>6} | {'EIF':>5} | "
        f"{'AtMan(Ans/Brdg/Dist)':>22}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for key, _ in MODEL_ORDER:
        if key not in results:
            continue
        r = results[key]
        m = r["mean_atman_scores"]
        atman_str = (
            f"{m['answer_fact']:+.3f}/{m['bridge_fact']:+.3f}/{m['distractor']:+.3f}"
        )
        print(
            f"{key:<22} | "
            f"{100 * r['unmasked_acc']:>5.1f}% | "
            f"{100 * r['dist_del_acc']:>6.1f}% | "
            f"{100 * r['ans_del_soundness']:>6.1f}% | "
            f"{100 * r['bridge_del_soundness']:>7.1f}% | "
            f"{100 * r['cond_completeness']:>5.1f}% | "
            f"{100 * r['cond_soundness']:>5.1f}% | "
            f"{r['cond_eif']:>5.3f} | "
            f"{atman_str:>22}"
        )
    print(sep)


def plot_phase3_multihop(results: dict, out_path: Path):
    present = [(k, lbl) for k, lbl in MODEL_ORDER if k in results]
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    p1_metrics = [
        ("unmasked_acc", "Unmasked\nAcc."),
        ("dist_del_acc", "Distractor-Del.\nAcc."),
        ("ans_del_soundness", "Answer-Del.\nSoundness"),
        ("bridge_del_soundness", "Bridge-Del.\nSoundness"),
    ]
    x1 = np.arange(len(p1_metrics))
    width = 0.18

    for m_idx, (m_key, m_label) in enumerate(present):
        vals = [results[m_key][mk] for mk, _ in p1_metrics]
        offset = (m_idx - (len(present) - 1) / 2.0) * width
        bars = ax1.bar(
            x1 + offset,
            vals,
            width=width,
            label=m_label,
            color=colors[m_idx % len(colors)],
            edgecolor="black",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{100 * h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in p1_metrics], fontsize=10)
    ax1.set_ylabel("Rate / Score", fontsize=11)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_title(
        "Panel 1: Multi-Hop Ablation Accuracy & Soundness",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(frameon=True, fontsize=8.5)

    p2_cats = [
        ("answer_fact", "Answer Fact"),
        ("bridge_fact", "Bridge Fact"),
        ("distractor", "Distractor"),
    ]
    x2 = np.arange(len(p2_cats))

    for m_idx, (m_key, m_label) in enumerate(present):
        m_scores = results[m_key]["mean_atman_scores"]
        vals = [m_scores[ck] for ck, _ in p2_cats]
        offset = (m_idx - (len(present) - 1) / 2.0) * width
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=width,
            label=m_label,
            color=colors[m_idx % len(colors)],
            edgecolor="black",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            y_off = 3 if h >= 0 else -10
            ax2.annotate(
                f"{h:+.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, y_off),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=7.5,
            )

    ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in p2_cats], fontsize=10.5)
    ax2.set_ylabel("Mean AtMan Score $\\Delta P(a_{true})$", fontsize=11)
    ax2.set_title(
        "Panel 2: Mean AtMan Attribution by Sentence Role",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        "Phase 3B: Multi-Hop Merlin-Arthur Grounding & Bridge Attribution",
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
        "--unsup_ckpt",
        type=str,
        default="outputs/checkpoints/llama3_1b_ma_multihop_unsup",
    )
    parser.add_argument(
        "--oracle_ckpt",
        type=str,
        default="outputs/checkpoints/llama3_1b_ma_multihop_oracle",
    )
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--val_samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_json",
        type=str,
        default="outputs/phase3b_multihop_results.json",
    )
    parser.add_argument(
        "--output_fig",
        type=str,
        default="outputs/figures/phase3_multihop_grounding.png",
    )
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    args = parser.parse_args()

    out_json_path = Path(args.output_json)
    out_fig_path = Path(args.output_fig)

    if args.plot_only and out_json_path.exists():
        with open(out_json_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print_phase3b_table(results)
        plot_phase3_multihop(results, out_fig_path)
        return

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    p1_ckpt = Path(args.phase1_ma_ckpt)
    unsup_ckpt = Path(args.unsup_ckpt)
    oracle_ckpt = Path(args.oracle_ckpt)

    if not args.eval_only:
        raw_train = build_mc_dataset(
            split="train",
            max_samples=int(cfg.get("max_train_samples", 1000)),
            unanswerable_ratio=0.25,
            seed=args.seed,
        )
        train_ans = [s for s in raw_train if s["is_answerable"]]
        train_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in train_ans]

        for b_mode, ckpt_dir in [
            ("unsup", unsup_ckpt),
            ("oracle", oracle_ckpt),
        ]:
            if args.skip_completed and (ckpt_dir / "adapter_model.safetensors").exists():
                continue
            train_multihop_ma(
                model_id=args.model_id,
                lora_cfg=cfg["lora"],
                train_items=train_items,
                bridge_mode=b_mode,
                save_dir=ckpt_dir,
                init_adapter=p1_ckpt,
                max_steps=args.max_steps,
                lr=args.lr,
                grad_accum_steps=int(cfg["training"].get("grad_accum_steps", 4)),
                mask_ratio_x=float(cfg.get("mask_ratio_x", 0.6)),
                atman_batch_size=int(cfg["training"].get("atman_batch_size", 64)),
                seed=args.seed,
                device=cfg.get("device", "mps"),
            )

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

    eval_specs = [
        ("base", None),
        ("ma_skip_reject", p1_ckpt),
        ("ma_multihop_unsup", unsup_ckpt),
        ("ma_multihop_oracle", oracle_ckpt),
    ]

    results = {}
    for key, adapter_dir in eval_specs:
        if adapter_dir is not None and not (adapter_dir / "adapter_config.json").exists():
            continue
        model = load_eval_model(args.model_id, adapter_dir)
        results[key] = evaluate_multihop_model(
            model=model,
            eval_items=eval_items,
            mask_ratio_x=float(cfg.get("mask_ratio_x", 0.6)),
            atman_batch_size=int(cfg["training"].get("atman_batch_size", 64)),
            desc=f"phase3b|{key}",
        )
        del model
        gc.collect()
        clear_device_cache("mps")

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_phase3b_table(results)
    plot_phase3_multihop(results, out_fig_path)


if __name__ == "__main__":
    main()

