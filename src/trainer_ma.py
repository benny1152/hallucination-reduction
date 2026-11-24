import argparse
import gc
import json
from pathlib import Path
import random
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
import yaml
from src.atman import (
    _expand_prefix_cache,
    build_causal_atman_mask,
    build_merlin_morgana_masks,
    build_suffix_atman_mask,
    compute_atman_sentence_scores,
    find_bridge_sentence,
    load_causal_lm,
    predict_with_masks,
)
from src.data_mc import ALL_LETTERS, REJECT_LETTER, build_mc_dataset, tokenize_mc_sample
from src.metrics_eif import compute_eif_metrics


def clear_device_cache(device: str | torch.device):
    gc.collect()
    dev_str = str(device)
    if "mps" in dev_str and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def create_lora_model(
    model_name: str,
    lora_cfg: dict,
    device: str = "mps",
    dtype: torch.dtype = torch.bfloat16,
):
    base_model = load_causal_lm(
        model_name=model_name,
        device=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        target_modules=list(
            lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
        ),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_config)
    model.to(device)
    return model


@torch.no_grad()
def evaluate_model(
    model,
    val_items: list[tuple[dict, dict]],
    mask_ratio_x: float = 0.6,
    atman_batch_size: int = 16,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    records: list[dict] = []
    grounded_me_list: list[float] = []
    grounded_mo_list: list[float] = []

    for val_idx, (sample, encoded) in enumerate(val_items):
        gold_idx = ALL_LETTERS.index(sample["gold_letter"])
        atman_res = compute_atman_sentence_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=encoded["sentence_token_spans"],
            answer_token_ids=encoded["answer_token_ids"],
            gold_option_idx=gold_idx,
            batch_size=atman_batch_size,
        )
        mm = build_merlin_morgana_masks(
            sentence_scores=atman_res["sentence_scores"],
            sentence_token_spans=encoded["sentence_token_spans"],
            mask_ratio_x=mask_ratio_x,
            seq_len=len(encoded["input_ids"]),
            has_gold_answer=sample["has_gold_answer"],
            dtype=dtype,
            device=device,
        )
        preds, _ = predict_with_masks(
            model=model,
            input_ids=encoded["input_ids"],
            answer_token_ids=encoded["answer_token_ids"],
            suppressed_spans_list=[[], mm["merlin_spans"], mm["morgana_spans"]],
            prefix_cache=atman_res["prefix_cache"],
            prefix_len=atman_res["prefix_len"],
        )
        records.append(
            {
                "gold_letter": sample["gold_letter"],
                "target_letter": sample["target_letter"],
                "reject_letter": sample["reject_letter"],
                "is_answerable": sample["is_answerable"],
                "pred_unmasked": preds[0],
                "pred_merlin": preds[1],
                "pred_morgana": preds[2],
            }
        )
        if sample["is_answerable"]:
            grounded_me_list.append(mm["merlin_groundedness"])
            grounded_mo_list.append(mm["morgana_groundedness"])
        del atman_res, mm
        if (val_idx + 1) % 8 == 0:
            clear_device_cache(device)

    clear_device_cache(device)
    if was_training:
        model.train()

    eif = compute_eif_metrics(records)
    groundedness_me = (
        sum(grounded_me_list) / len(grounded_me_list) if grounded_me_list else 0.0
    )
    groundedness_mo = (
        sum(grounded_mo_list) / len(grounded_mo_list) if grounded_mo_list else 0.0
    )

    return {
        "accuracy_unmasked": eif["accuracy_unmasked"],
        "groundedness_me": groundedness_me,
        "groundedness_mo": groundedness_mo,
        "cond_completeness": eif["cond_completeness"],
        "cond_soundness": eif["cond_soundness"],
        "cond_eif": eif["cond_eif"],
    }


def _forward_single_view_ce(
    model,
    batch_ids: torch.Tensor,
    option_ids_tensor: torch.Tensor,
    suppressed_spans: list[tuple[int, int]],
    target_idx: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    attn_mask = None
    if suppressed_spans:
        attn_mask = build_causal_atman_mask(
            seq_len=seq_len,
            suppressed_spans_per_batch=[suppressed_spans],
            dtype=dtype,
            device=device,
        )
    outputs = model(
        input_ids=batch_ids,
        attention_mask=attn_mask,
        use_cache=False,
        logits_to_keep=1,
    )
    option_logits = (
        outputs.logits[:, -1, :].index_select(-1, option_ids_tensor).float()
    )
    target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)
    return F.cross_entropy(option_logits, target_tensor)


def backward_sample_loss(
    model,
    sample: dict,
    encoded: dict,
    mode: str,
    mask_ratio_x: float,
    atman_batch_size: int,
    lambda_util: float,
    lambda_me: float,
    lambda_mo: float,
    grad_accum_steps: int,
) -> float:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    input_ids = encoded["input_ids"]
    seq_len = len(input_ids)
    batch_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    option_ids_tensor = torch.tensor(
        encoded["answer_token_ids"], dtype=torch.long, device=device
    )

    if mode == "vanilla":
        model.train()
        target_idx = ALL_LETTERS.index(sample["target_letter"])
        loss = _forward_single_view_ce(
            model=model,
            batch_ids=batch_ids,
            option_ids_tensor=option_ids_tensor,
            suppressed_spans=[],
            target_idx=target_idx,
            seq_len=seq_len,
            dtype=dtype,
            device=device,
        )
        (loss / grad_accum_steps).backward()
        return float(loss.detach().item())

    gold_idx = ALL_LETTERS.index(sample["gold_letter"])
    reject_idx = ALL_LETTERS.index(REJECT_LETTER)

    model.eval()
    atman_res = compute_atman_sentence_scores(
        model=model,
        input_ids=input_ids,
        sentence_token_spans=encoded["sentence_token_spans"],
        answer_token_ids=encoded["answer_token_ids"],
        gold_option_idx=gold_idx,
        batch_size=atman_batch_size,
    )
    prefix_len = atman_res["prefix_len"]
    mm = build_merlin_morgana_masks(
        sentence_scores=atman_res["sentence_scores"],
        sentence_token_spans=encoded["sentence_token_spans"],
        mask_ratio_x=mask_ratio_x,
        seq_len=seq_len,
        has_gold_answer=sample["has_gold_answer"],
        dtype=dtype,
        device=device,
    )
    del atman_res

    model.train()
    prefix_ids = batch_ids[:, :prefix_len]
    suffix_ids = batch_ids[:, prefix_len:].expand(3, seq_len - prefix_len)
    prefix_out = model(
        input_ids=prefix_ids,
        use_cache=True,
        logits_to_keep=1,
    )
    cache_3 = _expand_prefix_cache(prefix_out.past_key_values, 3)
    attn_mask_3 = build_suffix_atman_mask(
        prefix_len=prefix_len,
        suffix_len=seq_len - prefix_len,
        suppressed_spans_per_batch=[[], mm["merlin_spans"], mm["morgana_spans"]],
        dtype=dtype,
        device=device,
    )
    outputs = model(
        input_ids=suffix_ids,
        attention_mask=attn_mask_3,
        past_key_values=cache_3,
        use_cache=True,
        logits_to_keep=1,
    )
    option_logits = (
        outputs.logits[:, -1, :].index_select(-1, option_ids_tensor).float()
    )

    gold_tensor = torch.tensor([gold_idx], dtype=torch.long, device=device)
    reject_tensor = torch.tensor([reject_idx], dtype=torch.long, device=device)

    if sample["is_answerable"]:
        loss_util = F.cross_entropy(option_logits[0:1], gold_tensor)
        loss_me = F.cross_entropy(option_logits[1:2], gold_tensor)
        loss_mo = F.cross_entropy(option_logits[2:3], reject_tensor)
    else:
        loss_util = F.cross_entropy(option_logits[0:1], reject_tensor)
        loss_me = F.cross_entropy(option_logits[1:2], reject_tensor)
        loss_mo = F.cross_entropy(option_logits[2:3], reject_tensor)

    total_loss = (
        lambda_util * loss_util + lambda_me * loss_me + lambda_mo * loss_mo
    )
    (total_loss / grad_accum_steps).backward()
    loss_item = float(total_loss.detach().item())
    del prefix_out, cache_3, attn_mask_3, outputs, option_logits, total_loss
    return loss_item


def backward_multihop_sample_loss(
    model,
    sample: dict,
    encoded: dict,
    bridge_mode: str = "unsup",
    mask_ratio_x: float = 0.6,
    atman_batch_size: int = 64,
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
    atman_res = compute_atman_sentence_scores(
        model=model,
        input_ids=input_ids,
        sentence_token_spans=spans,
        answer_token_ids=encoded["answer_token_ids"],
        gold_option_idx=gold_idx,
        batch_size=atman_batch_size,
    )
    prefix_len = atman_res["prefix_len"]
    scores = atman_res["sentence_scores"]
    mm = build_merlin_morgana_masks(
        sentence_scores=scores,
        sentence_token_spans=spans,
        mask_ratio_x=mask_ratio_x,
        seq_len=seq_len,
        has_gold_answer=sample["has_gold_answer"],
        dtype=dtype,
        device=device,
    )
    del atman_res

    top_ans_idx = int(max(range(len(scores)), key=lambda i: scores[i])) if scores else 0
    if bridge_mode == "unsup":
        if len(sample["sentences"]) > 1:
            best_bridge_idx, _ = find_bridge_sentence(
                sample["question"], sample["sentences"], top_ans_idx
            )
            bridge_indices = [best_bridge_idx]
        else:
            bridge_indices = []
    elif bridge_mode == "oracle":
        bridge_indices = [
            i for i, r in enumerate(sample["sentence_roles"]) if r == "bridge_fact"
        ]
    else:
        raise ValueError(f"Unknown bridge_mode: {bridge_mode}")

    must_keep = {top_ans_idx} | set(bridge_indices)
    merlin_supp = [i for i in mm["merlin_suppressed_indices"] if i not in must_keep]
    merlin_spans = [spans[i] for i in merlin_supp]
    morgana_spans = mm["morgana_spans"]
    mo_bridge_spans = [spans[i] for i in bridge_indices]

    model.train()
    prefix_ids = batch_ids[:, :prefix_len]
    prefix_out = model(
        input_ids=prefix_ids,
        use_cache=True,
        logits_to_keep=1,
    )

    gold_tensor = torch.tensor([gold_idx], dtype=torch.long, device=device)
    reject_tensor = torch.tensor([reject_idx], dtype=torch.long, device=device)

    if mo_bridge_spans:
        view_spans = [[], merlin_spans, morgana_spans, mo_bridge_spans]
        n_views = 4
    else:
        view_spans = [[], merlin_spans, morgana_spans]
        n_views = 3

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

    loss_util = F.cross_entropy(option_logits[0:1], gold_tensor)
    loss_me = F.cross_entropy(option_logits[1:2], gold_tensor)
    loss_mo = F.cross_entropy(option_logits[2:3], reject_tensor)

    if mo_bridge_spans:
        loss_mo_bridge = F.cross_entropy(option_logits[3:4], reject_tensor)
        total_loss = (
            0.25 * loss_util
            + 0.35 * loss_me
            + 0.20 * loss_mo
            + 0.20 * loss_mo_bridge
        )
    else:
        total_loss = (loss_util + loss_me + loss_mo) / 3.0

    (total_loss / grad_accum_steps).backward()
    loss_item = float(total_loss.detach().item())
    del prefix_out, cache_n, attn_mask_n, outputs, option_logits, total_loss
    return loss_item


def run_training(
    config_path: str = "configs/phase1_hotpot.yaml",
    mode_override: str | None = None,
    data_regime_override: str | None = None,
    max_steps_override: int | None = None,
    eval_interval_override: int | None = None,
    max_val_samples_override: int | None = None,
    model_name_override: str | None = None,
    model_short_override: str | None = None,
) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg["training"]
    mode = mode_override or train_cfg["mode"]
    data_regime = data_regime_override or train_cfg["data_regime"]
    max_steps = (
        max_steps_override
        if max_steps_override is not None
        else int(train_cfg["max_steps"])
    )
    eval_interval = (
        eval_interval_override
        if eval_interval_override is not None
        else int(train_cfg["eval_interval"])
    )
    max_val_samples = (
        max_val_samples_override
        if max_val_samples_override is not None
        else int(cfg["max_val_samples"])
    )
    model_name = model_name_override or cfg["model_name"]
    model_short = model_short_override or cfg["model_short"]
    seed = int(cfg.get("seed", 42))
    device = cfg.get("device", "mps")

    random.seed(seed)
    torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    raw_train = build_mc_dataset(
        split="train",
        max_samples=int(cfg["max_train_samples"]),
        unanswerable_ratio=float(cfg["unanswerable_ratio"]),
        seed=seed,
    )
    if data_regime == "skip_reject":
        train_samples = [s for s in raw_train if s["is_answerable"]]
    elif data_regime == "entire_dataset":
        train_samples = list(raw_train)
    else:
        raise ValueError(f"Unknown data_regime: {data_regime}")

    raw_val = build_mc_dataset(
        split="validation",
        max_samples=max_val_samples,
        unanswerable_ratio=float(cfg["unanswerable_ratio"]),
        seed=seed,
    )

    train_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in train_samples]
    val_items = [(s, tokenize_mc_sample(s, tokenizer)) for s in raw_val]

    model = create_lora_model(
        model_name=model_name,
        lora_cfg=cfg["lora"],
        device=device,
        dtype=torch.bfloat16,
    )

    lr = float(train_cfg.get("lr", 1e-4))
    grad_accum_steps = int(train_cfg.get("grad_accum_steps", 4))
    mask_ratio_x = float(cfg.get("mask_ratio_x", 0.6))
    atman_batch_size = int(train_cfg.get("atman_batch_size", 16))
    lambda_util = float(train_cfg.get("lambda_util", 1.0))
    lambda_me = float(train_cfg.get("lambda_Me", 1.0))
    lambda_mo = float(train_cfg.get("lambda_Mo", 1.0))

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

    save_dir = Path(train_cfg.get("output_dir", "outputs/checkpoints")) / (
        f"{model_short}_{mode}_{data_regime}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    def log_eval(step_num: int, recent_loss: float | None):
        metrics = evaluate_model(
            model=model,
            val_items=val_items,
            mask_ratio_x=mask_ratio_x,
            atman_batch_size=atman_batch_size,
        )
        row = {"step": step_num, "train_loss": recent_loss, **metrics}
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        tqdm.write(
            f"[{model_short}|{mode}|{data_regime}] step={step_num} "
            f"loss={recent_loss if recent_loss is not None else float('nan'):.4f} "
            f"acc={metrics['accuracy_unmasked']:.3f} "
            f"ground_me={metrics['groundedness_me']:.3f} "
            f"comp={metrics['cond_completeness']:.3f} "
            f"sound={metrics['cond_soundness']:.3f} "
            f"eif={metrics['cond_eif']:.3f}"
        )

    log_eval(0, None)

    rng = random.Random(seed)
    pool_indices = list(range(len(train_items)))
    rng.shuffle(pool_indices)
    cursor = 0

    pbar = tqdm(
        range(1, max_steps + 1),
        desc=f"{model_short}|{mode}|{data_regime}",
        dynamic_ncols=True,
    )
    for step in pbar:
        optimizer.zero_grad()
        step_loss_val = 0.0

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
                mode=mode,
                mask_ratio_x=mask_ratio_x,
                atman_batch_size=atman_batch_size,
                lambda_util=lambda_util,
                lambda_me=lambda_me,
                lambda_mo=lambda_mo,
                grad_accum_steps=grad_accum_steps,
            )
            step_loss_val += loss_val / grad_accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % 4 == 0:
            clear_device_cache(device)
        pbar.set_postfix(loss=f"{step_loss_val:.4f}")

        if step % eval_interval == 0 or step == max_steps:
            log_eval(step, step_loss_val)

    model.save_pretrained(save_dir)
    return save_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase1_hotpot.yaml")
    parser.add_argument("--mode", type=str, default=None, choices=["vanilla", "ma"])
    parser.add_argument(
        "--data_regime",
        type=str,
        default=None,
        choices=["skip_reject", "entire_dataset"],
    )
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--model_short", type=str, default=None)
    args = parser.parse_args()

    run_training(
        config_path=args.config,
        mode_override=args.mode,
        data_regime_override=args.data_regime,
        max_steps_override=args.max_steps,
        eval_interval_override=args.eval_interval,
        max_val_samples_override=args.max_val_samples,
        model_name_override=args.model_name,
        model_short_override=args.model_short,
    )


if __name__ == "__main__":
    main()
