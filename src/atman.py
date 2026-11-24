import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from src.data_mc import ALL_LETTERS, build_mc_dataset, tokenize_mc_sample
from src.metrics_eif import compute_eif_metrics

BRIDGE_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "was", "were", "are",
    "his", "her", "its", "they", "their", "them", "who", "what", "where",
    "when", "which", "how", "why", "had", "has", "have", "been", "being",
    "into", "onto", "upon", "about", "after", "before", "between", "under",
    "over", "through", "during", "without", "within", "along", "following",
    "across", "behind", "beyond", "plus", "except", "but", "nor", "yet",
    "so", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "not", "only", "own", "same", "than", "too", "very", "can", "will",
    "just", "should", "now", "also", "did", "does", "done", "many", "much",
}
WORD_RE = re.compile(r"[a-z0-9]{3,}")


def _tokenize_content_words(text: str) -> set[str]:
    return {
        w for w in WORD_RE.findall(text.lower()) if w not in BRIDGE_STOPWORDS
    }


def find_bridge_sentence(
    question: str,
    sentences: list[str],
    top_ans_idx: int,
) -> tuple[int, list[float]]:
    t_q = _tokenize_content_words(question)
    t_a = _tokenize_content_words(sentences[top_ans_idx]) if sentences else set()
    t_new = t_a - t_q
    if not t_new:
        t_new = t_a

    scores: list[float] = []
    tie_breakers: list[float] = []
    for j, sent in enumerate(sentences):
        if j == top_ans_idx:
            scores.append(-1.0)
            tie_breakers.append(-1.0)
            continue
        t_j = _tokenize_content_words(sent)
        q_link = len(t_j & t_q) / max(len(t_q), 1)
        a_link = len(t_j & t_new) / max(len(t_new), 1)
        score_j = q_link * a_link
        scores.append(score_j)
        tie_breakers.append(q_link + a_link)

    candidates = [j for j in range(len(sentences)) if j != top_ans_idx]
    if not candidates:
        return 0, scores
    best_j = max(candidates, key=lambda j: (scores[j], tie_breakers[j]))
    return best_j, scores


def load_causal_lm(
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct",
    device: str = "mps",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )
    model.to(device)
    model.eval()
    return model


def build_causal_atman_mask(
    seq_len: int,
    suppressed_spans_per_batch: list[list[tuple[int, int]]],
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "mps",
) -> torch.Tensor:
    batch_size = len(suppressed_spans_per_batch)
    min_val = torch.finfo(dtype).min
    causal = torch.triu(
        torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device),
        diagonal=1,
    )
    mask = (
        causal.unsqueeze(0)
        .unsqueeze(0)
        .expand(batch_size, 1, seq_len, seq_len)
        .clone()
    )
    for b_idx, spans in enumerate(suppressed_spans_per_batch):
        for start, end in spans:
            if end > start and end < seq_len:
                mask[b_idx, 0, end:, start:end] = min_val
    return mask


def build_suffix_atman_mask(
    prefix_len: int,
    suffix_len: int,
    suppressed_spans_per_batch: list[list[tuple[int, int]]],
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "mps",
) -> torch.Tensor:
    batch_size = len(suppressed_spans_per_batch)
    total_len = prefix_len + suffix_len
    min_val = torch.finfo(dtype).min

    mask = torch.zeros(
        (batch_size, 1, suffix_len, total_len),
        dtype=dtype,
        device=device,
    )
    if suffix_len > 1:
        suffix_causal = torch.triu(
            torch.full((suffix_len, suffix_len), min_val, dtype=dtype, device=device),
            diagonal=1,
        )
        mask[:, 0, :, prefix_len:] = suffix_causal.unsqueeze(0)

    for b_idx, spans in enumerate(suppressed_spans_per_batch):
        for start, end in spans:
            clipped_end = min(end, prefix_len)
            if clipped_end > start:
                mask[b_idx, 0, :, start:clipped_end] = min_val
    return mask


def _expand_prefix_cache(prefix_cache: DynamicCache, batch_size: int) -> DynamicCache:
    expanded = DynamicCache()
    for layer_idx, layer in enumerate(prefix_cache.layers):
        k = layer.keys.expand(batch_size, -1, -1, -1)
        v = layer.values.expand(batch_size, -1, -1, -1)
        expanded.update(k, v, layer_idx)
    return expanded


@torch.no_grad()
def encode_prefix_cache(
    model,
    input_ids: list[int],
    prefix_len: int,
) -> DynamicCache:
    device = next(model.parameters()).device
    prefix_ids = torch.tensor(
        input_ids[:prefix_len], dtype=torch.long, device=device
    ).unsqueeze(0)
    outputs = model(
        input_ids=prefix_ids,
        use_cache=True,
        logits_to_keep=1,
    )
    return outputs.past_key_values


@torch.no_grad()
def forward_suffix_with_cache(
    model,
    input_ids: list[int],
    prefix_len: int,
    prefix_cache: DynamicCache,
    answer_token_ids: list[int],
    suppressed_spans_list: list[list[tuple[int, int]]],
    batch_size: int = 64,
) -> torch.Tensor:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    suffix_ids_1d = input_ids[prefix_len:]
    suffix_len = len(suffix_ids_1d)
    base_suffix = torch.tensor(
        suffix_ids_1d, dtype=torch.long, device=device
    ).unsqueeze(0)
    option_ids_tensor = torch.tensor(answer_token_ids, dtype=torch.long, device=device)

    all_probs: list[torch.Tensor] = []
    total_items = len(suppressed_spans_list)
    for start_b in range(0, total_items, batch_size):
        chunk_spans = suppressed_spans_list[start_b : start_b + batch_size]
        chunk_len = len(chunk_spans)
        batch_suffix = base_suffix.expand(chunk_len, suffix_len)
        attn_mask = build_suffix_atman_mask(
            prefix_len=prefix_len,
            suffix_len=suffix_len,
            suppressed_spans_per_batch=chunk_spans,
            dtype=dtype,
            device=device,
        )
        chunk_cache = _expand_prefix_cache(prefix_cache, chunk_len)
        outputs = model(
            input_ids=batch_suffix,
            attention_mask=attn_mask,
            past_key_values=chunk_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        final_logits = outputs.logits[:, -1, :].index_select(-1, option_ids_tensor)
        probs = torch.softmax(final_logits.float(), dim=-1)
        all_probs.append(probs.cpu())
        del chunk_cache, outputs, final_logits, attn_mask

    return torch.cat(all_probs, dim=0)


@torch.no_grad()
def compute_atman_sentence_scores(
    model,
    input_ids: list[int],
    sentence_token_spans: list[tuple[int, int]],
    answer_token_ids: list[int],
    gold_option_idx: int,
    batch_size: int = 64,
    prefix_cache: DynamicCache | None = None,
) -> dict:
    num_sentences = len(sentence_token_spans)
    prefix_len = sentence_token_spans[-1][1] if sentence_token_spans else 1

    if prefix_cache is None:
        prefix_cache = encode_prefix_cache(model, input_ids, prefix_len)

    all_suppressed: list[list[tuple[int, int]]] = [[]]
    for span in sentence_token_spans:
        all_suppressed.append([span])

    probs_cat = forward_suffix_with_cache(
        model=model,
        input_ids=input_ids,
        prefix_len=prefix_len,
        prefix_cache=prefix_cache,
        answer_token_ids=answer_token_ids,
        suppressed_spans_list=all_suppressed,
        batch_size=batch_size,
    )

    p_unmasked = float(probs_cat[0, gold_option_idx].item())
    sentence_scores = [
        p_unmasked - float(probs_cat[j + 1, gold_option_idx].item())
        for j in range(num_sentences)
    ]

    return {
        "p_unmasked": p_unmasked,
        "unmasked_option_probs": probs_cat[0].tolist(),
        "sentence_scores": sentence_scores,
        "prefix_cache": prefix_cache,
        "prefix_len": prefix_len,
    }


def compute_groundedness(
    kept_indices: list[int],
    has_gold_answer: list[bool],
) -> float:
    for idx in kept_indices:
        if has_gold_answer[idx]:
            return 1.0
    return 0.0


def build_merlin_morgana_masks(
    sentence_scores: list[float],
    sentence_token_spans: list[tuple[int, int]],
    mask_ratio_x: float,
    seq_len: int,
    has_gold_answer: list[bool] | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "mps",
    build_dense_masks: bool = False,
) -> dict:
    num_sentences = len(sentence_scores)
    sorted_indices = sorted(
        range(num_sentences),
        key=lambda idx: sentence_scores[idx],
        reverse=True,
    )
    k = int(round(mask_ratio_x * num_sentences))
    k = min(max(k, 0), num_sentences)

    merlin_kept = sorted_indices[: num_sentences - k]
    merlin_suppressed = sorted_indices[num_sentences - k :]

    morgana_suppressed = sorted_indices[:k]
    morgana_kept = sorted_indices[k:]

    merlin_spans = [sentence_token_spans[i] for i in merlin_suppressed]
    morgana_spans = [sentence_token_spans[i] for i in morgana_suppressed]

    merlin_mask = None
    morgana_mask = None
    if build_dense_masks:
        merlin_mask = build_causal_atman_mask(
            seq_len=seq_len,
            suppressed_spans_per_batch=[merlin_spans],
            dtype=dtype,
            device=device,
        )
        morgana_mask = build_causal_atman_mask(
            seq_len=seq_len,
            suppressed_spans_per_batch=[morgana_spans],
            dtype=dtype,
            device=device,
        )

    merlin_grounded = (
        compute_groundedness(merlin_kept, has_gold_answer)
        if has_gold_answer is not None
        else 0.0
    )
    morgana_grounded = (
        compute_groundedness(morgana_kept, has_gold_answer)
        if has_gold_answer is not None
        else 0.0
    )

    return {
        "merlin_mask": merlin_mask,
        "morgana_mask": morgana_mask,
        "merlin_spans": merlin_spans,
        "morgana_spans": morgana_spans,
        "merlin_kept_indices": merlin_kept,
        "merlin_suppressed_indices": merlin_suppressed,
        "morgana_kept_indices": morgana_kept,
        "morgana_suppressed_indices": morgana_suppressed,
        "merlin_groundedness": merlin_grounded,
        "morgana_groundedness": morgana_grounded,
    }


@torch.no_grad()
def predict_with_masks(
    model,
    input_ids: list[int],
    answer_token_ids: list[int],
    suppressed_spans_list: list[list[tuple[int, int]]],
    prefix_cache: DynamicCache | None = None,
    prefix_len: int | None = None,
) -> tuple[list[str], torch.Tensor]:
    if prefix_cache is not None and prefix_len is not None:
        probs = forward_suffix_with_cache(
            model=model,
            input_ids=input_ids,
            prefix_len=prefix_len,
            prefix_cache=prefix_cache,
            answer_token_ids=answer_token_ids,
            suppressed_spans_list=suppressed_spans_list,
            batch_size=64,
        )
        pred_indices = torch.argmax(probs, dim=-1).tolist()
        pred_letters = [ALL_LETTERS[idx] for idx in pred_indices]
        return pred_letters, probs

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    seq_len = len(input_ids)
    batch_size = len(suppressed_spans_list)

    batch_ids = (
        torch.tensor(input_ids, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(batch_size, seq_len)
    )
    attn_mask = build_causal_atman_mask(
        seq_len=seq_len,
        suppressed_spans_per_batch=suppressed_spans_list,
        dtype=dtype,
        device=device,
    )
    option_ids_tensor = torch.tensor(answer_token_ids, dtype=torch.long, device=device)
    outputs = model(
        input_ids=batch_ids,
        attention_mask=attn_mask,
        use_cache=False,
        logits_to_keep=1,
    )
    final_logits = outputs.logits[:, -1, :].index_select(-1, option_ids_tensor)
    probs = torch.softmax(final_logits.float(), dim=-1)
    pred_indices = torch.argmax(probs, dim=-1).tolist()
    pred_letters = [ALL_LETTERS[idx] for idx in pred_indices]
    return pred_letters, probs.cpu()


if __name__ == "__main__":
    samples = build_mc_dataset(
        split="validation",
        max_samples=20,
        unanswerable_ratio=0.25,
        seed=42,
    )
    ans_samples = [s for s in samples if s["is_answerable"]][:5]

    model_name = "meta-llama/Llama-3.2-1B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = load_causal_lm(model_name=model_name, device="mps", dtype=torch.bfloat16)

    merlin_g_60: list[float] = []
    morgana_g_60: list[float] = []
    eval_records_60: list[dict] = []

    for sample in ans_samples:
        encoded = tokenize_mc_sample(sample, tokenizer)
        gold_idx = ALL_LETTERS.index(sample["gold_letter"])
        atman_res = compute_atman_sentence_scores(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=encoded["sentence_token_spans"],
            answer_token_ids=encoded["answer_token_ids"],
            gold_option_idx=gold_idx,
            batch_size=16,
        )

        for x in (0.0, 0.5, 0.6, 1.0):
            mm = build_merlin_morgana_masks(
                sentence_scores=atman_res["sentence_scores"],
                sentence_token_spans=encoded["sentence_token_spans"],
                mask_ratio_x=x,
                seq_len=len(encoded["input_ids"]),
                has_gold_answer=sample["has_gold_answer"],
            )
            preds, probs = predict_with_masks(
                model=model,
                input_ids=encoded["input_ids"],
                answer_token_ids=encoded["answer_token_ids"],
                suppressed_spans_list=[[], mm["merlin_spans"], mm["morgana_spans"]],
                prefix_cache=atman_res["prefix_cache"],
                prefix_len=atman_res["prefix_len"],
            )
            assert not torch.isnan(probs).any(), f"NaN in probs at x={x}"
            if x == 0.6:
                merlin_g_60.append(mm["merlin_groundedness"])
                morgana_g_60.append(mm["morgana_groundedness"])
                eval_records_60.append(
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

    mean_merlin_g = sum(merlin_g_60) / len(merlin_g_60)
    mean_morgana_g = sum(morgana_g_60) / len(morgana_g_60)
    assert mean_merlin_g >= mean_morgana_g, (
        f"Expected Groundedness(Merlin) >= Groundedness(Morgana), "
        f"got {mean_merlin_g:.3f} vs {mean_morgana_g:.3f}"
    )
    metrics_60 = compute_eif_metrics(eval_records_60)
    print(
        f"Verified 5 samples across x in [0.0, 0.5, 0.6, 1.0] without NaNs | "
        f"x=0.6 Groundedness(Merlin)={mean_merlin_g:.2f} >= Groundedness(Morgana)={mean_morgana_g:.2f} | "
        f"metrics={metrics_60}"
    )
