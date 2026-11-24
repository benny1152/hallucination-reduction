import copy
import math
import time
import torch
import torch.nn.functional as F
from transformers import DynamicCache


def _get_base_config(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model.config
    return model.config


def _get_decoder_layers(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
    else:
        inner = model
    if hasattr(inner, "model") and hasattr(inner.model, "layers"):
        return inner.model.layers
    if hasattr(inner, "layers"):
        return inner.layers
    return None


def extract_sap_features_from_hidden(
    hidden_layer: torch.Tensor,
    sentence_token_spans: list[tuple[int, int]],
) -> torch.Tensor:
    seq_len, hidden_dim = hidden_layer.shape
    h_list: list[torch.Tensor] = []
    for start, end in sentence_token_spans:
        s_idx = min(max(start, 0), seq_len - 1)
        e_idx = min(max(end, s_idx + 1), seq_len)
        h_list.append(hidden_layer[s_idx:e_idx].mean(dim=0))

    h_mat = torch.stack(h_list, dim=0)
    prompt_mean = h_mat.mean(dim=0, keepdim=True)
    h_tilde = F.normalize(h_mat - prompt_mean, p=2, dim=-1, eps=1e-8)

    qa_start = sentence_token_spans[-1][1] if sentence_token_spans else 0
    qa_start = min(max(qa_start, 0), seq_len - 1)
    h_qa_raw = hidden_layer[qa_start:].mean(dim=0, keepdim=True) - prompt_mean
    h_qa = F.normalize(h_qa_raw, p=2, dim=-1, eps=1e-8)

    interaction = (h_tilde * h_qa) * math.sqrt(hidden_dim)
    phi = torch.cat([h_tilde, interaction], dim=-1)
    return phi


@torch.no_grad()
def forward_1pass_hidden_and_cache(
    model,
    input_ids: list[int],
    sentence_token_spans: list[tuple[int, int]],
    layer_idx: int | None = None,
    need_prefix_cache: bool = False,
) -> dict:
    device = next(model.parameters()).device
    cfg = _get_base_config(model)
    num_layers = int(getattr(cfg, "num_hidden_layers", 16))
    if layer_idx is None:
        layer_idx = num_layers // 2

    batch_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model(
        input_ids=batch_ids,
        output_hidden_states=True,
        use_cache=need_prefix_cache,
        logits_to_keep=1,
    )
    hidden_mid = outputs.hidden_states[layer_idx][0].float()
    phi = extract_sap_features_from_hidden(hidden_mid, sentence_token_spans)

    prefix_len = sentence_token_spans[-1][1] if sentence_token_spans else 1
    prefix_cache = None
    if need_prefix_cache and outputs.past_key_values is not None:
        full_cache = outputs.past_key_values
        cropped = DynamicCache()
        for l_idx, layer in enumerate(full_cache.layers):
            k = layer.keys[:, :, :prefix_len, :].contiguous()
            v = layer.values[:, :, :prefix_len, :].contiguous()
            cropped.update(k, v, l_idx)
        prefix_cache = cropped
        del full_cache

    del outputs
    return {
        "phi": phi.cpu(),
        "prefix_cache": prefix_cache,
        "prefix_len": prefix_len,
    }


@torch.no_grad()
def fit_sap_mass_mean(
    model,
    calib_items: list[tuple[dict, dict]],
    layer_idx: int | None = None,
) -> torch.Tensor:
    pos_sum: torch.Tensor | None = None
    neg_sum: torch.Tensor | None = None
    pos_count = 0
    neg_count = 0

    for sample, encoded in calib_items:
        spans = encoded["sentence_token_spans"]
        if not spans:
            continue
        res = forward_1pass_hidden_and_cache(
            model=model,
            input_ids=encoded["input_ids"],
            sentence_token_spans=spans,
            layer_idx=layer_idx,
            need_prefix_cache=False,
        )
        phi = res["phi"]
        roles = sample["sentence_roles"]

        for j, role in enumerate(roles):
            vec = phi[j]
            if role in ("answer_fact", "bridge_fact"):
                pos_sum = vec.clone() if pos_sum is None else (pos_sum + vec)
                pos_count += 1
            else:
                neg_sum = vec.clone() if neg_sum is None else (neg_sum + vec)
                neg_count += 1

    assert pos_sum is not None and neg_sum is not None
    mu_pos = pos_sum / max(pos_count, 1)
    mu_neg = neg_sum / max(neg_count, 1)
    w_sap = F.normalize(mu_pos - mu_neg, p=2, dim=-1, eps=1e-8)
    return w_sap


@torch.no_grad()
def compute_sap_1pass_scores(
    model,
    input_ids: list[int],
    sentence_token_spans: list[tuple[int, int]],
    w_sap: torch.Tensor,
    layer_idx: int | None = None,
    need_prefix_cache: bool = False,
) -> dict:
    t0 = time.perf_counter()
    res = forward_1pass_hidden_and_cache(
        model=model,
        input_ids=input_ids,
        sentence_token_spans=sentence_token_spans,
        layer_idx=layer_idx,
        need_prefix_cache=need_prefix_cache,
    )
    phi = res["phi"]
    w_cpu = w_sap.detach().cpu().float()
    scores = torch.mv(phi, w_cpu).tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sentence_scores": scores,
        "latency_ms": elapsed_ms,
        "prefix_cache": res["prefix_cache"],
        "prefix_len": res["prefix_len"],
    }


@torch.no_grad()
def _forward_middle_layer_attention_matrix(
    model,
    input_ids: list[int],
    middle_layers: list[int] | None = None,
) -> tuple[torch.Tensor, float]:
    if middle_layers is None:
        middle_layers = [6, 7, 8, 9, 10]

    device = next(model.parameters()).device
    cfg = _get_base_config(model)
    layers = _get_decoder_layers(model)
    mid_set = set(middle_layers)

    saved_configs = []
    if layers is not None:
        eager_cfg = copy.copy(cfg)
        eager_cfg._attn_implementation = "eager"
        for l_idx, layer in enumerate(layers):
            saved_configs.append((layer.self_attn, layer.self_attn.config))
            if l_idx in mid_set:
                layer.self_attn.config = eager_cfg
    else:
        prev_impl = getattr(cfg, "_attn_implementation", "sdpa")
        cfg._attn_implementation = "eager"

    t0 = time.perf_counter()
    batch_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model(
        input_ids=batch_ids,
        output_attentions=True,
        use_cache=False,
        logits_to_keep=1,
    )

    if layers is not None:
        for attn_mod, orig_c in saved_configs:
            attn_mod.config = orig_c
    else:
        cfg._attn_implementation = prev_impl

    seq_len = len(input_ids)
    avg_attn = torch.zeros((seq_len, seq_len), dtype=torch.float32, device=device)
    count = 0
    for attn_l in outputs.attentions:
        if attn_l is not None:
            avg_attn = avg_attn + attn_l[0].float().mean(dim=0)
            count += 1
    if count > 0:
        avg_attn = avg_attn / count
    if "mps" in str(device) and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    del outputs
    return avg_attn, elapsed_ms


def _score_from_attention_matrix(
    avg_attn: torch.Tensor,
    sentence_token_spans: list[tuple[int, int]],
) -> tuple[list[float], list[float]]:
    seq_len = avg_attn.shape[0]
    if not sentence_token_spans:
        return [], []

    ctx_start = min(max(sentence_token_spans[0][0], 0), seq_len - 1)
    qa_start = min(max(sentence_token_spans[-1][1], ctx_start + 1), seq_len - 1)

    last_tok_row = avg_attn[-1, :]
    qa_mean_row = avg_attn[qa_start:, :].mean(dim=0)
    raw_token_importance = (0.5 * (last_tok_row + qa_mean_row)).cpu()

    ctx_sub = avg_attn[ctx_start:qa_start, :qa_start]
    raw_scores: list[float] = []
    sink_priors: list[float] = []

    for start, end in sentence_token_spans:
        s_idx = min(max(start, 0), qa_start - 1)
        e_idx = min(max(end, s_idx + 1), qa_start)
        inner_e = e_idx - 1 if (e_idx - s_idx) > 2 else e_idx

        raw_j = float(raw_token_importance[s_idx:inner_e].mean().item())
        raw_scores.append(raw_j)

        after_start = e_idx - ctx_start
        after_end = min(after_start + 128, qa_start - ctx_start)
        if after_end > after_start:
            sink_j = float(
                ctx_sub[after_start:after_end, s_idx:inner_e].mean().item()
            )
        else:
            before_end = max(s_idx - ctx_start, 0)
            if before_end > 0:
                sink_j = float(ctx_sub[:before_end, s_idx:inner_e].mean().item())
            else:
                sink_j = 0.0
        sink_priors.append(sink_j)

    mean_sink = sum(sink_priors) / max(len(sink_priors), 1)
    c_attn_scores = [
        raw_j - 0.5 * (sink_j - mean_sink)
        for raw_j, sink_j in zip(raw_scores, sink_priors)
    ]
    return raw_scores, c_attn_scores


@torch.no_grad()
def compute_attn_1pass_scores(
    model,
    input_ids: list[int],
    sentence_token_spans: list[tuple[int, int]],
    middle_layers: list[int] | None = None,
) -> dict:
    avg_attn, elapsed_ms = _forward_middle_layer_attention_matrix(
        model=model,
        input_ids=input_ids,
        middle_layers=middle_layers,
    )
    raw_scores, c_attn_scores = _score_from_attention_matrix(
        avg_attn, sentence_token_spans
    )
    del avg_attn
    prefix_len = sentence_token_spans[-1][1] if sentence_token_spans else 1
    return {
        "sentence_scores": raw_scores,
        "c_attn_scores": c_attn_scores,
        "latency_ms": elapsed_ms,
        "prefix_len": prefix_len,
    }


@torch.no_grad()
def compute_c_attn_1pass_scores(
    model,
    input_ids: list[int],
    sentence_token_spans: list[tuple[int, int]],
    middle_layers: list[int] | None = None,
) -> dict:
    res = compute_attn_1pass_scores(
        model=model,
        input_ids=input_ids,
        sentence_token_spans=sentence_token_spans,
        middle_layers=middle_layers,
    )
    return {
        "sentence_scores": res["c_attn_scores"],
        "raw_attn_scores": res["sentence_scores"],
        "latency_ms": res["latency_ms"],
        "prefix_len": res["prefix_len"],
    }
