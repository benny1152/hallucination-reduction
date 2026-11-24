import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from src.atman import build_causal_atman_mask, build_merlin_morgana_masks
from src.metrics_eif import compute_conditional_eif


def test_causal_atman_mask_causality_and_zero_nan():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(cfg).eval()

    seq_len = 24
    spans = [(4, 9), (9, 15), (15, 20)]
    input_ids = torch.randint(1, 120, (3, seq_len), dtype=torch.long)

    mask = build_causal_atman_mask(
        seq_len=seq_len,
        suppressed_spans_per_batch=[[], [spans[0]], spans],
        dtype=torch.float32,
        device="cpu",
    )
    min_val = torch.finfo(torch.float32).min

    assert mask.shape == (3, 1, seq_len, seq_len)
    for q in range(seq_len):
        assert float(mask[2, 0, q, q].item()) == 0.0
        for k in range(q + 1, seq_len):
            assert float(mask[0, 0, q, k].item()) == min_val

    for q in range(9, seq_len):
        for k in range(4, 9):
            assert float(mask[1, 0, q, k].item()) == min_val

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=mask, use_cache=False)
        probs = torch.softmax(out.logits[:, -1, :], dim=-1)
        assert not torch.isnan(probs).any()

        perturbed_ids = input_ids[1:2].clone()
        perturbed_ids[0, 4:9] = (perturbed_ids[0, 4:9] + 17) % 120 + 1
        out_pert = model(
            input_ids=perturbed_ids,
            attention_mask=mask[1:2],
            use_cache=False,
        )
        assert torch.allclose(out.logits[1:2, -1, :], out_pert.logits[:, -1, :], atol=1e-5)


def test_conditional_eif_boundaries():
    eif_perfect = compute_conditional_eif(1.0, 1.0)
    assert eif_perfect == pytest.approx(1.0, abs=1e-5)

    assert compute_conditional_eif(0.5, 0.5) == 0.0
    assert compute_conditional_eif(0.3, 0.6) == 0.0
    assert compute_conditional_eif(0.0, 0.0) == 0.0

    eif_mid = compute_conditional_eif(0.9, 0.9)
    eif_high = compute_conditional_eif(0.95, 0.95)
    assert 0.0 < eif_mid < eif_high < 1.0


def test_merlin_morgana_sentence_ratios():
    num_sentences = 10
    scores = [0.05 * i for i in range(num_sentences)]
    spans = [(4 * i, 4 * i + 3) for i in range(num_sentences)]
    has_gold = [i == 9 for i in range(num_sentences)]

    for x in (0.0, 0.2, 0.5, 0.6, 1.0):
        expected_k = int(round(x * num_sentences))
        mm = build_merlin_morgana_masks(
            sentence_scores=scores,
            sentence_token_spans=spans,
            mask_ratio_x=x,
            seq_len=45,
            has_gold_answer=has_gold,
            device="cpu",
        )
        assert len(mm["merlin_suppressed_indices"]) == expected_k
        assert len(mm["merlin_kept_indices"]) == num_sentences - expected_k
        assert len(mm["morgana_suppressed_indices"]) == expected_k
        assert len(mm["morgana_kept_indices"]) == num_sentences - expected_k
        assert set(mm["merlin_kept_indices"]).isdisjoint(mm["merlin_suppressed_indices"])
        assert set(mm["morgana_kept_indices"]).isdisjoint(
            mm["morgana_suppressed_indices"]
        )
        if x < 1.0:
            assert 9 in mm["merlin_kept_indices"]
            assert mm["merlin_groundedness"] == 1.0
        if x >= 0.2:
            assert 9 in mm["morgana_suppressed_indices"]
            assert mm["morgana_groundedness"] == 0.0
