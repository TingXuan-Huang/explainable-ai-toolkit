"""Tests for tools/input_attribution: attention_patterns.py, saliency.py and integrated_gradients.py."""

import pytest
import torch

from tiny_transformer import CLEAN, D_MODEL, N_HEADS, input_shapes, last_logits, show
from tools.input_attribution.attention_patterns import attention_maps, top_attended_words
from tools.input_attribution.integrated_gradients import integrated_gradients
from tools.input_attribution.saliency import token_saliency

WORDS_IN_CLEAN = CLEAN.split()
SEQ = len(WORDS_IN_CLEAN)

# --- attention_maps -----------------------------------------------------------------------------


def test_attention_maps_tokens_are_the_prompts_words(model, tok):
    tokens, _ = attention_maps(model, tok, CLEAN)
    assert tokens == WORDS_IN_CLEAN


def test_attention_maps_one_map_per_attention_layer(model, tok):
    """Both tiny layers have attention; each map is [n_heads, seq, seq]."""
    _, maps = attention_maps(model, tok, CLEAN)
    assert sorted(maps) == [0, 1]
    assert all(m.shape == (N_HEADS, SEQ, SEQ) for m in maps.values())


def test_attention_maps_rows_add_to_one_and_never_look_ahead(model, tok):
    """Each word's attention is a probability over earlier words only (causal)."""
    _, maps = attention_maps(model, tok, CLEAN)
    show("layer 1, head 0 attention (row = word looking, column = word looked at)", maps[1][0])
    for m in maps.values():
        assert torch.allclose(m.sum(-1), torch.ones(N_HEADS, SEQ), atol=1e-5)
        future = torch.triu(torch.ones(SEQ, SEQ, dtype=torch.bool), diagonal=1)
        assert torch.all(m[:, future] == 0)


# --- top_attended_words -------------------------------------------------------------------------


def hand_made_maps():
    """One layer (5), one head, three words; the last word looks 70% at "Tower"."""
    weights = torch.tensor([[[1.0, 0.0, 0.0],
                             [0.5, 0.5, 0.0],
                             [0.2, 0.7, 0.1]]])  # [n_heads=1, seq=3, seq=3]
    return {5: weights}, ["The", "Tower", "is"]


def test_top_attended_words_by_hand():
    maps, tokens = hand_made_maps()
    assert top_attended_words(maps, tokens, layer=5, head=0, n=2) == [("Tower", 0.7), ("The", 0.2)]


def test_top_attended_words_n_is_capped_at_seq():
    maps, tokens = hand_made_maps()
    assert len(top_attended_words(maps, tokens, layer=5, head=0, n=10)) == 3


def test_top_attended_words_on_the_tiny_model(model, tok):
    tokens, maps = attention_maps(model, tok, CLEAN)
    result = top_attended_words(maps, tokens, layer=1, head=0, n=3)
    assert len(result) == 3
    assert all(word in WORDS_IN_CLEAN for word, _ in result)


# --- token_saliency -----------------------------------------------------------------------------


def test_saliency_one_score_per_input_word(model, tok, paris):
    scores = token_saliency(model, tok, CLEAN, paris)
    show("saliency toward Paris (gradient x input), per word", scores)
    assert [word for word, _ in scores] == WORDS_IN_CLEAN


def test_saliency_no_target_explains_the_top_prediction(model, tok):
    top = int(last_logits(model, tok, CLEAN).argmax())
    assert token_saliency(model, tok, CLEAN) == token_saliency(model, tok, CLEAN, top)


def test_saliency_grad_norm_is_never_negative(model, tok, paris):
    scores = token_saliency(model, tok, CLEAN, paris, method="grad_norm")
    show("saliency toward Paris (gradient norm), per word", scores)
    assert all(score >= 0 for _, score in scores)


def test_saliency_unknown_method_raises(model, tok, paris):
    with pytest.raises(ValueError, match="unknown method"):
        token_saliency(model, tok, CLEAN, paris, method="shap")


def test_saliency_scores_only_the_last_word(model, tok, paris):
    """The output layer runs for the last word alone: the other words' next-word scores are never used."""
    with input_shapes(model.lm_head) as head:
        token_saliency(model, tok, CLEAN, paris)
    assert head == [(1, 1, D_MODEL)]


# --- integrated_gradients -----------------------------------------------------------------------


def test_integrated_gradients_one_score_per_input_word(model, tok, paris):
    scores = integrated_gradients(model, tok, CLEAN, paris)
    show("Integrated Gradients toward Paris, per word", scores)
    assert [word for word, _ in scores] == WORDS_IN_CLEAN


def test_integrated_gradients_scores_add_up_to_the_logprob_gap(model, tok, paris):
    """Completeness: the scores sum to log p(Paris | prompt) - log p(Paris | blank input).

    The blank input is "the" at every position. The default, the pad token, would not do here:
    the tiny model keeps the pad embedding at all zeros, where RMSNorm jumps.
    """
    scores = integrated_gradients(model, tok, CLEAN, paris, steps=512, baseline_id=tok.convert_tokens_to_ids("the"))
    blank = " ".join(["the"] * SEQ)
    gap = (last_logits(model, tok, CLEAN).log_softmax(-1) - last_logits(model, tok, blank).log_softmax(-1))[paris]
    total = sum(score for _, score in scores)
    show("sum of the scores, and the log-probability gap", (round(total, 3), round(gap.item(), 3)))
    assert total == pytest.approx(gap.item(), abs=0.01)


def test_integrated_gradients_no_target_explains_the_top_prediction(model, tok):
    top = int(last_logits(model, tok, CLEAN).argmax())
    assert integrated_gradients(model, tok, CLEAN) == integrated_gradients(model, tok, CLEAN, top)


def test_integrated_gradients_default_baseline_is_the_pad_token(model, tok, paris):
    pad = integrated_gradients(model, tok, CLEAN, paris, baseline_id=tok.pad_token_id)
    assert integrated_gradients(model, tok, CLEAN, paris) == pad


def test_integrated_gradients_scores_only_the_last_word(model, tok, paris):
    """One batch of `steps` points on the path, with the output layer run for the last word alone."""
    with input_shapes(model.lm_head) as head:
        integrated_gradients(model, tok, CLEAN, paris, steps=8)
    assert head == [(8, 1, D_MODEL)]
