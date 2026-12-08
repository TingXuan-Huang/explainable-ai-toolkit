"""Tests for tools/causal/steering.py."""

import pytest
import torch

from tiny_transformer import CORRUPT, D_MODEL, input_shapes, show, traced_last_logits
from tools.causal.steering import pick_steer_layer, scale_sweep, steer, steer_generate, steering_vector
from tools.core.anatomy import unembed_row
from tools.core.generation import generate, top_words
from tools.core.observations import get_residual

# --- steering_vector ----------------------------------------------------------------------------


def test_steering_vector_has_residual_width(nn_model):
    assert steering_vector(nn_model, "Paris", "Rome", 0).shape == (D_MODEL,)


def test_steering_vector_is_positive_minus_negative(nn_model):
    expected = get_residual(nn_model, "Paris", 1)[-1] - get_residual(nn_model, "Rome", 1)[-1]
    show("steering vector Paris - Rome after layer 1", steering_vector(nn_model, "Paris", "Rome", 1))
    assert torch.allclose(steering_vector(nn_model, "Paris", "Rome", 1), expected, atol=1e-5)


def test_steering_vector_from_a_prompt_to_itself_is_zero(nn_model):
    assert torch.allclose(steering_vector(nn_model, "Paris", "Paris", 0), torch.zeros(D_MODEL), atol=1e-6)


# --- pick_steer_layer ---------------------------------------------------------------------------


def test_pick_steer_layer_by_hand():
    """Scores go from -5 to -0.5; halfway is -2.75; layer 2 (-1.0) is the first to reach it."""
    assert pick_steer_layer([-5.0, -4.0, -1.0, -0.5], 0.5) == 2


def test_pick_steer_layer_fraction_zero_is_the_first_layer():
    assert pick_steer_layer([-5.0, -4.0, -1.0, -0.5], 0.0) == 0


def test_pick_steer_layer_fraction_one_is_the_best_layer():
    assert pick_steer_layer([-5.0, -0.5, -1.0, -0.5], 1.0) == 1  # the first layer with the best score


# --- steer --------------------------------------------------------------------------------------


def test_steer_with_scale_zero_is_the_normal_prediction(nn_model, tok):
    normal = top_words(tok, traced_last_logits(nn_model, CORRUPT).softmax(-1), 3)
    assert steer(nn_model, tok, CORRUPT, torch.randn(D_MODEL), 0, 0.0, 3) == normal


def test_steer_returns_n_words(nn_model, tok):
    assert len(steer(nn_model, tok, CORRUPT, torch.randn(D_MODEL), 1, 1.0, 4)) == 4


def test_steer_hard_toward_paris_makes_paris_the_top_word(nn_model, model, tok, paris):
    """Push the last layer's residual far along the direction that raises Paris's score."""
    toward_paris = unembed_row(model, paris)
    show("top 3 words, not steered", steer(nn_model, tok, CORRUPT, toward_paris, 1, 0.0, 3))
    show("top 3 words, steered toward Paris x 100", steer(nn_model, tok, CORRUPT, toward_paris, 1, 100.0, 3))
    assert steer(nn_model, tok, CORRUPT, toward_paris, 1, 100.0, 1)[0][0] == "Paris"


# --- scale_sweep --------------------------------------------------------------------------------


def test_scale_sweep_keeps_the_scales_in_order(nn_model, tok):
    sweep = scale_sweep(nn_model, tok, CORRUPT, torch.randn(D_MODEL), 0, [4.0, 1.0, 2.0], 2)
    assert [scale for scale, _ in sweep] == [4.0, 1.0, 2.0]


def test_scale_sweep_each_entry_is_a_steer_call(nn_model, tok):
    v = torch.randn(D_MODEL)
    for scale, words in scale_sweep(nn_model, tok, CORRUPT, v, 0, [0.5, 3.0], 3):
        assert words == steer(nn_model, tok, CORRUPT, v, 0, scale, 3)


def test_scale_sweep_is_one_run_of_a_copy_per_scale(nn_model, model, tok):
    with input_shapes(model.model.layers[0]) as runs:
        scale_sweep(nn_model, tok, CORRUPT, torch.randn(D_MODEL), 0, [1.0, 2.0, 4.0], 2)
    assert runs == [(3, len(CORRUPT.split()), D_MODEL)]


# --- steer_generate -----------------------------------------------------------------------------


def test_steer_generate_with_scale_zero_matches_plain_generate(nn_model, model, tok):
    v = torch.randn(D_MODEL)
    steered = steer_generate(nn_model, tok, CORRUPT, v, 0, 0.0, max_new_tokens=4)
    assert steered == generate(model, tok, CORRUPT, max_new_tokens=4)


def test_steer_generate_hard_toward_paris_says_paris(nn_model, model, tok, paris):
    text = steer_generate(nn_model, tok, CORRUPT, unembed_row(model, paris), 1, 100.0, max_new_tokens=3)
    show("steered generation", text)
    assert text.split() == ["Paris"] * 3


@pytest.mark.parametrize("n", [1, 3])
def test_steer_generate_adds_at_most_max_new_tokens(nn_model, tok, n):
    text = steer_generate(nn_model, tok, CORRUPT, torch.randn(D_MODEL), 0, 1.0, max_new_tokens=n)
    assert len(tok.encode(text)) <= n
