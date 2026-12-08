"""Tests for tools/causal/patching.py."""

import pytest

from tiny_transformer import CLEAN, CORRUPT, D_MODEL, N_LAYERS, input_shapes, show
from tools.causal.patching import activation_patching
from tools.core.interventions import set_residual
from tools.core.observations import get_residual_all_layers, logprob_target, logprob_trace

ROUNDING = 1.5e-3  # scores are rounded to 3 decimals


def test_patching_one_score_per_layer(nn_model, paris):
    assert len(activation_patching(nn_model, CLEAN, CORRUPT, paris)) == N_LAYERS


def test_patching_the_last_layer_gives_the_clean_answer(nn_model, paris):
    """After the last layer, the last word's residual alone decides the answer,
    so transplanting it turns the corrupt run into the clean one."""
    scores = activation_patching(nn_model, CLEAN, CORRUPT, paris)
    show("log p(Paris) on the corrupt prompt after patching each layer", scores)
    show("log p(Paris) on the clean prompt", logprob_target(nn_model, CLEAN, paris))
    assert scores[-1] == pytest.approx(logprob_target(nn_model, CLEAN, paris), abs=ROUNDING)


def test_patching_a_prompt_into_itself_changes_nothing(nn_model, paris):
    clean = logprob_target(nn_model, CLEAN, paris)
    for score in activation_patching(nn_model, CLEAN, CLEAN, paris):
        assert score == pytest.approx(clean, abs=ROUNDING)


def test_patching_each_layer_matches_a_patch_done_alone(nn_model, paris):
    """The corrupt copies run as one batch; each must get only its own layer's patch."""
    clean = get_residual_all_layers(nn_model, CLEAN)[:, -1]
    scores = activation_patching(nn_model, CLEAN, CORRUPT, paris)
    for layer in range(N_LAYERS):
        with nn_model.trace(CORRUPT):
            set_residual(nn_model, layer, -1, clean[layer])
            lp = logprob_trace(nn_model, paris)
        assert scores[layer] == pytest.approx(lp.item(), abs=ROUNDING)


def test_patching_is_two_runs(nn_model, model, paris):
    """The clean prompt, stopped before the output layer, then one copy of the corrupt prompt per layer."""
    corrupt_seq = len(CORRUPT.split())
    with input_shapes(model.model.layers[0]) as runs, input_shapes(model.lm_head) as head:
        activation_patching(nn_model, CLEAN, CORRUPT, paris)
    assert runs == [(1, len(CLEAN.split()), D_MODEL), (N_LAYERS, corrupt_seq, D_MODEL)]
    assert head == [(N_LAYERS, corrupt_seq, D_MODEL)]
