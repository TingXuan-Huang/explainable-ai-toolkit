"""Tests for tools/representation: logit_lens.py and direct_effect.py."""


import pytest

from tiny_transformer import CLEAN, D_MODEL, N_LAYERS, N_NEURONS, input_shapes, last_logits, show
from tools.core.anatomy import final_norm_scale, get_neurons, unembed_row
from tools.core.observations import get_activations, get_residual
from tools.representation.direct_effect import neuron_direct_effect
from tools.representation.logit_lens import logit_lens

# --- logit_lens ---------------------------------------------------------------------------------


def test_logit_lens_one_row_per_layer_in_order(nn_model, tok):
    rows = logit_lens(nn_model, tok, CLEAN)
    show("logit lens (layer, top word, probability)", rows)
    assert [layer for layer, _, _ in rows] == list(range(N_LAYERS))


def test_logit_lens_last_layer_is_the_real_prediction(nn_model, model, tok):
    """Decoding the final residual is exactly what the model itself does."""
    probs = last_logits(model, tok, CLEAN).softmax(-1)
    _, word, prob = logit_lens(nn_model, tok, CLEAN)[-1]
    assert word == tok.decode(int(probs.argmax()))
    assert prob == pytest.approx(probs.max().item(), abs=1e-4)


def test_logit_lens_probabilities_are_between_zero_and_one(nn_model, tok):
    assert all(0 < prob <= 1 for _, _, prob in logit_lens(nn_model, tok, CLEAN))


def test_logit_lens_is_one_run_then_one_pass_through_the_output_layer(nn_model, model, tok):
    """The run stops before the model's own output layer; the lens then sends every layer's
    vector through it together."""
    with input_shapes(model.model.layers[0]) as runs, input_shapes(model.lm_head) as head:
        logit_lens(nn_model, tok, CLEAN)
    assert runs == [(1, len(CLEAN.split()), D_MODEL)]
    assert head == [(N_LAYERS, D_MODEL)]


# --- neuron_direct_effect -----------------------------------------------------------------------


def test_direct_effect_returns_n_neurons_strongest_first(model, nn_model, paris):
    result = neuron_direct_effect(model, nn_model, CLEAN, 0, paris, 5)
    show("(neuron, direct push toward Paris) in layer 0, strongest first", result)
    effects = [effect for _, effect in result]
    assert len(result) == 5
    assert effects == sorted(effects, reverse=True)


def test_direct_effect_neurons_are_valid_and_different(model, nn_model, paris):
    neurons = [n for n, _ in neuron_direct_effect(model, nn_model, CLEAN, 1, paris, 10)]
    assert len(set(neurons)) == 10
    assert all(0 <= n < N_NEURONS for n in neurons)


def test_direct_effect_top_neuron_matches_the_formula(model, nn_model, paris):
    """effect = activation x (output direction . Paris direction) x final norm scale."""
    layer = 1
    neuron, effect = neuron_direct_effect(model, nn_model, CLEAN, layer, paris, 1)[0]
    act = get_activations(nn_model, CLEAN, layer)[-1, neuron]
    push = unembed_row(model, paris) @ get_neurons(model, layer).weight[:, neuron]
    scale = final_norm_scale(get_residual(nn_model, CLEAN, N_LAYERS - 1)[-1])
    assert effect == pytest.approx((act * push * scale).item(), abs=1.5e-3)


def test_direct_effect_is_one_run_stopped_before_the_output_layer(model, nn_model, paris):
    with input_shapes(model.model.layers[0]) as runs, input_shapes(model.lm_head) as head:
        neuron_direct_effect(model, nn_model, CLEAN, 0, paris, 5)
    assert len(runs) == 1 and head == []
