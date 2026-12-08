"""Tests for tools/representation: logit_lens.py, direct_effect.py and probing.py."""

import itertools

import pytest
import torch

from tiny_transformer import CLEAN, CORRUPT, D_MODEL, N_LAYERS, N_NEURONS, input_shapes, last_logits, show
from tools.core.anatomy import final_norm_scale, get_neurons, unembed_row
from tools.core.observations import get_activations, get_residual
from tools.representation.direct_effect import neuron_direct_effect
from tools.representation.logit_lens import logit_lens
from tools.representation.probing import (
    last_word_residuals,
    probe_accuracy,
    probe_each_layer,
    train_probe,
    train_probes,
)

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


# --- last_word_residuals ------------------------------------------------------------------------

PROMPTS = [CLEAN, "The capital of France is", CORRUPT, "The capital of Italy is"]  # 8, 5, 7 and 5 words


def test_last_word_residuals_shape(nn_model):
    assert last_word_residuals(nn_model, PROMPTS).shape == (len(PROMPTS), N_LAYERS, D_MODEL)


def test_last_word_residuals_are_each_prompts_last_word(nn_model):
    residuals = last_word_residuals(nn_model, PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        for layer in range(N_LAYERS):
            assert torch.allclose(residuals[i, layer], get_residual(nn_model, prompt, layer)[-1], atol=1e-5)


def test_last_word_residuals_runs_prompts_of_the_same_length_together(nn_model, model):
    """Three runs: the 8-word prompt, the two 5-word prompts together, the 7-word prompt."""
    with input_shapes(model.model.layers[0]) as runs:
        last_word_residuals(nn_model, PROMPTS)
    assert runs == [(1, 8, D_MODEL), (2, 5, D_MODEL), (1, 7, D_MODEL)]


# --- train_probe --------------------------------------------------------------------------------


def two_sides_of_a_plane():
    """400 points, class 1 on one side of a fixed plane. Like a real residual stream, the
    dimensions differ in size by 1000x and sit far from 0."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 8, generator=g) * torch.logspace(-1, 2, 8) + 50
    side = x @ torch.randn(8, generator=g)
    return x, (side > side.median()).long().tolist()


def test_train_probe_separates_two_sides_of_a_plane():
    torch.manual_seed(0)
    x, labels = two_sides_of_a_plane()
    probe = train_probe(x[:300], labels[:300])
    train_acc, test_acc = probe_accuracy(probe, x[:300], labels[:300]), probe_accuracy(probe, x[300:], labels[300:])
    show("probe accuracy on its training points, then on 100 new ones", (train_acc, test_acc))
    assert train_acc > 0.95 and test_acc > 0.9


def test_train_probe_reads_raw_activations():
    """Trained on single numbers around 100, class 1 above 100. It trains on centred, scaled
    numbers, so this only passes if that is folded back into the weights correctly."""
    torch.manual_seed(0)
    x = torch.cat([torch.linspace(90, 99, 10), torch.linspace(101, 110, 10)])[:, None]
    probe = train_probe(x, [0] * 10 + [1] * 10, lr=0.01)  # one number needs bigger steps than a residual stream
    assert probe_accuracy(probe, torch.tensor([[92.0], [97.0], [103.0], [108.0]]), [0, 0, 1, 1]) == 1.0


def test_train_probe_one_row_per_class():
    torch.manual_seed(0)
    probe = train_probe(torch.randn(30, D_MODEL), [0, 1, 2] * 10, steps=10)
    assert isinstance(probe, torch.nn.Linear) and probe.weight.shape == (3, D_MODEL)


# --- train_probes -------------------------------------------------------------------------------


def test_train_probes_together_match_training_each_alone():
    """Two probes trained at once (on the points, and on the points reversed and doubled) come out
    as if each had been trained alone from the same random start."""
    x, labels = two_sides_of_a_plane()
    both = torch.stack([x, x.flip(-1) * 2], dim=1)  # [400, 2 probes, 8]
    torch.manual_seed(0)
    together = train_probes(both, labels, steps=200)
    torch.manual_seed(0)
    alone = [train_probe(both[:, j], labels, steps=200) for j in range(2)]
    for a, b in zip(together, alone):
        assert torch.allclose(a.weight, b.weight, rtol=1e-4, atol=1e-6)
        assert torch.allclose(a.bias, b.bias, rtol=1e-4, atol=1e-6)


# --- probe_accuracy -----------------------------------------------------------------------------


def test_probe_accuracy_by_hand():
    """A probe that picks the larger of two numbers gets 3 of these 4 right."""
    probe = torch.nn.Linear(2, 2)
    with torch.no_grad():
        probe.weight.copy_(torch.eye(2))
        probe.bias.zero_()
    x = torch.tensor([[2.0, 1.0], [0.0, 3.0], [5.0, 4.0], [1.0, 2.0]])
    assert probe_accuracy(probe, x, [0, 1, 1, 1]) == 0.75


def test_probe_accuracy_on_its_own_predictions_is_one():
    probe = torch.nn.Linear(D_MODEL, 3)
    x = torch.randn(20, D_MODEL)
    assert probe_accuracy(probe, x, probe(x).argmax(-1).tolist()) == 1.0


# --- probe_each_layer ---------------------------------------------------------------------------


def test_probe_each_layer_one_accuracy_per_layer(nn_model):
    torch.manual_seed(0)
    accs = probe_each_layer(nn_model, [CLEAN, CORRUPT], [0, 1], [CLEAN, CORRUPT], [0, 1])
    assert len(accs) == N_LAYERS and all(0 <= a <= 1 for a in accs)


def test_probe_each_layer_tells_which_word_a_prompt_ends_on(nn_model):
    """Each prompt is a two-word start ending in Paris (0) or Rome (1); test starts are never trained on.

    The last word's own embedding stays in its residual stream at every layer, but here it is
    small (length about 1.5 of 24 to 34), so the probe needs many prompts to find it: with 6 it
    fits them all and still fails on new ones.
    """
    torch.manual_seed(0)
    words = ["The", "the", "city", "of", "is", "in", "a", "and", "capital"]
    starts = [" ".join(pair) for pair in itertools.product(words, repeat=2)]  # 81 starts
    train, test = [s for i, s in enumerate(starts) if i % 4], starts[::4]       # 60 and 21

    def ending(group):
        return [s + " Paris" for s in group] + [s + " Rome" for s in group], [0] * len(group) + [1] * len(group)

    accs = probe_each_layer(nn_model, *ending(train), *ending(test))
    show("test accuracy per layer, ends in Paris or Rome (chance is 0.5)", accs)
    assert all(acc > 0.7 for acc in accs)  # 0.93 and 0.83 here; mixed-up labels or layers give about 0.5
