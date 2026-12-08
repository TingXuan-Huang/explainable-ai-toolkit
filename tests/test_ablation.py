"""Tests for tools/causal/ablation.py.

Each ablation result is compared with a copy of the model whose weights for that part are zeroed
(see test_interventions.py for why that is the same thing). Results are rounded to 3 decimals,
so comparisons allow 0.001. Each scan runs its copies of the prompt as one batch, which the
`_is_one_run` tests check.
"""

import copy

import pytest
import torch

from tiny_transformer import CLEAN, D_MODEL, HEAD_DIM, N_HEADS, N_LAYERS, input_shapes, last_logits, show
from tools.causal.ablation import (
    ablate_group,
    head_ablation,
    mlp_ablation,
    neuron_ablation_scan,
    top_neurons,
)
from tools.core.observations import logprob_target

ROUNDING = 1.5e-3
SEQ = len(CLEAN.split())  # one token per word


def logprob(model, tok, target_id):
    return last_logits(model, tok, CLEAN).log_softmax(-1)[target_id].item()


# --- mlp_ablation -------------------------------------------------------------------------------


def test_mlp_ablation_one_number_per_layer(nn_model, paris):
    assert len(mlp_ablation(nn_model, CLEAN, paris)) == N_LAYERS


def test_mlp_ablation_is_one_run(nn_model, model, paris):
    """One copy of the prompt per layer, plus one unedited copy to compare with."""
    with input_shapes(model.model.layers[0]) as runs:
        mlp_ablation(nn_model, CLEAN, paris)
    assert runs == [(N_LAYERS + 1, SEQ, D_MODEL)]


def test_mlp_ablation_matches_zeroed_copies(nn_model, model, tok, paris):
    base = logprob(model, tok, paris)
    changes = mlp_ablation(nn_model, CLEAN, paris)
    show("change in log p(Paris) with each layer's MLP off", changes)
    for layer in range(N_LAYERS):
        zeroed = copy.deepcopy(model)
        zeroed.model.layers[layer].mlp.down_proj.weight.zero_()
        assert changes[layer] == pytest.approx(logprob(zeroed, tok, paris) - base, abs=ROUNDING)


# --- head_ablation ------------------------------------------------------------------------------


def test_head_ablation_one_number_per_head(nn_model, spec, paris):
    assert len(head_ablation(nn_model, spec, CLEAN, 0, paris)) == N_HEADS


def test_head_ablation_is_one_run(nn_model, model, spec, paris):
    with input_shapes(model.model.layers[0]) as runs:
        head_ablation(nn_model, spec, CLEAN, 1, paris)
    assert runs == [(N_HEADS + 1, SEQ, D_MODEL)]


def test_head_ablation_matches_zeroed_copies(nn_model, model, tok, spec, paris):
    base = logprob(model, tok, paris)
    changes = head_ablation(nn_model, spec, CLEAN, 1, paris)
    show("change in log p(Paris) with each layer 1 head off", changes)
    for head in range(N_HEADS):
        zeroed = copy.deepcopy(model)
        zeroed.model.layers[1].self_attn.o_proj.weight[:, head * HEAD_DIM:(head + 1) * HEAD_DIM] = 0
        assert changes[head] == pytest.approx(logprob(zeroed, tok, paris) - base, abs=ROUNDING)


def test_head_ablation_rejects_a_layer_without_heads(nn_model, paris):
    """Pretend only layer 0 has full attention: asking for layer 1 is an error."""
    spec_hybrid = {"n_heads": N_HEADS, "attention_layers": [0]}
    with pytest.raises(ValueError, match="no standard attention heads"):
        head_ablation(nn_model, spec_hybrid, CLEAN, 1, paris)


# --- top_neurons --------------------------------------------------------------------------------


def test_top_neurons_by_hand():
    """Neuron 1 peaks at |-5|, neuron 0 at 2, neuron 2 at 0.3."""
    acts = torch.tensor([[0.1, -5.0, 0.3],
                         [2.0, 0.2, -0.1]])  # [seq=2, n_neurons=3]
    assert top_neurons(acts, 2) == [1, 0]


def test_top_neurons_uses_size_not_sign():
    """A strongly negative neuron counts as strongly firing."""
    acts = torch.tensor([[-9.0, 1.0]])
    assert top_neurons(acts, 1) == [0]


def test_top_neurons_returns_n_different_neurons():
    result = top_neurons(torch.randn(4, 64), 10)
    assert len(result) == 10 and len(set(result)) == 10


# --- ablate_group -------------------------------------------------------------------------------


def test_ablate_group_of_nobody_is_the_normal_logprob(nn_model, paris):
    assert abs(ablate_group(nn_model, CLEAN, 0, [], paris) - logprob_target(nn_model, CLEAN, paris)) < 1e-5


def test_ablate_group_matches_zeroed_copy(nn_model, model, tok, paris):
    zeroed = copy.deepcopy(model)
    zeroed.model.layers[1].mlp.down_proj.weight[:, [0, 5, 7]] = 0
    assert abs(ablate_group(nn_model, CLEAN, 1, [0, 5, 7], paris) - logprob(zeroed, tok, paris)) < 1e-5


# --- neuron_ablation_scan -----------------------------------------------------------------------


def test_neuron_ablation_scan_covers_every_neuron_given(nn_model, paris):
    scan = neuron_ablation_scan(nn_model, CLEAN, 0, [4, 9, 20], paris)
    assert sorted(n for n, _ in scan) == [4, 9, 20]


def test_neuron_ablation_scan_is_one_run(nn_model, model, paris):
    with input_shapes(model.model.layers[0]) as runs:
        neuron_ablation_scan(nn_model, CLEAN, 0, [4, 9, 20], paris)
    assert runs == [(4, SEQ, D_MODEL)]


def test_neuron_ablation_scan_biggest_drop_first(nn_model, paris):
    scan = neuron_ablation_scan(nn_model, CLEAN, 0, list(range(8)), paris)
    show("(neuron, change in log p(Paris)) for layer 0 neurons 0-7, biggest drop first", scan)
    changes = [change for _, change in scan]
    assert changes == sorted(changes)


def test_neuron_ablation_scan_each_value_is_ablate_group_minus_base(nn_model, paris):
    base = logprob_target(nn_model, CLEAN, paris)
    for neuron, change in neuron_ablation_scan(nn_model, CLEAN, 1, [2, 3], paris):
        assert change == pytest.approx(ablate_group(nn_model, CLEAN, 1, [neuron], paris) - base, abs=ROUNDING)
