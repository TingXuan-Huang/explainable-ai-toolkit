"""Tests for tools/core/interventions.py: editing values during a run.

The main trick: switching something off during a run must give the same answer as a copy of the
model whose weights for that part are set to zero. Neither Qwen3 MLPs nor o_proj have a bias, so
zero weights mean zero output.
"""

import copy

import torch

from tiny_transformer import CLEAN, CORRUPT, D_MODEL, HEAD_DIM, last_logits, show, traced_last_logits
from tools.core.anatomy import unembed
from tools.core.interventions import add_to_residual, head_switch, mlp_switch, neurons_switch, set_residual
from tools.core.observations import get_residual


def same(a, b):
    return torch.allclose(a, b, atol=1e-5)


# --- mlp_switch ---------------------------------------------------------------------------------


def test_mlp_switch_equals_zeroing_the_mlp_weights(nn_model, model, tok):
    zeroed = copy.deepcopy(model)
    zeroed.model.layers[1].mlp.down_proj.weight.zero_()
    edited = traced_last_logits(nn_model, CLEAN, lambda: mlp_switch(nn_model, 1))
    assert same(edited, last_logits(zeroed, tok, CLEAN))


def test_mlp_switch_changes_the_prediction(nn_model, model, tok):
    edited = traced_last_logits(nn_model, CLEAN, lambda: mlp_switch(nn_model, 0))
    show("next-word scores, normal run", last_logits(model, tok, CLEAN))
    show("next-word scores, layer 0 MLP switched off", edited)
    assert not same(edited, last_logits(model, tok, CLEAN))


def test_mlp_switch_does_not_change_the_weights(nn_model, model):
    """The edit lives only inside the run; the real weights are untouched afterwards."""
    before = model.model.layers[0].mlp.down_proj.weight.clone()
    traced_last_logits(nn_model, CLEAN, lambda: mlp_switch(nn_model, 0))
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, before)


# --- neurons_switch -----------------------------------------------------------------------------


def test_neurons_switch_equals_zeroing_those_neurons_weights(nn_model, model, tok):
    """Neuron k writes through column k of down_proj; zero columns 3 and 10."""
    zeroed = copy.deepcopy(model)
    zeroed.model.layers[0].mlp.down_proj.weight[:, [3, 10]] = 0
    edited = traced_last_logits(nn_model, CLEAN, lambda: neurons_switch(nn_model, 0, [3, 10]))
    assert same(edited, last_logits(zeroed, tok, CLEAN))


def test_neurons_switch_with_no_neurons_changes_nothing(nn_model, model, tok):
    edited = traced_last_logits(nn_model, CLEAN, lambda: neurons_switch(nn_model, 0, []))
    assert same(edited, last_logits(model, tok, CLEAN))


# --- head_switch --------------------------------------------------------------------------------


def test_head_switch_equals_zeroing_that_heads_slice_of_o_proj(nn_model, model, tok, spec):
    """Head 2 is columns 16..24 of o_proj (head_dim = 8)."""
    zeroed = copy.deepcopy(model)
    zeroed.model.layers[1].self_attn.o_proj.weight[:, 2 * HEAD_DIM:3 * HEAD_DIM] = 0
    edited = traced_last_logits(nn_model, CLEAN, lambda: head_switch(nn_model, 1, [2], spec["n_heads"]))
    assert same(edited, last_logits(zeroed, tok, CLEAN))


def test_head_switch_with_no_heads_changes_nothing(nn_model, model, tok, spec):
    edited = traced_last_logits(nn_model, CLEAN, lambda: head_switch(nn_model, 0, [], spec["n_heads"]))
    assert same(edited, last_logits(model, tok, CLEAN))


def test_head_switch_different_heads_give_different_answers(nn_model, spec):
    head0 = traced_last_logits(nn_model, CLEAN, lambda: head_switch(nn_model, 0, [0], spec["n_heads"]))
    head1 = traced_last_logits(nn_model, CLEAN, lambda: head_switch(nn_model, 0, [1], spec["n_heads"]))
    assert not same(head0, head1)


# --- set_residual -------------------------------------------------------------------------------


def test_set_residual_to_its_own_value_changes_nothing(nn_model, model, tok):
    own = get_residual(nn_model, CLEAN, 0)[-1]
    edited = traced_last_logits(nn_model, CLEAN, lambda: set_residual(nn_model, 0, -1, own))
    assert same(edited, last_logits(model, tok, CLEAN))


def test_set_residual_at_last_layer_copies_the_other_prompts_answer(nn_model, model, tok):
    """After the last layer, the last word's residual alone decides the next word's scores."""
    other = get_residual(nn_model, CORRUPT, 1)[-1]
    edited = traced_last_logits(nn_model, CLEAN, lambda: set_residual(nn_model, 1, -1, other))
    assert same(edited, last_logits(model, tok, CORRUPT))


# --- add_to_residual ----------------------------------------------------------------------------


def test_add_to_residual_with_scale_zero_changes_nothing(nn_model, model, tok):
    v = torch.randn(D_MODEL)
    edited = traced_last_logits(nn_model, CLEAN, lambda: add_to_residual(nn_model, 0, v, scale=0.0))
    assert same(edited, last_logits(model, tok, CLEAN))


def test_add_to_residual_at_last_layer_by_hand(nn_model, model):
    """Adding 3 x v after the last layer: scores = unembed(old residual + 3 v)."""
    v = torch.randn(D_MODEL)
    before = get_residual(nn_model, CLEAN, 1)[-1]
    edited = traced_last_logits(nn_model, CLEAN, lambda: add_to_residual(nn_model, 1, v, scale=3.0))
    show("last word's residual before the edit", before)
    show("vector v that gets added 3 times", v)
    show("next-word scores after the edit", edited)
    with torch.no_grad():
        assert same(edited, unembed(model, before + 3.0 * v))
