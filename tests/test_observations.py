"""Tests for tools/core/observations.py: reading values from a run, unedited or once per edit.

Each result from nnsight is checked against the plain model run without nnsight, or against the
same read done one prompt or one edit at a time.
"""

import copy
from functools import partial

import pytest
import torch

from tiny_transformer import (
    CLEAN,
    CORRUPT,
    D_MODEL,
    N_LAYERS,
    N_NEURONS,
    ids_of,
    input_shapes,
    last_logits,
    show,
)
from tools.core.interventions import mlp_switch
from tools.core.observations import (
    get_activations,
    get_residual,
    get_residual_all_layers,
    logprob_each_edit,
    logprob_target,
    logprob_trace,
)

SEQ = len(CLEAN.split())  # one token per word
SAME_LENGTH = [CLEAN, "The Colosseum is in the city of Rome"]  # 8 words each, so they can run as one batch

# --- logprob_target -----------------------------------------------------------------------------


def test_logprob_target_matches_the_plain_model(nn_model, model, tok, paris):
    expected = last_logits(model, tok, CLEAN).log_softmax(-1)[paris].item()
    assert abs(logprob_target(nn_model, CLEAN, paris) - expected) < 1e-5


def test_logprob_target_is_a_negative_float(nn_model, paris):
    lp = logprob_target(nn_model, CLEAN, paris)
    show("log p(Paris) for the clean prompt", lp)
    assert isinstance(lp, float)
    assert lp <= 0  # a probability is at most 1, so its log is at most 0


def test_logprob_target_differs_between_prompts(nn_model, paris):
    assert logprob_target(nn_model, CLEAN, paris) != logprob_target(nn_model, CORRUPT, paris)


# --- logprob_trace (called inside a trace) ------------------------------------------------------


def test_logprob_trace_inside_a_trace_matches_logprob_target(nn_model, paris):
    with nn_model.trace(CLEAN):
        lp = logprob_trace(nn_model, paris)
    assert abs(lp.item() - logprob_target(nn_model, CLEAN, paris)) < 1e-5


def test_logprob_trace_probabilities_of_all_words_add_to_one(nn_model, tok):
    """exp(log p) summed over every word in the vocabulary is 1."""
    total = 0.0
    for word_id in range(len(tok)):
        with nn_model.trace(CLEAN):
            lp = logprob_trace(nn_model, word_id)
        total += lp.exp().item()
    assert abs(total - 1) < 1e-4


# --- logprob_each_edit --------------------------------------------------------------------------


def switched_off_logprob(model, tok, layer, target_id):
    """log p(target) on CLEAN from a copy of the plain model with one layer's MLP zeroed."""
    zeroed = copy.deepcopy(model)
    zeroed.model.layers[layer].mlp.down_proj.weight.zero_()
    return last_logits(zeroed, tok, CLEAN).log_softmax(-1)[target_id].item()


def test_logprob_each_edit_with_no_edit_is_the_normal_logprob(nn_model, paris):
    [lp] = logprob_each_edit(nn_model, CLEAN, paris, [lambda: None])
    assert abs(lp - logprob_target(nn_model, CLEAN, paris)) < 1e-5


def test_logprob_each_edit_matches_a_zeroed_copy(nn_model, model, tok, paris):
    [lp] = logprob_each_edit(nn_model, CLEAN, paris, [partial(mlp_switch, nn_model, 0)])
    assert abs(lp - switched_off_logprob(model, tok, 0, paris)) < 1e-5


def test_logprob_each_edit_each_copy_sees_only_its_own_edit(nn_model, model, tok, paris):
    """Three copies in one batch, the middle one edited: an edit leaking into the others would show."""
    normal = logprob_target(nn_model, CLEAN, paris)
    lps = logprob_each_edit(nn_model, CLEAN, paris, [lambda: None, partial(mlp_switch, nn_model, 1), lambda: None])
    show("log p(Paris): unedited, layer 1's MLP off, unedited", lps)
    assert lps == pytest.approx([normal, switched_off_logprob(model, tok, 1, paris), normal], abs=1e-5)


def test_logprob_each_edit_runs_the_copies_in_batches(nn_model, model, paris):
    """5 edits in batches of 2: three runs of 2, 2 and 1 copies, with the same results as one batch of 5."""
    edits = [lambda: None, partial(mlp_switch, nn_model, 0), partial(mlp_switch, nn_model, 1)] + [lambda: None] * 2
    with input_shapes(model.model.layers[0]) as runs:
        in_twos = logprob_each_edit(nn_model, CLEAN, paris, edits, batch_size=2)
    assert runs == [(2, SEQ, D_MODEL), (2, SEQ, D_MODEL), (1, SEQ, D_MODEL)]
    assert in_twos == pytest.approx(logprob_each_edit(nn_model, CLEAN, paris, edits), abs=1e-5)


# --- get_residual -------------------------------------------------------------------------------


def test_get_residual_shape_is_seq_by_d_model(nn_model):
    residual = get_residual(nn_model, CLEAN, 0)
    show("residual stream after layer 0 (one row per word)", residual)
    assert residual.shape == (SEQ, D_MODEL)


def test_get_residual_matches_huggingface_hidden_states(nn_model, model, tok):
    """Hugging Face's hidden_states[1] is the residual stream after layer 0."""
    with torch.no_grad():
        hidden = model(input_ids=ids_of(tok, CLEAN), output_hidden_states=True).hidden_states
    assert torch.allclose(get_residual(nn_model, CLEAN, 0), hidden[1][0], atol=1e-5)


def test_get_residual_differs_between_layers(nn_model):
    assert not torch.allclose(get_residual(nn_model, CLEAN, 0), get_residual(nn_model, CLEAN, 1))


def test_get_residual_stops_after_its_layer(nn_model, model):
    """Neither the later layer nor the output layer runs."""
    with input_shapes(model.model.layers[1]) as later, input_shapes(model.lm_head) as head:
        get_residual(nn_model, CLEAN, 0)
    assert later == [] and head == []


def test_get_residual_of_a_list_is_one_run_with_each_prompts_rows(nn_model, model):
    with input_shapes(model.model.layers[0]) as runs:
        both = get_residual(nn_model, SAME_LENGTH, 1)
    assert runs == [(2, SEQ, D_MODEL)]
    assert both.shape == (2, SEQ, D_MODEL)
    for row, prompt in zip(both, SAME_LENGTH):
        assert torch.allclose(row, get_residual(nn_model, prompt, 1), atol=1e-5)


# --- get_residual_all_layers --------------------------------------------------------------------


def test_get_residual_all_layers_shape(nn_model):
    every = get_residual_all_layers(nn_model, CLEAN)
    show("last word's residual after each layer (one row per layer)", every[:, -1])
    assert every.shape == (N_LAYERS, SEQ, D_MODEL)


def test_get_residual_all_layers_matches_one_layer_at_a_time(nn_model):
    """Same values as calling get_residual once per layer."""
    every = get_residual_all_layers(nn_model, CLEAN)
    for layer in range(N_LAYERS):
        assert torch.allclose(every[layer], get_residual(nn_model, CLEAN, layer), atol=1e-5)


def test_get_residual_all_layers_stops_before_the_output_layer(nn_model, model):
    with input_shapes(model.lm_head) as head:
        get_residual_all_layers(nn_model, CLEAN)
    assert head == []


def test_get_residual_all_layers_of_a_list_is_each_prompts_residuals(nn_model):
    both = get_residual_all_layers(nn_model, SAME_LENGTH)
    assert both.shape == (2, N_LAYERS, SEQ, D_MODEL)
    for row, prompt in zip(both, SAME_LENGTH):
        assert torch.allclose(row, get_residual_all_layers(nn_model, prompt), atol=1e-5)


# --- get_activations ----------------------------------------------------------------------------


def test_get_activations_shape_is_seq_by_n_neurons(nn_model):
    acts = get_activations(nn_model, CLEAN, 0)
    show("layer 0 neuron activations at the last word", acts[-1])
    assert acts.shape == (SEQ, N_NEURONS)


def test_get_activations_is_the_input_to_down_proj(nn_model, model, tok):
    """Catch down_proj's input in the plain model with a PyTorch hook and compare."""
    caught = {}
    hook = model.model.layers[1].mlp.down_proj.register_forward_pre_hook(
        lambda module, inputs: caught.update(acts=inputs[0][0].clone())
    )
    try:
        with torch.no_grad():
            model(input_ids=ids_of(tok, CLEAN))
    finally:
        hook.remove()
    assert torch.allclose(get_activations(nn_model, CLEAN, 1), caught["acts"], atol=1e-5)


def test_get_activations_differ_between_layers(nn_model):
    assert not torch.allclose(get_activations(nn_model, CLEAN, 0), get_activations(nn_model, CLEAN, 1))


def test_get_activations_stops_after_its_layer(nn_model, model):
    with input_shapes(model.model.layers[1]) as later, input_shapes(model.lm_head) as head:
        get_activations(nn_model, CLEAN, 0)
    assert later == [] and head == []
