"""Tests for tools/mechanistic/circuit_tracing.py.

attribution_patching is a first-order estimate, so it is checked against a tiny real patch (where
first order is exact) and against full single-part patches (where it is only close). patch_circuit
is checked against facts that must hold and against a patch done by hand on the plain model.
"""

import pytest
import torch

from tiny_transformer import (
    CLEAN,
    CORRUPT,
    D_MODEL,
    HEAD_DIM,
    N_HEADS,
    N_LAYERS,
    ids_of,
    input_shapes,
    last_logits,
    show,
)
from tools.core.anatomy import get_head_outputs, get_mlp
from tools.core.observations import get_residual, logprob_target, logprob_trace
from tools.mechanistic.circuit_tracing import _last_word_outputs, attribution_patching, patch_circuit

ROUNDING = 1.5e-3  # results are rounded to 3 decimals
EVERY_PART = [("head", layer, head) for layer in range(N_LAYERS) for head in range(N_HEADS)] + [
    ("mlp", layer) for layer in range(N_LAYERS)
]


def nudged_logprob(nn_model, spec, part, eps, paris):
    """log p(Paris) on the corrupt prompt with one part's last-word output moved eps of the way to its clean value."""
    clean = _last_word_outputs(nn_model, spec, CLEAN)
    with nn_model.trace(CORRUPT):
        if part[0] == "mlp":
            out = get_mlp(nn_model, part[1]).output
            out[0, -1] = out[0, -1] + eps * (clean["mlp", part[1]] - out[0, -1])
        else:
            _, layer, head = part
            cols = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
            o_proj = get_head_outputs(nn_model, layer)
            acts = o_proj.input.clone()
            acts[0, -1, cols] = acts[0, -1, cols] + eps * (clean["attn", layer][cols] - acts[0, -1, cols])
            o_proj.input = acts
        lp = logprob_trace(nn_model, paris)
    return lp.item()


# --- _last_word_outputs ---------------------------------------------------------------------------


def test_last_word_outputs_every_attention_layer_and_mlp_in_forward_order(nn_model, spec):
    assert list(_last_word_outputs(nn_model, spec, CLEAN)) == [("attn", 0), ("mlp", 0), ("attn", 1), ("mlp", 1)]


def test_last_word_outputs_add_up_to_the_residual_stream(nn_model, model, tok, spec):
    """The last word's final residual is its embedding plus what every attention layer and MLP
    wrote, so these outputs are all the parts there are to patch."""
    outputs = _last_word_outputs(nn_model, spec, CLEAN)
    with torch.no_grad():
        total = model.model.embed_tokens(ids_of(tok, CLEAN))[0, -1]
        for layer in range(N_LAYERS):
            total = total + model.model.layers[layer].self_attn.o_proj(outputs["attn", layer]) + outputs["mlp", layer]
    assert torch.allclose(total, get_residual(nn_model, CLEAN, N_LAYERS - 1)[-1], atol=1e-4)


# --- attribution_patching -------------------------------------------------------------------------


def test_attribution_patching_scores_every_head_and_mlp_once_biggest_first(nn_model, spec, paris):
    scores = attribution_patching(nn_model, spec, CLEAN, CORRUPT, paris)
    show("(part, estimated rise in log p(Paris) on the corrupt prompt), biggest first", scores)
    assert sorted(part for part, _ in scores) == sorted(EVERY_PART)
    estimates = [estimate for _, estimate in scores]
    assert estimates == sorted(estimates, reverse=True)


def test_attribution_patching_a_prompt_with_itself_estimates_zero(nn_model, spec, paris):
    assert all(estimate == 0 for _, estimate in attribution_patching(nn_model, spec, CLEAN, CLEAN, paris))


def test_attribution_patching_matches_a_tiny_real_patch(nn_model, spec, paris):
    """For a tiny step toward the clean value first order is exact: the change in log p(Paris),
    divided by the step, is the estimate. This checks the gradient itself."""
    eps = 1e-3
    base = logprob_target(nn_model, CORRUPT, paris)
    estimates = dict(attribution_patching(nn_model, spec, CLEAN, CORRUPT, paris))
    for part in [("mlp", 0), ("mlp", 1), ("head", 0, 3), ("head", 1, 2)]:
        slope = (nudged_logprob(nn_model, spec, part, eps, paris) - base) / eps
        assert slope == pytest.approx(estimates[part], abs=0.01), part


def test_attribution_patching_tracks_real_single_part_patches(nn_model, spec, paris):
    """A full patch is beyond first order, so the estimates are only close, but they should
    still track the real effect of patching each part alone."""
    scores = attribution_patching(nn_model, spec, CLEAN, CORRUPT, paris)
    gap = logprob_target(nn_model, CLEAN, paris) - logprob_target(nn_model, CORRUPT, paris)
    real = [patch_circuit(nn_model, spec, CLEAN, CORRUPT, paris, [part]) * gap for part, _ in scores]
    show("(part, estimate, real rise from patching it alone)",
         [(part, estimate, round(r, 3)) for (part, estimate), r in zip(scores, real)])
    assert torch.corrcoef(torch.tensor([[estimate for _, estimate in scores], real]))[0, 1] > 0.9


def test_attribution_patching_only_the_corrupt_run_reaches_the_output_layer(nn_model, model, spec, paris):
    """The clean run only supplies values, so it stops before the output layer."""
    with input_shapes(model.lm_head) as head:
        attribution_patching(nn_model, spec, CLEAN, CORRUPT, paris)
    assert head == [(1, len(CORRUPT.split()), D_MODEL)]


# --- patch_circuit --------------------------------------------------------------------------------


def test_patch_circuit_every_part_brings_the_clean_answer_back(nn_model, spec, paris):
    """Both prompts end in "of", so with every head and MLP patched the last word's residual
    stream is the clean one (see test_last_word_outputs_add_up_to_the_residual_stream)."""
    assert patch_circuit(nn_model, spec, CLEAN, CORRUPT, paris, EVERY_PART) == pytest.approx(1.0, abs=ROUNDING)


def test_patch_circuit_with_no_parts_changes_nothing(nn_model, spec, paris):
    assert patch_circuit(nn_model, spec, CLEAN, CORRUPT, paris, []) == 0.0


def test_patch_circuit_is_two_runs(nn_model, model, spec, paris):
    """The clean prompt, then two copies of the corrupt prompt: one unchanged, one patched."""
    with input_shapes(model.model.layers[0]) as runs:
        patch_circuit(nn_model, spec, CLEAN, CORRUPT, paris, [("mlp", 1), ("head", 0, 2)])
    assert runs == [(1, len(CLEAN.split()), D_MODEL), (2, len(CORRUPT.split()), D_MODEL)]


def test_patch_circuit_one_head_matches_a_patch_by_hand(nn_model, model, tok, spec, paris):
    """Copy head 2 of layer 1 at the last word from the clean run into the corrupt run, on the
    plain model with PyTorch hooks, and compare the share of the gap it closes."""
    o_proj = model.model.layers[1].self_attn.o_proj
    cols = slice(2 * HEAD_DIM, 3 * HEAD_DIM)
    caught = {}
    hook = o_proj.register_forward_pre_hook(lambda module, inputs: caught.update(clean=inputs[0][0, -1].clone()))
    try:
        last_logits(model, tok, CLEAN)
    finally:
        hook.remove()

    def swap_in_clean_head(module, inputs):
        acts = inputs[0].clone()
        acts[0, -1, cols] = caught["clean"][cols]
        return (acts,)

    hook = o_proj.register_forward_pre_hook(swap_in_clean_head)
    try:
        patched = last_logits(model, tok, CORRUPT).log_softmax(-1)[paris].item()
    finally:
        hook.remove()
    low, high = logprob_target(nn_model, CORRUPT, paris), logprob_target(nn_model, CLEAN, paris)
    share = patch_circuit(nn_model, spec, CLEAN, CORRUPT, paris, [("head", 1, 2)])
    assert share == pytest.approx((patched - low) / (high - low), abs=ROUNDING)
