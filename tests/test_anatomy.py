"""Tests for tools/core/anatomy.py: finding the parts of the model."""

from types import SimpleNamespace

import torch

from tiny_transformer import D_MODEL, HEAD_DIM, N_HEADS, N_LAYERS, N_NEURONS, VOCAB, make_model, show
from tools.core.anatomy import (
    final_norm_scale,
    get_head_outputs,
    get_layer,
    get_mlp,
    get_neurons,
    model_spec,
    n_layers,
    norm_gain,
    text_model,
    unembed,
    unembed_row,
)


def fake_model(n_layers, layer_types=None):
    """A stand-in with only a config, for model_spec tests that need a layout the tiny model lacks."""
    cfg = SimpleNamespace(num_hidden_layers=n_layers, num_attention_heads=8, layer_types=layer_types)
    cfg.get_text_config = lambda: cfg
    return SimpleNamespace(config=cfg)


# --- text_model ---------------------------------------------------------------------------------


def test_text_model_is_model_dot_model_for_qwen3(model):
    """A text-only model (Qwen3 layout) keeps its layers at model.model."""
    assert text_model(model) is model.model


def test_text_model_finds_language_model_for_qwen35():
    """A multimodal model (Qwen3.5 layout) keeps them at model.model.language_model."""
    decoder = object()
    m = SimpleNamespace(model=SimpleNamespace(language_model=decoder))
    assert text_model(m) is decoder


def test_text_model_works_on_the_nnsight_wrapper(nn_model, model):
    """The wrapped model gives a handle on the same module."""
    assert text_model(nn_model)._module is model.model


# --- model_spec ---------------------------------------------------------------------------------


def test_model_spec_of_tiny_model(model):
    """2 layers, 4 heads, and both layers use full attention."""
    assert model_spec(model) == {"n_layers": 2, "n_heads": 4, "attention_layers": [0, 1]}


def test_model_spec_hybrid_model_lists_only_full_attention_layers():
    """In a hybrid model (like Qwen3.5) only the full-attention layers are listed."""
    types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2
    assert model_spec(fake_model(8, types))["attention_layers"] == [3, 7]


def test_model_spec_without_layer_types_means_all_full_attention():
    """A config with no layer_types is treated as full attention everywhere."""
    assert model_spec(fake_model(3, None))["attention_layers"] == [0, 1, 2]


# --- n_layers -----------------------------------------------------------------------------------


def test_n_layers_counts_two(model):
    assert n_layers(model) == N_LAYERS


def test_n_layers_same_for_wrapper(nn_model):
    assert n_layers(nn_model) == N_LAYERS


# --- get_layer ----------------------------------------------------------------------------------


def test_get_layer_returns_that_layer(model):
    assert get_layer(model, 0) is model.model.layers[0]
    assert get_layer(model, 1) is model.model.layers[1]


def test_get_layer_minus_one_is_the_last_layer(model):
    assert get_layer(model, -1) is model.model.layers[N_LAYERS - 1]


# --- get_mlp ------------------------------------------------------------------------------------


def test_get_mlp_returns_the_layers_mlp(model):
    assert get_mlp(model, 1) is model.model.layers[1].mlp


def test_get_mlp_output_has_residual_width(model):
    """An MLP maps [batch, seq, d_model] back to [batch, seq, d_model]."""
    out = get_mlp(model, 0)(torch.randn(1, 3, D_MODEL))
    assert out.shape == (1, 3, D_MODEL)


# --- get_neurons --------------------------------------------------------------------------------


def test_get_neurons_is_down_proj(model):
    assert get_neurons(model, 0) is model.model.layers[0].mlp.down_proj


def test_get_neurons_weight_shape_is_d_model_by_n_neurons(model):
    assert get_neurons(model, 0).weight.shape == (D_MODEL, N_NEURONS)


# --- get_head_outputs ---------------------------------------------------------------------------


def test_get_head_outputs_is_o_proj(model):
    assert get_head_outputs(model, 1) is model.model.layers[1].self_attn.o_proj


def test_get_head_outputs_input_holds_every_head(model):
    """o_proj's input is n_heads slices of head_dim, side by side."""
    assert get_head_outputs(model, 0).in_features == N_HEADS * HEAD_DIM


# --- unembed ------------------------------------------------------------------------------------


def test_unembed_gives_one_score_per_word(model):
    assert unembed(model, torch.randn(D_MODEL)).shape == (VOCAB,)


def test_unembed_works_on_a_batch(model):
    assert unembed(model, torch.randn(5, D_MODEL)).shape == (5, VOCAB)


def test_unembed_is_final_norm_then_head(model):
    h = torch.randn(D_MODEL)
    expected = model.lm_head(model.model.norm(h))
    show("residual vector h", h)
    show("unembed(h): one score per word", unembed(model, h))
    assert torch.allclose(unembed(model, h), expected)


# --- norm_gain ----------------------------------------------------------------------------------


def test_norm_gain_has_residual_width(model):
    assert norm_gain(model).shape == (D_MODEL,)


def test_norm_gain_of_untrained_norm_is_ones(model):
    """A fresh RMSNorm starts with weight = 1, so it multiplies by 1."""
    assert torch.allclose(norm_gain(model), torch.ones(D_MODEL), atol=1e-4)


def test_norm_gain_reads_a_changed_weight():
    """Set every gain to 2 (on a private copy) and norm_gain reads 2."""
    m = make_model()
    m.model.norm.weight.fill_(2.0)
    show("norm_gain after setting the weight to 2", norm_gain(m))
    assert torch.allclose(norm_gain(m), torch.full((D_MODEL,), 2.0), atol=1e-4)


# --- final_norm_scale ---------------------------------------------------------------------------


def test_final_norm_scale_by_hand():
    """RMS of [3, 4] is sqrt((9 + 16) / 2) = sqrt(12.5), so the scale is 1 / sqrt(12.5)."""
    assert torch.isclose(final_norm_scale(torch.tensor([3.0, 4.0])), torch.tensor(12.5).rsqrt())


def test_final_norm_scale_of_all_twos_is_one_half():
    assert torch.isclose(final_norm_scale(torch.full((D_MODEL,), 2.0)), torch.tensor(0.5))


def test_final_norm_scale_shrinks_when_vector_grows():
    """Making the vector 10x longer makes the scale 10x smaller."""
    h = torch.randn(D_MODEL)
    assert torch.isclose(final_norm_scale(10 * h), final_norm_scale(h) / 10)


# --- unembed_row --------------------------------------------------------------------------------


def test_unembed_row_has_residual_width(model, paris):
    assert unembed_row(model, paris).shape == (D_MODEL,)


def test_unembed_row_is_head_row_times_gain(model, paris):
    assert torch.allclose(unembed_row(model, paris), model.lm_head.weight[paris] * norm_gain(model))


def test_unembed_row_predicts_the_score(model, paris):
    """The promise in the docstring: row . h x final_norm_scale(h) is the word's score."""
    h = torch.randn(D_MODEL)
    predicted = unembed_row(model, paris) @ h * final_norm_scale(h)
    show("unembed_row for Paris", unembed_row(model, paris))
    show("predicted Paris score vs real Paris score", (predicted.item(), unembed(model, h)[paris].item()))
    assert torch.isclose(predicted, unembed(model, h)[paris], atol=1e-4)
