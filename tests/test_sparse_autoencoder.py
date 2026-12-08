"""Tests for tools/mechanistic/sparse_autoencoder.py.

Hand-made SAEs with known answers test the arithmetic; vectors built from a few known directions
test that training works; the tiny model tests the functions that run it.
"""

import pytest
import torch

from tiny_transformer import CLEAN, CORRUPT, D_MODEL, input_shapes, show
from tools.core.observations import get_residual
from tools.mechanistic.sparse_autoencoder import (
    SparseAutoencoder,
    collect_residuals,
    latent_words,
    sae_quality,
    top_activations,
    train_sae,
)

PROMPTS = [CLEAN, CORRUPT, "The capital of France is Paris", "The capital of Italy is Rome"]  # 8, 7, 6, 6 words
THREE = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0]])  # 3 vectors of 3 positive numbers


def identity_sae(k):
    """An SAE on 3 numbers whose latents are the 3 numbers themselves (no offsets)."""
    sae = SparseAutoencoder(d_model=3, n_latents=3, k=k)
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.eye(3))
        sae.decoder.weight.copy_(torch.eye(3))
        sae.encoder.bias.zero_()
        sae.decoder.bias.zero_()
    return sae


def built_from_two_of_24_directions(n):
    """n vectors in 16 dimensions, each the sum of 2 of 24 fixed unit directions (sizes 1 to 3), plus an offset."""
    g = torch.Generator().manual_seed(0)
    directions = torch.nn.functional.normalize(torch.randn(24, 16, generator=g), dim=-1)
    sizes = torch.zeros(n, 24)
    for row in sizes:
        row[torch.randperm(24, generator=g)[:2]] = 1 + 2 * torch.rand(2, generator=g)
    return sizes @ directions + 0.5


def random_sae():
    """An untrained SAE for the tiny model's residual stream, the same every time."""
    torch.manual_seed(0)
    return SparseAutoencoder(D_MODEL, n_latents=64, k=8)


def busiest_latent(nn_model, sae):
    """The latent with the largest activation anywhere in PROMPTS after layer 1."""
    return int(sae.encode(collect_residuals(nn_model, PROMPTS, 1)).amax(0).argmax())


# --- SparseAutoencoder ----------------------------------------------------------------------------


def test_encode_by_hand():
    """ReLU drops the negative number, then k=1 keeps only the largest of the rest."""
    assert torch.equal(identity_sae(k=1).encode(torch.tensor([2.0, -1.0, 0.5])), torch.tensor([2.0, 0.0, 0.0]))


def test_encode_keeps_at_most_k_latents_none_negative():
    z = random_sae().encode(torch.randn(10, D_MODEL))
    show("latents on per vector (k = 8)", (z != 0).sum(-1))
    assert z.shape == (10, 64)
    assert ((z != 0).sum(-1) <= 8).all() and (z >= 0).all()


def test_forward_with_every_latent_kept_rebuilds_the_input():
    assert torch.allclose(identity_sae(k=3)(THREE), THREE)


# --- collect_residuals ----------------------------------------------------------------------------


def test_collect_residuals_one_row_per_word_but_the_first(nn_model):
    acts = collect_residuals(nn_model, PROMPTS, layer=1)
    assert acts.shape == (sum(len(p.split()) - 1 for p in PROMPTS), D_MODEL)


def test_collect_residuals_is_each_prompts_residual_stream_in_order(nn_model):
    acts = collect_residuals(nn_model, [CLEAN, CORRUPT], layer=0)
    n = len(CLEAN.split()) - 1
    assert torch.allclose(acts[:n], get_residual(nn_model, CLEAN, 0)[1:], atol=1e-6)
    assert torch.allclose(acts[n:], get_residual(nn_model, CORRUPT, 0)[1:], atol=1e-6)


def test_collect_residuals_batched_prompts_match_one_at_a_time(nn_model):
    """The two 6-word prompts run together; their rows still come out in prompt order."""
    acts = collect_residuals(nn_model, PROMPTS, layer=1)
    one_at_a_time = torch.cat([get_residual(nn_model, p, 1)[1:] for p in PROMPTS])
    assert torch.allclose(acts, one_at_a_time, atol=1e-5)


def test_collect_residuals_runs_prompts_of_the_same_length_together(nn_model, model):
    """Three runs: 8 words, 7 words, then both 6-word prompts; reading after layer 0, none reaches layer 1."""
    with input_shapes(model.model.layers[0]) as runs, input_shapes(model.model.layers[1]) as later:
        collect_residuals(nn_model, PROMPTS, layer=0)
    assert runs == [(1, 8, D_MODEL), (1, 7, D_MODEL), (2, 6, D_MODEL)]
    assert later == []


# --- train_sae ------------------------------------------------------------------------------------


def test_train_sae_rebuilds_vectors_made_of_a_few_directions():
    """k = 2 matches how the vectors were made, so a trained SAE rebuilds most of new ones."""
    torch.manual_seed(0)
    data = built_from_two_of_24_directions(2000)
    sae = train_sae(data[:1500], n_latents=48, k=2)
    quality = sae_quality(sae, data[1500:])
    show("quality on 500 vectors it did not train on", quality)
    assert quality["variance_explained"] > 0.8


def test_train_sae_directions_have_length_one():
    torch.manual_seed(0)
    sae = train_sae(built_from_two_of_24_directions(100), n_latents=32, k=2, steps=5)
    assert torch.allclose(sae.decoder.weight.norm(dim=0), torch.ones(32), atol=1e-5)


def test_train_sae_starts_from_the_average_vector():
    data = built_from_two_of_24_directions(100)
    assert torch.allclose(train_sae(data, n_latents=32, k=2, steps=0).decoder.bias, data.mean(0))


# --- sae_quality ----------------------------------------------------------------------------------


def test_sae_quality_perfect_rebuild():
    """Keeping all 3 latents, the identity SAE rebuilds positive vectors exactly, and every latent fires."""
    assert sae_quality(identity_sae(k=3), THREE) == {"variance_explained": 1.0, "dead_fraction": 0.0}


def test_sae_quality_average_only_explains_nothing():
    """With every latent off, the SAE returns the average vector: nothing explained, every latent dead."""
    sae = identity_sae(k=3)
    with torch.no_grad():
        sae.encoder.bias.fill_(-100.0)
        sae.decoder.bias.copy_(THREE.mean(0))
    assert sae_quality(sae, THREE) == {"variance_explained": 0.0, "dead_fraction": 1.0}


def test_sae_quality_counts_a_latent_that_never_fires():
    """The third number is never positive, so latent 2 never fires: 1 of 3 latents dead."""
    assert sae_quality(identity_sae(k=3), THREE * torch.tensor([1.0, 1.0, -1.0]))["dead_fraction"] == 0.333


# --- top_activations ------------------------------------------------------------------------------


def test_top_activations_strongest_first_and_all_switched_on(nn_model, tok):
    sae = random_sae()
    acts = collect_residuals(nn_model, PROMPTS, 1)
    found = top_activations(tok, sae, PROMPTS, acts, busiest_latent(nn_model, sae), n=5)
    show("(word, prompt, activation) for the busiest latent of an untrained SAE", found)
    sizes = [size for _, _, size in found]
    assert 0 < len(found) <= 5
    assert sizes == sorted(sizes, reverse=True) and all(size > 0 for size in sizes)


def test_top_activations_names_the_right_word(nn_model, tok):
    """The top entry is the word where the latent is largest, found here one prompt at a time."""
    sae = random_sae()
    latent = busiest_latent(nn_model, sae)
    candidates = []
    for p in PROMPTS:
        acts = sae.encode(get_residual(nn_model, p, 1))[:, latent]  # [seq]
        candidates += [(acts[i].item(), p.split()[i], p) for i in range(1, len(acts))]  # every word but the first
    size, word, prompt = max(candidates, key=lambda c: c[0])
    acts = collect_residuals(nn_model, PROMPTS, 1)
    found_word, found_prompt, found_size = top_activations(tok, sae, PROMPTS, acts, latent, n=1)[0]
    assert (found_word, found_prompt) == (word, prompt)
    assert found_size == pytest.approx(size, abs=1e-3)


def test_top_activations_rejects_residuals_from_other_prompts(nn_model, tok):
    acts = collect_residuals(nn_model, PROMPTS[:2], 1)
    with pytest.raises(ValueError, match="collect acts from these prompts"):
        top_activations(tok, random_sae(), PROMPTS, acts, 0, 3)


# --- latent_words ---------------------------------------------------------------------------------


def test_latent_words_a_latent_along_paris_points_at_paris(model, tok, paris):
    """Give latent 0 Paris's unembedding row as its direction: its top word is then Paris."""
    sae = random_sae()
    with torch.no_grad():
        sae.decoder.weight[:, 0] = model.lm_head.weight[paris]
    assert latent_words(model, tok, sae, 0, 1)[0][0] == "Paris"


def test_latent_words_returns_n_words(model, tok):
    assert len(latent_words(model, tok, random_sae(), 5, 3)) == 3
