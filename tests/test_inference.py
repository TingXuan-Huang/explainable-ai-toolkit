"""Tests for model/inference.py.

load_model accepts a local folder, so the tiny model is saved to a temporary folder and loaded from
there: nothing is downloaded.
"""

import pytest
import torch

import model.inference as inference  # binds only `inference`, so the `model` fixture still works
from tiny_transformer import CLEAN, VOCAB, make_model, make_tokenizer, show

# --- load_model ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def saved_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny_model")
    make_model().save_pretrained(folder)
    make_tokenizer().save_pretrained(folder)
    return str(folder)


def test_load_model_from_a_folder_gives_the_same_weights(saved_folder):
    loaded, _ = inference.load_model(saved_folder, device="cpu")
    assert torch.equal(loaded.lm_head.weight, make_model().lm_head.weight)


def test_load_model_on_cpu_defaults_to_float32_and_eval(saved_folder):
    loaded, _ = inference.load_model(saved_folder, device="cpu")
    assert next(loaded.parameters()).dtype == torch.float32
    assert not loaded.training


def test_load_model_respects_a_chosen_dtype(saved_folder):
    loaded, _ = inference.load_model(saved_folder, device="cpu", dtype=torch.float64)
    assert next(loaded.parameters()).dtype == torch.float64


def test_load_model_tokenizer_works(saved_folder):
    _, tok = inference.load_model(saved_folder, device="cpu")
    assert tok.convert_ids_to_tokens(tok("Paris").input_ids) == ["Paris"]


# --- forward_pass -------------------------------------------------------------------------------


def test_forward_pass_greedy_picks_the_highest_score(model, tok):
    out = inference.forward_pass(model, tok, CLEAN, temperature=0)
    best = int(out["logits"][0, -1].argmax())
    assert out["next_token_id"] == best
    assert out["probs"][best] == 1.0 and out["probs"].sum() == 1.0


def test_forward_pass_returns_every_documented_key(model, tok):
    out = inference.forward_pass(model, tok, CLEAN, n_show=3)
    show("next-word probabilities", out["probs"])
    show("top 3 words", out["top"])
    show("picked", out["next_token"])
    assert set(out) == {"input_ids", "logits", "loss", "probs", "top", "next_token_id", "next_token"}
    assert out["logits"].shape == (1, len(CLEAN.split()), VOCAB)
    assert len(out["top"]) == 3
    assert out["loss"] > 0


def test_forward_pass_same_seed_same_token(model, tok):
    a = inference.forward_pass(model, tok, CLEAN, temperature=1.0, seed=42)
    b = inference.forward_pass(model, tok, CLEAN, temperature=1.0, seed=42)
    assert a["next_token_id"] == b["next_token_id"]


def test_forward_pass_top_k_one_keeps_one_word(model, tok):
    out = inference.forward_pass(model, tok, CLEAN, top_k=1)
    assert (out["probs"] > 0).sum() == 1


def test_forward_pass_tiny_top_p_keeps_only_the_best_word(model, tok):
    """The best word alone crosses any p, so it is always kept."""
    out = inference.forward_pass(model, tok, CLEAN, top_p=1e-6)
    assert (out["probs"] > 0).sum() == 1
    assert out["next_token_id"] == int(out["logits"][0, -1].argmax())


def test_forward_pass_repetition_penalty_favours_unseen_words(model, tok):
    """A word from the prompt loses ground against a word that is not in it."""
    seen, unseen = tok.convert_tokens_to_ids("city"), tok.convert_tokens_to_ids("Rome")
    plain = inference.forward_pass(model, tok, CLEAN)["probs"]
    penalised = inference.forward_pass(model, tok, CLEAN, repetition_penalty=2.0)["probs"]
    assert penalised[seen] / penalised[unseen] < plain[seen] / plain[unseen]
