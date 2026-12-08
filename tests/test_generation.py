"""Tests for tools/core/generation.py: text <-> token ids <-> words, and plain generation."""

import warnings

import pytest
import torch

from tiny_transformer import CLEAN, D_MODEL, VOCAB, WORDS, show
from tools.core.anatomy import unembed
from tools.core.generation import decode_residual, encode, generate, same_length_groups, token_id, top_words

# --- encode -------------------------------------------------------------------------------------


def test_encode_gives_one_id_per_word(tok):
    ids = encode(tok, "The Eiffel Tower")
    show('encode("The Eiffel Tower")', ids)
    assert ids.shape == (1, 3)
    assert ids[0].tolist() == [WORDS.index("The"), WORDS.index("Eiffel"), WORDS.index("Tower")]


def test_encode_chat_wraps_the_prompt_as_a_user_turn(tok):
    """With chat=True the template adds "user" before and "assistant" after."""
    ids = encode(tok, "The Eiffel Tower", chat=True)[0].tolist()
    assert ids == [WORDS.index("user")] + encode(tok, "The Eiffel Tower")[0].tolist() + [WORDS.index("assistant")]


def test_encode_unknown_word_becomes_unk(tok):
    assert encode(tok, "banana")[0].tolist() == [WORDS.index("<unk>")]


# --- same_length_groups -------------------------------------------------------------------------


def test_same_length_groups_by_hand(tok):
    """3, 2, 3 and 2 words: positions 0 and 2 go together, then 1 and 3."""
    prompts = ["The Eiffel Tower", "Paris is", "The capital of", "Rome is"]
    assert same_length_groups(tok, prompts) == [[0, 2], [1, 3]]


def test_same_length_groups_holds_at_most_size(tok):
    assert same_length_groups(tok, ["Paris is"] * 5, size=2) == [[0, 1], [2, 3], [4]]


# --- token_id -----------------------------------------------------------------------------------


def test_token_id_of_one_word(tok):
    assert token_id(tok, "Paris") == WORDS.index("Paris")


def test_token_id_single_token_does_not_warn(tok):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        token_id(tok, "Rome")


def test_token_id_two_words_warns_and_keeps_the_first(tok):
    with pytest.warns(UserWarning, match="splits into 2 tokens"):
        assert token_id(tok, "Paris Rome") == WORDS.index("Paris")


# --- top_words ----------------------------------------------------------------------------------


def test_top_words_picks_the_biggest_probabilities(tok):
    probs = torch.zeros(VOCAB)
    probs[WORDS.index("Paris")] = 0.6
    probs[WORDS.index("Rome")] = 0.3
    probs[WORDS.index("city")] = 0.1
    assert top_words(tok, probs, 2) == [("Paris", 0.6), ("Rome", 0.3)]


def test_top_words_returns_n_pairs_most_likely_first(tok):
    probs = torch.rand(VOCAB).softmax(-1)
    result = top_words(tok, probs, 5)
    assert len(result) == 5
    assert [p for _, p in result] == sorted([p for _, p in result], reverse=True)


def test_top_words_rounds_to_four_decimals(tok):
    probs = torch.zeros(VOCAB)
    probs[0] = 0.123456
    assert top_words(tok, probs, 1)[0][1] == 0.1235


# --- decode_residual ----------------------------------------------------------------------------


def test_decode_residual_returns_n_words(model, tok):
    assert len(decode_residual(model, tok, torch.randn(D_MODEL), 3)) == 3


def test_decode_residual_matches_unembed_then_softmax(model, tok):
    v = torch.randn(D_MODEL)
    show("random residual vector", v)
    show("decode_residual: the 4 words it points to", decode_residual(model, tok, v, 4))
    assert decode_residual(model, tok, v, 4) == top_words(tok, unembed(model, v).softmax(-1), 4)


def test_decode_residual_points_to_a_words_own_direction(model, tok, paris):
    """A big step along Paris's row of the head should decode to Paris."""
    v = 50 * model.lm_head.weight[paris]
    assert decode_residual(model, tok, v, 1)[0][0] == "Paris"


# --- generate -----------------------------------------------------------------------------------


def test_generate_greedy_is_repeatable(model, tok):
    assert generate(model, tok, CLEAN, max_new_tokens=5) == generate(model, tok, CLEAN, max_new_tokens=5)


def test_generate_adds_at_most_max_new_tokens(model, tok):
    out = generate(model, tok, CLEAN, max_new_tokens=3)
    show(f"generate after {CLEAN!r}", out)
    assert isinstance(out, str)
    assert len(tok.encode(out)) <= 3


def test_generate_first_word_is_the_top_prediction(model, tok):
    """Greedy: the first new word is the one with the highest score."""
    with torch.no_grad():
        best = model(input_ids=encode(tok, CLEAN)).logits[0, -1].argmax()
    if int(best) == tok.eos_token_id:
        pytest.skip("the tiny model stops at once for this prompt")
    assert generate(model, tok, CLEAN, max_new_tokens=1) == tok.decode(int(best))


def test_generate_with_sampling_runs(model, tok):
    torch.manual_seed(0)
    assert isinstance(generate(model, tok, CLEAN, max_new_tokens=3, temperature=1.0, top_p=0.9), str)
