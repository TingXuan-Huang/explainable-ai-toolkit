"""Shared test setup: pytest runs this file first and hands these fixtures to any test that names them.

Run every test from the project folder with:  python -m pytest tests
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the project folder, so `import tools` works

from tiny_transformer import make_model, make_tokenizer, wrap  # noqa: E402

from tools.core.anatomy import model_spec  # noqa: E402


@pytest.fixture(scope="session")
def tok():
    """The tiny word-level tokenizer."""
    return make_tokenizer()


@pytest.fixture(scope="session")
def model():
    """The tiny 2-layer transformer (plain Hugging Face model). Shared: tests must not change its weights.

    A test that needs to change weights builds its own copy with make_model() or copy.deepcopy(model).
    """
    return make_model()


@pytest.fixture(scope="session")
def nn_model(model, tok):
    """The same tiny model wrapped with nnsight (shares the weights of `model`)."""
    return wrap(model, tok)


@pytest.fixture(scope="session")
def spec(model):
    """model_spec of the tiny model: 2 layers, 4 heads, both layers full attention."""
    return model_spec(model)


@pytest.fixture(scope="session")
def paris(tok):
    """Token id of "Paris", the target word in most tests."""
    return tok.convert_tokens_to_ids("Paris")
