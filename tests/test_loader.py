"""Tests for tools/core/loader.py.

load_model normally downloads Qwen3.5 from the Hub. Here the two download calls are swapped
(with pytest's monkeypatch) for functions that hand back the tiny model, so nothing is downloaded.
"""

import warnings
from types import SimpleNamespace

import pytest
import torch

import tools.core.loader as loader
from tiny_transformer import CLEAN, D_MODEL, N_LAYERS, last_logits, make_model

# --- get_device ---------------------------------------------------------------------------------


def test_get_device_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert loader.get_device() == "cuda"


def test_get_device_uses_mps_when_there_is_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert loader.get_device() == "mps"


def test_get_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert loader.get_device() == "cpu"


# --- load_model ---------------------------------------------------------------------------------


@pytest.fixture
def fake_hub(monkeypatch, tok):
    """Make load_model 'download' a fresh tiny model instead of a real checkpoint."""
    tiny = make_model()
    tiny.train().requires_grad_(True)  # undo make_model's freezing, to see that load_model does it
    processor = SimpleNamespace(tokenizer=tok)
    monkeypatch.setattr(loader.AutoProcessor, "from_pretrained", lambda name, revision=None: processor)
    monkeypatch.setattr(loader.AutoModelForMultimodalLM, "from_pretrained", lambda name, **kwargs: tiny)
    return tiny, processor


def load(dtype="float32"):
    return loader.load_model("tiny", None, dtype, "eager", False, device="cpu")


def test_load_model_returns_model_tokenizer_and_processor(fake_hub, tok):
    tiny, processor = fake_hub
    assert load() == (tiny, tok, processor)


def test_load_model_freezes_the_model(fake_hub):
    model, _, _ = load()
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())


def test_load_model_warns_when_dtype_differs(fake_hub):
    """Ask for float16 but the fake hands back float32: load_model should say so."""
    with pytest.warns(UserWarning, match="weights loaded as"):
        load(dtype="float16")


def test_load_model_no_warning_when_dtype_matches(fake_hub):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(dtype="float32")


# --- describe -----------------------------------------------------------------------------------


def test_describe_reads_the_sizes(model):
    facts = loader.describe(model, "abc123")
    assert facts["n_layers"] == N_LAYERS
    assert facts["d_model"] == D_MODEL
    assert facts["class"] == "Qwen3ForCausalLM"


def test_describe_no_revision_says_latest(model):
    assert loader.describe(model, None)["revision"] == "latest"


def test_describe_records_dtype_device_and_versions(model):
    facts = loader.describe(model, None)
    assert facts["dtype"] == "torch.float32"
    assert facts["device"] == "cpu"
    assert facts["torch"] == torch.__version__


# --- to_nnsight ---------------------------------------------------------------------------------


def test_to_nnsight_passes_model_and_processor_to_the_wrapper(monkeypatch, model):
    """Swap nnsight's wrapper for a recorder and check what to_nnsight hands it."""
    import nnsight

    calls = []
    monkeypatch.setattr(nnsight, "TransformersModel", lambda *args, **kwargs: calls.append((args, kwargs)))
    processor = object()
    loader.to_nnsight(model, processor)
    assert calls == [((model,), {"processor": processor, "task": "image-text-to-text"})]


# --- _next_word ---------------------------------------------------------------------------------


def test_next_word_is_the_top_prediction(nn_model, model, tok):
    expected = tok.decode(int(last_logits(model, tok, CLEAN).argmax()))
    assert loader._next_word(nn_model, tok, CLEAN) == expected


def test_next_word_returns_a_string(nn_model, tok):
    assert isinstance(loader._next_word(nn_model, tok, "Paris"), str)
