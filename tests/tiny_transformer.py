"""A tiny 2-layer transformer and a word-level tokenizer, built locally for the tests.

It has the same layout as Qwen3 (the layout tools/core/anatomy.py knows), but random weights and
small sizes, so every test runs on the CPU in well under a second and nothing is downloaded.
The model knows nothing: tests check that the tools compute the right thing, not that the
answers make sense.
"""

from contextlib import contextmanager

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

# One token per word. Every word in settings.yaml's demo prompts is here, so demo.py runs too.
WORDS = [
    "<unk>", "<pad>", "<eos>", "user", "assistant",
    "The", "the", "Eiffel", "Tower", "Colosseum", "is", "in", "city", "of",
    "Paris", "Rome", "capital", "France", "Italy", "a", "and",
]

N_LAYERS = 2
N_HEADS = 4
HEAD_DIM = 8
D_MODEL = N_HEADS * HEAD_DIM  # 32, the width of the residual stream
N_NEURONS = 64                # MLP hidden width
VOCAB = len(WORDS)

CLEAN = "The Eiffel Tower is in the city of"
CORRUPT = "The Colosseum is in the city of"

# A minimal chat template: "user <prompt> assistant"
CHAT_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
    "{% if add_generation_prompt %}assistant{% endif %}"
)


def make_tokenizer():
    """Build a tokenizer that splits on spaces and gives each word in WORDS its own id."""
    backend = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>"
    )
    tok.chat_template = CHAT_TEMPLATE
    return tok


def make_model(seed=0):
    """Build a 2-layer Qwen3-style transformer with random (but repeatable) weights, frozen, in eval mode."""
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=D_MODEL,
        intermediate_size=N_NEURONS,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_HEADS,
        head_dim=HEAD_DIM,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        initializer_range=0.3,  # bigger than usual so different inputs give clearly different outputs
        pad_token_id=1,
        bos_token_id=2,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"  # only eager attention returns attention weights
    model = Qwen3ForCausalLM(config).eval()
    model.requires_grad_(False)
    return model


def show(name, value):
    """Print a value so you can look at it in the terminal: a tensor with its shape, anything else as is.

    pytest hides printed text unless you add -s:  .venv/bin/python -m pytest tests -s
    """
    print(f"\n--- {name} ---")
    if isinstance(value, torch.Tensor):
        print(f"shape {tuple(value.shape)}, dtype {value.dtype}")
        torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)
        try:
            print(value.detach().cpu())
        finally:
            torch.set_printoptions(profile="default")  # put torch's normal printing back
    elif isinstance(value, list):
        for item in value:
            print(" ", item)
    else:
        print(value)


def wrap(model, tok):
    """Wrap the plain model with nnsight so its insides can be read and edited inside a trace."""
    from nnsight import TransformersModel

    # device="cpu": otherwise nnsight's pipeline moves the model to the Mac GPU (mps) on its own.
    return TransformersModel(model, tokenizer=tok, task="text-generation", device="cpu")


def ids_of(tok, prompt):
    """Token ids of a prompt, shape [1, seq]."""
    return tok(prompt, return_tensors="pt").input_ids


@torch.no_grad()
def last_logits(model, tok, prompt):
    """Run the plain model with no edits and return the scores for the next word, shape [vocab]."""
    return model(input_ids=ids_of(tok, prompt)).logits[0, -1]


def traced_last_logits(nn_model, prompt, edit=lambda: None):
    """Run the wrapped model, apply `edit` inside the trace, and return the next-word scores, shape [vocab]."""
    with nn_model.trace(prompt):
        edit()
        logits = nn_model.output.logits[0, -1].save()
    return logits


@contextmanager
def input_shapes(module):
    """Record the shape of a module's input every time it runs inside the `with` block.

    A shape's first number is how many copies of a prompt ran together. On the first layer this
    counts the model's runs; on the last layer or lm_head it shows whether a run went all the way.

        with input_shapes(model.model.layers[0]) as runs:
            mlp_ablation(nn_model, CLEAN, paris)
        runs  # [(3, 8, 32)]: one run of 3 copies of the 8-word prompt
    """
    shapes = []
    hook = module.register_forward_pre_hook(lambda m, inputs: shapes.append(tuple(inputs[0].shape)))
    try:
        yield shapes
    finally:
        hook.remove()
