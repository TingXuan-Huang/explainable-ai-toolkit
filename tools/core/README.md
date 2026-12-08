# tools/core

The building blocks every method in `tools/` uses: loading the model, finding its parts, reading and
editing activations, and converting between text, token ids and probabilities. Nothing here is an
interpretability method itself. Settings (`settings.py`, `settings.yaml`) live in the project folder,
not here.

## Modules

| Module | Job | Functions |
|---|---|---|
| [loader.py](loader.py) | Load the checkpoint and wrap it for nnsight | `get_device`, `load_model`, `describe`, `to_nnsight` |
| [anatomy.py](anatomy.py) | Where things live inside the model; the only module that knows the layer layout | `text_model`, `model_spec`, `n_layers`, `get_layer`, `get_mlp`, `get_neurons`, `get_head_outputs`, `unembed`, `norm_gain`, `final_norm_scale`, `unembed_row` |
| [observations.py](observations.py) | Read values from a run: unedited, or once per edit you pass in | `logprob_trace`, `logprob_target`, `logprob_each_edit`, `get_residual`, `get_residual_all_layers`, `get_activations` |
| [interventions.py](interventions.py) | Edit values during a run | `mlp_switch`, `neurons_switch`, `head_switch`, `set_residual`, `add_to_residual` |
| [generation.py](generation.py) | Text ↔ token ids ↔ words, and unedited text generation | `encode`, `same_length_groups`, `token_id`, `top_words`, `decode_residual`, `generate` |

Dependencies only point downward: `observations`, `interventions` and `generation` use `anatomy`;
`loader` uses nothing else in core.

## Two handles on one model

`load_model` returns the plain Hugging Face model; `to_nnsight` wraps it. Both share the same weights.

| Handle | Type | Use it for |
|---|---|---|
| `model` | `transformers.PreTrainedModel` | Plain forward passes, gradients (saliency), `generate`, `decode_residual` |
| `nn_model` | `nnsight.TransformersModel` | Anything that reads or edits the inside of a run: `observations`, `interventions` |

Functions in `anatomy.py` accept either.

## Rules for traces

Reading or editing inside a run happens in a `with nn_model.trace(prompt):` block.

- **Functions whose docstring says "call this inside a trace"** (`logprob_trace` and everything in
  `interventions.py`) do not run the model. They act on the run in progress.
- **Other `observations` functions run their own trace.** Each call is one forward pass. To read many
  layers, use `get_residual_all_layers` (one pass) rather than looping over `get_residual`.
- **Reads stop the run early.** `get_residual`, `get_residual_all_layers` and `get_activations` call
  `tracer.stop()` after their read, so the later layers and the output layer never run.
- **Many edits of one prompt run as one batch.** `logprob_each_edit` gives each edit its own copy of the
  prompt and runs the copies together (nnsight's `tracer.invoke`, up to 32 at a time). Inside an
  invoke, edits and reads touch only that copy, so the functions in `interventions.py` work unchanged.
- **Edit in forward order:** earlier layers before later ones, and edits before the reads that should
  see them.
- **Only saved values survive the block.** Call `.save()` (or `nnsight.save(...)`) on anything you need
  afterwards, then `.item()` or use it as a tensor.

```python
with nn_model.trace(prompt):
    mlp_switch(nn_model, layer=10)                # edit first
    lp = logprob_trace(nn_model, target_id)       # then read the edited result
print(lp.item())
```

## Shapes

Given one prompt, a function runs it alone and drops the batch dimension from what it returns.
`get_residual` and `get_residual_all_layers` also take a list of prompts with the same number of
tokens (group them with `same_length_groups`); the list runs as one batch, with no padding, and the
result keeps a first dimension for the prompts.

| Name | Meaning |
|---|---|
| `seq` | Number of tokens in the prompt; position `-1` is the last one |
| `d_model` | Width of the residual stream |
| `n_neurons` | MLP hidden width (`intermediate_size`) |
| `vocab` | Vocabulary size |

| Value | Shape |
|---|---|
| `get_residual(...)` | `[seq, d_model]`; `[n_prompts, seq, d_model]` for a list of prompts |
| `get_residual_all_layers(...)` | `[n_layers, seq, d_model]`; `[n_prompts, n_layers, seq, d_model]` for a list |
| `get_activations(...)` | `[seq, n_neurons]`, the input to `down_proj`: `SiLU(gate_proj(x)) * up_proj(x)` |
| `encode(...)` | `[1, seq]` token ids |
| `unembed(m, h)` | `h` is `[..., d_model]`, result is `[..., vocab]` |

## Example

Run from the project folder:

```python
from settings import load_settings
from tools.core.generation import generate, token_id
from tools.core.loader import load_model, to_nnsight
from tools.core.observations import get_residual_all_layers, logprob_target

s = load_settings()
model, tok, processor = load_model(
    s["model"]["name"], s["model"]["revision"],
    dtype=s["loading"]["dtype"],
    attn_implementation=s["loading"]["attn_implementation"],
    use_kernels=s["loading"]["use_kernels"],
)
nn_model = to_nnsight(model, processor)

prompt = "The capital of France is"
print(generate(model, tok, prompt, max_new_tokens=5))
print(logprob_target(nn_model, prompt, token_id(tok, " Paris")))
hs = get_residual_all_layers(nn_model, prompt)    # [n_layers, seq, d_model]
```

To check that loading works, run `python -m tools.core.loader` from the project folder.

## Limits

- Only multimodal checkpoints such as Qwen3.5 load (`AutoModelForMultimodalLM`, transformers ≥ 5).
  Text-only Qwen3 is a TODO in `loader.py`.
- Everything here addresses the text decoder only; `anatomy.py` knows the Qwen3 and Qwen3.5 layouts.
- `token_id` uses only the first token of a word that splits into several, and warns when it does.
- Tested only on a tiny random 2-layer model ([tests/](../../tests)), not yet on Qwen3.5. Those tests
  confirm that helpers like `logprob_trace` work when called inside a trace.
