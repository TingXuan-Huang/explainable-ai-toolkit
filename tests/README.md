# tests

Every function in `tools/`, `settings.py` and `model/inference.py` gets 2–4 small tests, run on a
tiny 2-layer transformer instead of Qwen3.5. Nothing is downloaded, and the whole suite takes a second or two on the CPU.

```bash
.venv/bin/python -m pytest tests          # everything
.venv/bin/python -m pytest tests/test_anatomy.py -v   # one file, one line per test
```

## Seeing the vectors

Many tests call `show(name, value)` (in [tiny_transformer.py](tiny_transformer.py)) to print what they
computed: residual vectors, activations, attention maps, scores, steering results. pytest hides printed
text unless you add `-s`:

```bash
.venv/bin/python -m pytest tests -s                      # everything, with printouts
.venv/bin/python -m pytest tests/test_steering.py -s -v  # one file, with test names and printouts
.venv/bin/python -m pytest tests -s -k residual          # only tests with "residual" in the name
```

To print something in your own test: `from tiny_transformer import show`, then `show("my vector", v)`.

## The tiny model

[tiny_transformer.py](tiny_transformer.py) builds it: Qwen3's architecture (the layout
`tools/core/anatomy.py` expects) with 2 layers, 4 heads, a residual width of 32, 64 MLP neurons and random weights.
The tokenizer gives every word its own id, so `"The Eiffel Tower"` is exactly 3 tokens. The model knows
nothing, so the tests check that each tool *computes the right thing*, not that its answer is sensible.

[conftest.py](conftest.py) hands every test the same `model`, `tok`, `nn_model` (nnsight wrapper), `spec`
and `paris` (the token id of "Paris").

## How the tests check results

| Idea | Example |
|---|---|
| Small hand-made input with a known answer | `top_neurons` on a 2×3 tensor; `final_norm_scale([3, 4]) = 1/sqrt(12.5)` |
| Compare with the plain model run without nnsight | `logprob_target` = `log_softmax` of the plain model's last logits |
| Switching off a part = zeroing its weights in a copy | `mlp_switch(layer 1)` gives the same logits as a copy with `down_proj.weight = 0` |
| Facts that must hold | the last layer of the logit lens is the real prediction; patching the last layer restores the clean answer; Integrated Gradients scores add up to the log-probability gap |
| Made-up data with a known answer | a probe separates points on two sides of a plane; an SAE rebuilds vectors made of 2 of 24 directions |
| A tiny real edit vs a gradient estimate | `attribution_patching` = the change in log p from moving one part 0.1% of the way to its clean value, divided by 0.1% |
| Batched = one at a time | each copy in `logprob_each_edit`'s batch sees only its own edit; `activation_patching`'s batched layers match patching each layer alone; `train_probes` = `train_probe` on each layer |
| Counting the model's runs | `input_shapes` (in [tiny_transformer.py](tiny_transformer.py)) records a module's input every time it runs: `mlp_ablation` is one run of 3 copies; `get_residual` never reaches the output layer |

## Files

| File | Tests |
|---|---|
| test_settings.py | `load_settings` |
| test_anatomy.py | everything in `tools/core/anatomy.py` |
| test_generation.py | `encode`, `same_length_groups`, `token_id`, `top_words`, `decode_residual`, `generate` |
| test_loader.py | `get_device`, `load_model` (Hub download swapped for the tiny model), `describe`, `to_nnsight`, `_next_word` |
| test_observations.py | everything in `tools/core/observations.py` |
| test_interventions.py | everything in `tools/core/interventions.py` |
| test_input_attribution.py | `attention_maps`, `top_attended_words`, `token_saliency`, `integrated_gradients` |
| test_ablation.py | everything in `tools/causal/ablation.py` |
| test_patching.py | `activation_patching` |
| test_steering.py | everything in `tools/causal/steering.py` |
| test_representation.py | `logit_lens`, `neuron_direct_effect`, everything in `tools/representation/probing.py` |
| test_sparse_autoencoder.py | everything in `tools/mechanistic/sparse_autoencoder.py` |
| test_circuit_tracing.py | everything in `tools/mechanistic/circuit_tracing.py` |
| test_inference.py | `model/inference.py`: `load_model` (from a saved folder), `forward_pass` |
| test_demo.py | `demo.py` end to end on the tiny model |
