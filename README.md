# AI-infra: interpretability toolkit

A prototype toolkit for looking inside small language models (currently Qwen3.5-0.8B), built on
[nnsight](https://nnsight.net/). Methods are grouped by the research question they answer.

| Category | Question | Methods that exist | Implemented | To implement later |
|---|---|---|---|---|
| **Input attribution** | Which inputs matter? | SHAP, LIME, Integrated Gradients, gradient saliency, attention visualization | Gradient × input and gradient norm ([saliency.py](tools/input_attribution/saliency.py)); attention patterns ([attention_patterns.py](tools/input_attribution/attention_patterns.py)) | Integrated Gradients ([integrated_gradients.py](tools/input_attribution/integrated_gradients.py): tested, not yet in demo.py) |
| **Representation analysis** | What does the model know? | Probing, Logit Lens, Tuned Lens, representation similarity analysis, direct logit attribution | Logit lens ([logit_lens.py](tools/representation/logit_lens.py)); neuron direct effect ([direct_effect.py](tools/representation/direct_effect.py)) | Linear probing ([probing.py](tools/representation/probing.py): tested, not yet in demo.py) |
| **Causal interpretation** | Is this information actually being used? | Activation patching, ablation, activation steering, causal mediation analysis | Activation patching ([patching.py](tools/causal/patching.py)); ablation of MLPs, attention heads and neurons ([ablation.py](tools/causal/ablation.py)); steering ([steering.py](tools/causal/steering.py)) | — |
| **Mechanistic interpretation** | How does the model compute? | Sparse autoencoders, transcoders, circuit tracing, causal scrubbing | — | Sparse autoencoders, circuit tracing ([sparse_autoencoder.py](tools/mechanistic/sparse_autoencoder.py), [circuit_tracing.py](tools/mechanistic/circuit_tracing.py): tested, not yet in demo.py) |
| **Behavioral interpretation** | How does the model behave? | Counterfactual testing, concept sensitivity, chain-of-thought analysis | — | Nothing prioritized yet |

Each category with implemented methods is a folder under `tools/`. Shared building blocks (loading the
model, reading and editing activations, tokens and generation) are in [tools/core](tools/core). Settings are in
[settings.yaml](settings.yaml), read by [settings.py](settings.py). [demo.py](demo.py) runs every implemented method once.

Status: none of the methods have been run on a real model yet. Every function is tested on a tiny
random 2-layer transformer: `.venv/bin/python -m pytest tests` (see [tests/README.md](tests/README.md)).
The first real-model run is planned in [experiments/capital_recall](experiments/capital_recall/README.md).
