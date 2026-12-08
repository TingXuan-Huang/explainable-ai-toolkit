"""Run every tool once on the example in settings.yaml. From this folder: python demo.py"""

from tools.causal.ablation import head_ablation, mlp_ablation, neuron_ablation_scan, top_neurons
from tools.causal.patching import activation_patching
from tools.causal.steering import pick_steer_layer, scale_sweep, steering_vector
from tools.core.loader import describe, load_model, to_nnsight
from tools.core.anatomy import model_spec
from tools.core.observations import get_activations
from settings import load_settings
from tools.core.generation import token_id
from tools.input_attribution.attention_patterns import attention_maps, top_attended_words
from tools.input_attribution.saliency import token_saliency
from tools.representation.direct_effect import neuron_direct_effect
from tools.representation.logit_lens import logit_lens


def main():
    """Load the model chosen in settings.yaml and run every tool once on the demo prompts.

    Returns:
        None: Prints each tool's result and shows the activation-patching chart.
    """
    settings = load_settings()
    chosen = settings["model"]
    loading = settings["loading"]
    n_show = settings["display"]["n_show"]
    top_n = settings["display"]["top_n"]
    demo = settings["demo"]
    clean, corrupt = demo["clean_prompt"], demo["corrupt_prompt"]
    target = demo["target"].strip()

    model, tok, processor = load_model(
        chosen["name"],
        chosen["revision"],
        dtype=loading["dtype"],
        attn_implementation=loading["attn_implementation"],
        use_kernels=loading["use_kernels"],
    )
    nn_model = to_nnsight(model, processor)
    spec = model_spec(model)
    target_id = token_id(tok, demo["target"])
    print(describe(model, chosen["revision"]))
    print("full-attention layers:", spec["attention_layers"])

    print("\nlogit lens (layer, top word, prob):")
    for row in logit_lens(nn_model, tok, clean):
        print("  ", row)

    changes = mlp_ablation(nn_model, clean, target_id)
    print(f"\nMLP ablation, change in log p({target}):", changes)
    patched = activation_patching(nn_model, clean, corrupt, target_id)
    print(f"activation patching, log p({target}):", patched)

    layer = min(range(len(changes)), key=lambda i: changes[i])
    print(f"\nneurons in layer {layer} (the MLP that matters most):")
    candidates = top_neurons(get_activations(nn_model, clean, layer), top_n)
    scan = neuron_ablation_scan(nn_model, clean, layer, candidates, target_id)
    print("  most active, each switched off alone:", scan[:n_show])
    direct = neuron_direct_effect(model, nn_model, clean, layer, target_id, n_show)
    print(f"  strongest direct push toward {target}:", direct)

    attn_layer = min(spec["attention_layers"], key=lambda i: abs(i - layer))  # nearest layer that has heads
    head_changes = head_ablation(nn_model, spec, clean, attn_layer, target_id)
    print(f"\nheads in layer {attn_layer}, change in log p({target}):", head_changes)
    tokens, maps = attention_maps(model, tok, clean)
    print("head 0 of that layer looks at:", top_attended_words(maps, tokens, attn_layer, 0, n_show))

    steer_layer = pick_steer_layer(patched, demo["steer_fraction"])
    v = steering_vector(nn_model, demo["steer_toward"], demo["steer_away"], steer_layer)
    print(f"\ncorrupt prompt, steered toward {demo['steer_toward']} at layer {steer_layer}:")
    for scale, words in scale_sweep(nn_model, tok, corrupt, v, steer_layer, demo["steer_scales"], n_show):
        print(f"  scale {scale}:", words)

    print("\nsaliency (gradient x input):", token_saliency(model, tok, clean, target_id))
    print("saliency (gradient norm):", token_saliency(model, tok, clean, target_id, method="grad_norm"))


if __name__ == "__main__":
    main()
