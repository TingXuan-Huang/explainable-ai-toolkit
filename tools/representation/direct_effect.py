"""Direct effect: how hard each neuron pushes the target's score, read from the weights."""

from tools.core.anatomy import final_norm_scale, get_layer, get_neurons, n_layers, unembed_row


def neuron_direct_effect(model, nn_model, prompt, layer, target_id, n):
    """Rank neurons by how hard they push the target's score directly at the last word.

    Args:
        model (transformers.PreTrainedModel): The plain HF model, used for its weights.
        nn_model (nnsight.TransformersModel): The wrapped model, used for one run (no ablations).
        prompt (str): The text to run.
        layer (int): Layer index, starting at 0.
        target_id (int): Token id of the target word.
        n (int): How many neurons to return.

    Returns:
        list[tuple[int, float]]: (neuron, effect) pairs, strongest push first, length n. The effect is
        activation x (neuron's output direction . target's unembedding direction) x final norm scale,
        in score (logit) units: how much the target's score would drop without this neuron's direct
        push, if the final norm's scale stayed the same.
    """
    with nn_model.trace(prompt) as tracer:
        acts = get_neurons(nn_model, layer).input[0, -1].clone().save()                 # [n_neurons], last word
        final = get_layer(nn_model, n_layers(model) - 1).output[0, -1].clone().save()  # last word's final notepad
        tracer.stop()  # the output layer is not needed
    push = unembed_row(model, target_id) @ get_neurons(model, layer).weight  # [n_neurons]
    effect = acts * push * final_norm_scale(final)
    order = effect.argsort(descending=True)[:n]
    return [(int(i), round(effect[i].item(), 3)) for i in order]
