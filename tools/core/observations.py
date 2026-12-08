import itertools

import nnsight
import torch

from tools.core.anatomy import get_layer, get_neurons, n_layers


def logprob_trace(nn_model, target_id):
    """Read log p(target) at the last word of the run in progress; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        target_id (int): Token id of the target word.

    Returns:
        torch.Tensor ([]): The log-probability of the target word.
    """
    return nn_model.output.logits[0, -1].log_softmax(-1)[target_id].save()


def logprob_target(nn_model, prompt, target_id):
    """Run the prompt unchanged and read log p(target) for the next word.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str): The text to run.
        target_id (int): Token id of the target word.

    Returns:
        float: The log-probability: 0 is certain, -0.7 is about 50%, -2.3 is about 10%.
    """
    with nn_model.trace(prompt):
        lp = logprob_trace(nn_model, target_id)
    return lp.item()


def logprob_each_edit(nn_model, prompt, target_id, edits, batch_size=32):
    """Run the prompt once per edit and read log p(target) after each, many runs as one batch.

    Each edit gets its own copy of the prompt, and the copies run together: one run of 25 copies
    reads the model's weights once, so it costs little more than one run of one copy.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str): The text to run.
        target_id (int): Token id of the target word.
        edits (list[Callable[[], None]]): Each applies one edit with the functions in interventions.py.
            It is called inside the trace and sees only its own copy; `lambda: None` leaves it unchanged.
        batch_size (int): The most copies in one run; lower it if a long prompt runs out of memory.

    Returns:
        list[float]: log p(target) for the next word after each edit, in the order given.
    """
    lps = []
    for chunk in itertools.batched(edits, batch_size):
        with nn_model.trace() as tracer:
            saved = nnsight.save([])
            for edit in chunk:
                with tracer.invoke(prompt):  # one copy of the prompt: the edit and the read touch only it
                    edit()
                    saved.append(logprob_trace(nn_model, target_id))
        lps += [lp.item() for lp in saved]
    return lps


def get_residual(nn_model, prompt, layer):
    """Run the prompt and read every word's residual stream ("notepad") after one layer.

    The run stops there: the later layers and the output layer are skipped.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str | list[str]): The text to run, or several texts with the same number of tokens,
            run together as one batch (see generation.same_length_groups).
        layer (int): Layer index, starting at 0.

    Returns:
        torch.Tensor: The residual stream after the layer, shape [seq, d_model];
        [n_texts, seq, d_model] for a list of texts.
    """
    with nn_model.trace(prompt) as tracer:
        h = get_layer(nn_model, layer).output.clone().save()
        tracer.stop()
    return h if isinstance(prompt, list) else h[0]


def get_residual_all_layers(nn_model, prompt):
    """Run the prompt once and read every word's residual stream after every layer.

    Same values as calling get_residual for each layer, but in one model run instead of n_layers.
    The run stops after the last layer: the output layer is skipped.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str | list[str]): The text to run, or several texts with the same number of tokens,
            run together as one batch (see generation.same_length_groups).

    Returns:
        torch.Tensor: The residual streams, shape [n_layers, seq, d_model]; index i is the stream
        after layer i, so [:, -1] follows the last word through the network.
        [n_texts, n_layers, seq, d_model] for a list of texts.
    """
    with nn_model.trace(prompt) as tracer:
        hs = nnsight.save([get_layer(nn_model, i).output.clone() for i in range(n_layers(nn_model))])
        tracer.stop()
    hs = torch.stack(hs, dim=1)  # [n_texts, n_layers, seq, d_model]
    return hs if isinstance(prompt, list) else hs[0]


def get_activations(nn_model, prompt, layer):
    """Run the prompt and read how strongly each MLP neuron in one layer fires at each word.

    The run stops there: the later layers and the output layer are skipped.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str): The text to run.
        layer (int): Layer index, starting at 0.

    Returns:
        torch.Tensor: The neuron activations, shape [seq, n_neurons].
    """
    with nn_model.trace(prompt) as tracer:
        acts = get_neurons(nn_model, layer).input[0].clone().save()
        tracer.stop()
    return acts
