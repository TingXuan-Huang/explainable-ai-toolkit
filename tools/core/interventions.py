"""EDITS. Call these INSIDE `with nn_model.trace(...)`, in forward order."""

from tools.core.anatomy import get_head_outputs, get_layer, get_mlp, get_neurons


def mlp_switch(nn_model, layer):
    """Switch off a whole layer's MLP at every word; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        layer (int): Layer index, starting at 0.

    Returns:
        None: The MLP's output is set to zero in the run in progress.
    """
    get_mlp(nn_model, layer).output[:] = 0


def neurons_switch(nn_model, layer, neuron_ids):
    """Switch off specific MLP neurons at every word; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        layer (int): Layer index, starting at 0.
        neuron_ids (list[int]): Indices of the neurons to zero, each in [0, n_neurons).

    Returns:
        None: The chosen activations are set to zero in the run in progress.
    """
    down_proj = get_neurons(nn_model, layer)
    acts = down_proj.input.clone()
    acts[:, :, neuron_ids] = 0
    down_proj.input = acts  # documented route: assign, don't edit .input in place


def head_switch(nn_model, layer, head_ids, n_heads):
    """Switch off one attention head's output at every word; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        layer (int): Index of a full-attention layer (see model_spec(...)["attention_layers"]).
        head_ids (list[int]): Indices of the heads to zero, each in [0, n_heads).
        n_heads (int): How many heads the layer has.

    Returns:
        None: The head's slice of the attention output is set to zero in the run in progress.
    """
    o_proj = get_head_outputs(nn_model, layer)
    acts = o_proj.input.clone()
    size = acts.shape[-1] // n_heads
    for head in head_ids:
        acts[:, :, head * size:(head + 1) * size] = 0
    o_proj.input = acts


def set_residual(nn_model, layer, pos, vector):
    """Replace one word's residual stream ("notepad") after a layer; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        layer (int): Layer index, starting at 0.
        pos (int): Word position in the prompt; -1 is the last word.
        vector (torch.Tensor): The replacement residual vector, shape [d_model].

    Returns:
        None: The residual stream is overwritten in the run in progress (used for patching).
    """
    get_layer(nn_model, layer).output[0, pos] = vector


def add_to_residual(nn_model, layer, vector, scale=1.0):
    """Add a direction to every word's residual stream after a layer; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        layer (int): Layer index, starting at 0.
        vector (torch.Tensor): The direction to add, shape [d_model].
        scale (float): How many times the vector to add.

    Returns:
        None: The residual stream is shifted in the run in progress (used for steering).
    """
    get_layer(nn_model, layer).output[:] += scale * vector
