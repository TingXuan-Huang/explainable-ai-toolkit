"""Ablation: switch off part of the model and measure how much the target's log-probability changes.

From coarse to fine: a whole layer's MLP, one attention head, one MLP neuron. Every scan returns
changes in log p(target) against the unedited run; a large negative value means that part mattered.
Each scan is one batched run: an unedited copy of the prompt plus one copy per part switched off.
"""

from functools import partial

import torch

from tools.core.anatomy import n_layers
from tools.core.interventions import head_switch, mlp_switch, neurons_switch
from tools.core.observations import logprob_each_edit


# --- MLPs ---------------------------------------------------------------------------------------


def mlp_ablation(nn_model, prompt, target_id):
    """Switch off each layer's MLP in turn and measure how much the target's log-probability changes.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str): The text to run.
        target_id (int): Token id of the target word.

    Returns:
        list[float]: The change in log p(target) per layer, length n_layers; a large negative
        value means that layer's MLP mattered.
    """
    edits = [lambda: None] + [partial(mlp_switch, nn_model, i) for i in range(n_layers(nn_model))]
    base, *edited = logprob_each_edit(nn_model, prompt, target_id, edits)
    return [round(lp - base, 3) for lp in edited]


# --- Attention heads ----------------------------------------------------------------------------


def head_ablation(nn_model, spec, prompt, layer, target_id):
    """Switch off each attention head in one layer alone and measure the change in the target's log-probability.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        spec (dict): The model facts from model_spec, with "n_heads" and "attention_layers".
        prompt (str): The text to run.
        layer (int): Index of a full-attention layer.
        target_id (int): Token id of the target word.

    Returns:
        list[float]: The change in log p(target) per head, length n_heads; a large negative
        value means that head mattered.

    Raises:
        ValueError: If the layer has no standard attention heads.
    """
    if layer not in spec["attention_layers"]:
        raise ValueError(f"layer {layer} has no standard attention heads; try one of {spec['attention_layers']}")
    n_heads = spec["n_heads"]
    edits = [lambda: None] + [partial(head_switch, nn_model, layer, [h], n_heads) for h in range(n_heads)]
    base, *edited = logprob_each_edit(nn_model, prompt, target_id, edits)
    return [round(lp - base, 3) for lp in edited]


# --- MLP neurons --------------------------------------------------------------------------------


def top_neurons(acts: torch.Tensor, n: int) -> list[int]:
    # Can we really evaluate the "most important" neurons by
    # looking at the largest absolute activation?
    """Find the neurons that fire most strongly at any word.

    Args:
        acts (torch.Tensor, [seq, n_neurons]): Neuron activations from get_activations: For one layer (SwiGLU MLP):
                acts = SiLU(gate_proj(x)) * up_proj(x) # [seq, n_neurons], * is elementwise
                # SwiGLU: Shazeer, "GLU Variants Improve Transformer" (2020), https://arxiv.org/abs/2002.05202
                acts = ReLu(x @ W1) @ W2 # This is how original transformer formalates it.
        n (int): Number of neurons to return.

    Returns:
        list[int]: Indices of the n neurons with highest absolute activation, sorted by decreasing order.
    """
    return acts.abs().max(dim=0).values.topk(n).indices.tolist()


# Not called by demo.py or any other tool (only by its tests); kept for future use.
# Safe to remove by hand together with its tests in tests/test_ablation.py.
def ablate_group(nn_model, prompt, layer, neurons, target_id):
    """Run the prompt with a group of neurons switched off together and read log p(target).

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str): The text to run.
        layer (int): Layer index, starting at 0.
        neurons (list[int]): Indices of the neurons to switch off.
        target_id (int): Token id of the target word.

    Returns:
        float: log p(target) for the next word with those neurons off.
    """
    return logprob_each_edit(nn_model, prompt, target_id, [partial(neurons_switch, nn_model, layer, neurons)])[0]


def neuron_ablation_scan(nn_model, prompt, layer, neurons, target_id):
    """Switch off each neuron alone and measure how much the target's log-probability changes.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompt (str): The text to run.
        layer (int): Layer index, starting at 0.
        neurons (list[int]): Indices of the neurons to test, one copy of the prompt each.
        target_id (int): Token id of the target word.

    Returns:
        list[tuple[int, float]]: (neuron, change in log p(target)) pairs, biggest drop first.
    """
    edits = [lambda: None] + [partial(neurons_switch, nn_model, layer, [n]) for n in neurons]
    base, *edited = logprob_each_edit(nn_model, prompt, target_id, edits)
    return sorted(((n, round(lp - base, 3)) for n, lp in zip(neurons, edited)), key=lambda r: r[1])
