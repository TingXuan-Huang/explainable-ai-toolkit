"""Activation patching: transplant the clean run's residual stream into the corrupt run."""

from functools import partial

from tools.core.interventions import set_residual
from tools.core.observations import get_residual_all_layers, logprob_each_edit


def activation_patching(nn_model, clean_prompt, corrupt_prompt, target_id):
    """Transplant the clean run's last-word residual stream into the corrupt run, one layer at a time.

    Two runs: the clean prompt, then one copy of the corrupt prompt per layer, as one batch.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        clean_prompt (str): The prompt whose answer is the target.
        corrupt_prompt (str): A similar prompt with a different answer.
        target_id (int): Token id of the target word.

    Returns:
        list[float]: log p(target) on the corrupt prompt after patching each layer, length n_layers;
        a value near 0 means that layer's residual stream carries the answer.
    """
    clean = get_residual_all_layers(nn_model, clean_prompt)[:, -1]  # [n_layers, d_model]
    edits = [partial(set_residual, nn_model, i, -1, state) for i, state in enumerate(clean)]
    return [round(lp, 3) for lp in logprob_each_edit(nn_model, corrupt_prompt, target_id, edits)]
