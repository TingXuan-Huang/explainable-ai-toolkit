"""Logit lens: decode every layer's residual stream early."""

from tools.core.anatomy import unembed
from tools.core.generation import top_words
from tools.core.observations import get_residual_all_layers


def logit_lens(nn_model, tok, prompt):
    """Decode the last word's residual stream after every layer, to see what each layer would answer.

    One run, stopped before the output layer; then every layer's vector goes through the output layer
    together, in one matrix multiply instead of one per layer.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.

    Returns:
        list[tuple[int, str, float]]: One (layer, top word, probability) per layer, in layer order.
    """
    hs = get_residual_all_layers(nn_model, prompt)[:, -1]  # [n_layers, d_model]
    probs = unembed(nn_model, hs).softmax(-1)              # [n_layers, vocab]
    return [(i, *top_words(tok, p, 1)[0]) for i, p in enumerate(probs)]
