"""Attention patterns: collect every head's attention map and see which words a head looks at."""

import torch

from tools.core.generation import encode
from tools.core.anatomy import model_spec


@torch.no_grad()
def attention_maps(model, tok, prompt):
    """Run the prompt once and collect the attention map of every full-attention layer.

    Args:
        model (transformers.PreTrainedModel): The plain HF model, loaded with eager attention.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.

    Returns:
        tuple[list[str], dict[int, torch.Tensor]]: The prompt's tokens (length seq), and a dict
        from real layer number to that layer's attention weights of shape [n_heads, seq, seq].
        Hybrid models only have entries for their full-attention layers.
    """
    ids = encode(tok, prompt).to(model.device)
    out = model(input_ids=ids, output_attentions=True)
    layers = model_spec(model)["attention_layers"]
    maps = {layer: a[0] for layer, a in zip(layers, out.attentions)}
    return tok.convert_ids_to_tokens(ids[0].tolist()), maps


def top_attended_words(maps, tokens, layer, head, n):
    """List the words the last word attends to most, for one head.

    Args:
        maps (dict[int, torch.Tensor]): Attention maps from attention_maps, each [n_heads, seq, seq].
        tokens (list[str]): The prompt's tokens from attention_maps, length seq.
        layer (int): A layer number that is a key of maps.
        head (int): Head index, in [0, n_heads).
        n (int): How many words to return (capped at seq).

    Returns:
        list[tuple[str, float]]: (token, attention weight) pairs, most attended first.
    """
    weights = maps[layer][head, -1]
    top = weights.topk(min(n, len(tokens)))
    return [(tokens[int(i)], round(w.item(), 3)) for w, i in zip(top.values, top.indices)]
