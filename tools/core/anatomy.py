import torch


def text_model(m):
    """Find the stack of text layers, wherever the model keeps it.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.

    Returns:
        torch.nn.Module | nnsight.Envoy: The text decoder, which holds .layers and .norm
        (m.model for Qwen3, m.model.language_model for Qwen3.5).
    """
    # The default also works on nnsight's wrapped modules: they raise AttributeError
    # for a name the real module lacks (read in nnsight 0.8.4's Envoy.__getattr__).
    return getattr(m.model, "language_model", m.model)


def model_spec(model):
    """Read the basic facts about the text layers from the model's config.

    Args:
        model (transformers.PreTrainedModel): The plain HF model (not the nnsight wrapper).

    Returns:
        dict: "n_layers" (int), "n_heads" (int, heads per attention layer) and
        "attention_layers" (list[int], the layers that use standard full attention).
    """
    cfg = model.config.get_text_config()
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
    return {
        "n_layers": cfg.num_hidden_layers,
        "n_heads": cfg.num_attention_heads,
        "attention_layers": [i for i, t in enumerate(types) if t == "full_attention"],
    }


def n_layers(m):
    """Count the text decoder layers.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.

    Returns:
        int: The number of decoder layers.
    """
    return len(text_model(m).layers)


def get_layer(m, i):
    """Get one decoder layer.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.
        i (int): Layer index, starting at 0.

    Returns:
        torch.nn.Module | nnsight.Envoy: Decoder layer i. Inside a trace its .output is the residual
        stream ("notepad") after that layer, shape [batch, seq, d_model].
    """
    return text_model(m).layers[i]


def get_mlp(m, i):
    """Get one layer's MLP block.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.
        i (int): Layer index, starting at 0.

    Returns:
        torch.nn.Module | nnsight.Envoy: Layer i's MLP. Inside a trace its .output is what the MLP
        adds to the residual stream, shape [batch, seq, d_model].
    """
    return text_model(m).layers[i].mlp


def get_neurons(m, i):
    """Get the MLP's last projection, whose input is the neuron activations.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.
        i (int): Layer index, starting at 0.

    Returns:
        torch.nn.Module | nnsight.Envoy: Layer i's down_proj. Inside a trace its .input is the neuron
        activations, shape [batch, seq, n_neurons]; its .weight has shape [d_model, n_neurons].
    """
    return text_model(m).layers[i].mlp.down_proj


def get_head_outputs(m, i):
    """Get attention's output projection, whose input holds every head's output side by side.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.
        i (int): Index of a full-attention layer (see model_spec(...)["attention_layers"]);
            other layers have no such projection.

    Returns:
        torch.nn.Module | nnsight.Envoy: Layer i's o_proj. Inside a trace its .input has shape
        [batch, seq, n_heads * head_size], one equal-sized slice per head.
    """
    return text_model(m).layers[i].self_attn.o_proj


def unembed(m, h):
    """Turn residual vectors into a score for every word, using the final norm and then the head.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.
        h (torch.Tensor): Residual vectors, shape [..., d_model].

    Returns:
        torch.Tensor: Scores (logits) over the vocabulary, shape [..., vocab].
    """
    return m.lm_head(text_model(m).norm(h))


def norm_gain(m):
    """Read the final norm's per-dimension multiplier by sending a vector of ones through it.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.

    Returns:
        torch.Tensor: The gain, shape [d_model]. Reading it this way covers both layouts:
        Qwen3 stores the gain as `weight`, Qwen3.5 as `1 + weight`.
    """
    norm = text_model(m).norm
    return norm(torch.ones_like(norm.weight))


def final_norm_scale(h):
    """Compute what the final norm multiplies a residual vector by before applying its gain.

    Args:
        h (torch.Tensor): One residual vector, shape [d_model].

    Returns:
        torch.Tensor: The scalar 1 / RMS(h), shape []. This assumes an RMSNorm, which both models use.
    """
    return 1 / h.float().pow(2).mean().sqrt()


def unembed_row(m, token_id):
    """Get the direction in residual space that raises one token's score.

    Args:
        m (transformers.PreTrainedModel | nnsight.TransformersModel): The plain or wrapped model.
        token_id (int): The token whose score we care about.

    Returns:
        torch.Tensor: The direction (head row x norm gain), shape [d_model]. A residual change dotted
        with it, times final_norm_scale(final residual), is the change in the token's score.
    """
    return m.lm_head.weight[token_id] * norm_gain(m)
