"""Which input words drove the prediction (plain PyTorch, not nnsight)."""

import torch

from tools.core.generation import encode


def token_saliency(model, tok, prompt, target_id=None, method="grad_x_input"):
    """Score how much each input word drove the model's prediction of the target.

    Args:
        model (transformers.PreTrainedModel): The plain HF model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.
        target_id (int | None): Token id of the word to explain; None explains the top prediction.
        method (str): "grad_x_input" for gradient x input (signed, + means the word pushed toward
            the target), or "grad_norm" for the size of the gradient (unsigned, how sensitive the
            answer is to the word).

    Returns:
        list[tuple[str, float]]: One (token, score) pair per input word, in prompt order, length seq.

    Raises:
        ValueError: If method is not one of the two names above.
    """
    ids = encode(tok, prompt).to(model.device)
    embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    logits = model(inputs_embeds=embeds, logits_to_keep=1).logits  # scores for the last word only: [1, 1, vocab]
    logp = logits[0, -1].float().log_softmax(-1)
    if target_id is None:
        target_id = int(logp.argmax())
    (grad,) = torch.autograd.grad(logp[target_id], embeds)
    if method == "grad_x_input":
        scores = (grad[0] * embeds[0].detach()).sum(-1).cpu()
    elif method == "grad_norm":
        scores = grad[0].norm(dim=-1).cpu()
    else:
        raise ValueError(f"unknown method {method!r}; use 'grad_x_input' or 'grad_norm'")
    tokens = tok.convert_ids_to_tokens(ids[0].tolist())
    return list(zip(tokens, [round(s, 3) for s in scores.tolist()]))
