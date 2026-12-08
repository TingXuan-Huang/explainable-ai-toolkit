"""Integrated Gradients: which input words drove the prediction, judged along a path (plain PyTorch, not nnsight)."""

import torch

from tools.core.generation import encode


def integrated_gradients(model, tok, prompt, target_id=None, steps=32, baseline_id=None):
    """Score how much each input word drove the prediction, adding up gradients from a blank input to the real one.

    A plain gradient is read at the real input only, where it can be flat even though the word
    matters. Integrated Gradients (Sundararajan et al. 2017, https://arxiv.org/abs/1703.01365)
    averages it at `steps` points on the straight line from a blank input (the baseline) to the real
    one, so the scores add up to about log p(target | input) - log p(target | baseline).

    Args:
        model (transformers.PreTrainedModel): The plain HF model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.
        target_id (int | None): Token id of the word to explain; None explains the top prediction.
        steps (int): Points on the path; more is closer to exact. They run as one batch of `steps` copies.
        baseline_id (int | None): Token put at every position to make the blank input; None uses the
            pad token (else end-of-text). The scores depend on this choice. The textbook all-zero
            embedding does not work here: the model's RMSNorm jumps at exactly zero, and the
            sampled path misses that step.

    Returns:
        list[tuple[str, float]]: One (token, score) pair per input word, in prompt order, length seq.
        Signed: + means the word pushed toward the target.
    """
    if baseline_id is None:
        baseline_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = encode(tok, prompt).to(model.device)
    embed = model.get_input_embeddings()
    x = embed(ids).detach()                                                            # [1, seq, d_model]
    base = embed(torch.full_like(ids, baseline_id)).detach()                           # the blank input
    alphas = torch.arange(1, steps + 1, device=x.device, dtype=x.dtype) / steps        # the last point is the input
    path = (base + alphas[:, None, None] * (x - base)).requires_grad_(True)            # [steps, seq, d_model]
    logits = model(inputs_embeds=path, logits_to_keep=1).logits                         # last word only: [steps, 1, vocab]
    logp = logits[:, -1].float().log_softmax(-1)                                       # [steps, vocab]
    if target_id is None:
        target_id = int(logp[-1].argmax())
    (grads,) = torch.autograd.grad(logp[:, target_id].sum(), path)
    scores = ((x - base)[0] * grads.mean(0)).sum(-1).cpu()                             # [seq]
    tokens = tok.convert_ids_to_tokens(ids[0].tolist())
    return list(zip(tokens, [round(s, 3) for s in scores.tolist()]))
