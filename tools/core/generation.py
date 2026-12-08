"""Converting between text, token ids and probabilities, and generating text without edits."""

import itertools
import warnings

import torch

from tools.core.anatomy import unembed


def encode(tok, prompt, chat=False, **model_kwargs):
    """Turn a prompt into token ids, either as raw text or wrapped as one user chat turn.

    Args:
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to encode.
        chat (bool): False encodes the text as written; True wraps it as a single user
            message with the model's chat template and opens the assistant's turn.
        **model_kwargs: Extra options for the chat template, e.g. enable_thinking=False
            for Qwen3. Ignored when chat is False.

    Returns:
        torch.Tensor: The token ids, an integer tensor of shape [1, seq].
    """
    if chat:
        messages = [{"role": "user", "content": prompt}]
        enc = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", **model_kwargs
        )
        return enc["input_ids"]
    return tok(prompt, return_tensors="pt").input_ids


# Not called by demo.py or any other tool (only by its tests); kept for future use.
# Safe to remove by hand together with its tests in tests/test_generation.py.
def same_length_groups(tok, prompts, size=32):
    """Group prompts by their number of tokens, so each group can run as one batch without padding.

    Args:
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompts (list[str]): The texts to group.
        size (int): The most prompts in one group.

    Returns:
        list[list[int]]: Groups of positions in prompts. Every prompt in a group has the same number
        of tokens, and every position is in exactly one group.
    """
    by_length = {}
    for i, prompt in enumerate(prompts):
        by_length.setdefault(encode(tok, prompt).shape[1], []).append(i)
    return [list(group) for same in by_length.values() for group in itertools.batched(same, size)]


def token_id(tok, text):
    """Look up the token id of a piece of text, warning if it is more than one token.

    Args:
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        text (str): The text to look up, e.g. " Paris" (the leading space is part of the token).

    Returns:
        int: The id of the text's first token; ids differ between models.
    """
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) > 1:
        warnings.warn(f"{text!r} splits into {len(ids)} tokens; using only the first, {tok.decode(ids[0])!r}")
    return ids[0]


def top_words(tok, probs, n):
    """List the most likely words in a probability distribution.

    Args:
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        probs (torch.Tensor): Probabilities over the vocabulary, shape [vocab].
        n (int): How many words to return.

    Returns:
        list[tuple[str, float]]: (word, probability) pairs, most likely first, length n.
    """
    top = probs.topk(n)
    return [(tok.decode(int(i)), round(p.item(), 4)) for p, i in zip(top.values, top.indices)]


# Not called by demo.py or any other tool (only by its tests); kept for future use.
# Safe to remove by hand together with its tests in tests/test_generation.py.
@torch.no_grad()
def decode_residual(model, tok, vector, n):
    """List the words a residual vector points toward most.

    Args:
        model (transformers.PreTrainedModel): The plain HF model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        vector (torch.Tensor): One residual vector, shape [d_model].
        n (int): How many words to return.

    Returns:
        list[tuple[str, float]]: (word, probability) pairs, most likely first, length n.
    """
    return top_words(tok, unembed(model, vector).softmax(-1), n)


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens=50, temperature=0.0, top_p=None, chat=False, **model_kwargs):
    """Continue a prompt with the unedited model: the baseline to compare edited runs against.

    Uses Hugging Face's generate, which reuses earlier work between tokens (the KV cache).

    Args:
        model (transformers.PreTrainedModel): The plain HF model (not the nnsight wrapper).
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to continue.
        max_new_tokens (int): The most tokens to add.
        temperature (float): 0 always picks the likeliest token (repeatable); above 0 samples,
            higher being more random.
        top_p (float | None): When sampling, keep only the likeliest tokens whose probabilities
            sum to top_p; None keeps all.
        chat (bool): Wrap the prompt as one user chat turn first; see encode.
        **model_kwargs: Chat template options, passed to encode.

    Returns:
        str: Only the new text, without the prompt.
    """
    ids = encode(tok, prompt, chat=chat, **model_kwargs).to(model.device)  # [1, seq]
    if temperature > 0:
        sampling = {"do_sample": True, "temperature": temperature}
        if top_p is not None:
            sampling["top_p"] = top_p
    else:
        sampling = {"do_sample": False}
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        **sampling,
    )  # [1, seq + new]
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
