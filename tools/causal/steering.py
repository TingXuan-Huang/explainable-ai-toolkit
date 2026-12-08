"""(optional) Push the model toward a concept."""

import warnings

import nnsight

from tools.core.interventions import add_to_residual
from tools.core.observations import get_residual
from tools.core.generation import encode, top_words


def steering_vector(nn_model, positive_prompt, negative_prompt, layer):
    """Build a steering direction as the difference between two prompts' last-word residual streams.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        positive_prompt (str): Text for the concept to steer toward, e.g. "Paris".
        negative_prompt (str): Text for the concept to steer away from, e.g. "Rome".
        layer (int): Layer index to read both residual streams after.

    Returns:
        torch.Tensor: The direction positive - negative, shape [d_model].
    """
    pos = get_residual(nn_model, positive_prompt, layer)[-1]
    neg = get_residual(nn_model, negative_prompt, layer)[-1]
    return pos - neg


def pick_steer_layer(patching_scores, fraction):
    """Pick a layer to steer at from activation-patching results.

    Args:
        patching_scores (list[float]): One log p(target) per layer, from activation_patching.
        fraction (float): How far from the worst score to the best a layer must get, between 0 and 1.

    Returns:
        int: The earliest layer that reaches that share. Before it the last word's residual stream
        does not carry the answer yet; steering later leaves fewer layers to act on it.
    """
    low, high = min(patching_scores), max(patching_scores)
    threshold = low + fraction * (high - low)
    return next(i for i, score in enumerate(patching_scores) if score >= threshold)


def steer(nn_model, tok, prompt, vector, layer, scale, n):
    """Run the prompt with a steering direction added and list the likeliest next words.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.
        vector (torch.Tensor): The steering direction from steering_vector, shape [d_model].
        layer (int): Layer to add it after; use the same layer the vector was read from.
        scale (float): How many times the vector to add to every word's residual stream.
        n (int): How many words to return.

    Returns:
        list[tuple[str, float]]: (word, probability) pairs for the next word, most likely first, length n.
    """
    with nn_model.trace(prompt):
        add_to_residual(nn_model, layer, vector, scale)
        probs = nn_model.output.logits[0, -1].softmax(-1).save()
    return top_words(tok, probs, n)


def scale_sweep(nn_model, tok, prompt, vector, layer, scales, n):
    """Steer once per strength, to see at which strength the answer flips.

    One batched run: a copy of the prompt per strength, each steered by its own amount.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.
        vector (torch.Tensor): The steering direction from steering_vector, shape [d_model].
        layer (int): Layer to add it after; use the same layer the vector was read from.
        scales (list[float]): The strengths to try.
        n (int): How many words to return per strength.

    Returns:
        list[tuple[float, list[tuple[str, float]]]]: One (scale, steer result) pair per strength,
        in the order given.
    """
    with nn_model.trace() as tracer:
        probs = nnsight.save([])
        for scale in scales:
            with tracer.invoke(prompt):  # one copy of the prompt: the edit and the read touch only it
                add_to_residual(nn_model, layer, vector, scale)
                probs.append(nn_model.output.logits[0, -1].softmax(-1))
    return [(scale, top_words(tok, p, n)) for scale, p in zip(scales, probs)]


# Not called by demo.py or any other tool (only by its tests); kept for future use.
# Safe to remove by hand together with its tests in tests/test_steering.py.
def steer_generate(nn_model, tok, prompt, vector, layer, scale, max_new_tokens=30):
    """Continue the prompt with a steering direction added at every new token, greedily.

    steer only shows the next word; this shows whether the push lasts over a whole continuation.
    Compare with generation.generate on the same prompt for the unsteered text.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to continue.
        vector (torch.Tensor): The steering direction from steering_vector, shape [d_model].
        layer (int): Layer to add it after; use the same layer the vector was read from.
        scale (float): How many times the vector to add, at every word including the prompt's.
        max_new_tokens (int): The most tokens to add.

    Returns:
        str: Only the new text, without the prompt.
    """
    # Written for nnsight 0.8.4. An open `tracer.iter[:]` loop ends by being cut off when generation
    # stops, so nothing after it in the same invoke runs; the result is read in a second invoke.
    # nnsight warns "... was never reached" every time such a loop ends; that is expected, so it is hidden.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*was never reached: the loop asked for a step")
        with nn_model.generate(max_new_tokens=max_new_tokens, do_sample=False) as tracer:
            with tracer.invoke(prompt):
                for _ in tracer.iter[:]:  # repeat the edit on every generation step, not just the first
                    add_to_residual(nn_model, layer, vector, scale)
            with tracer.invoke():
                out = tracer.result.save()  # [1, seq + new] token ids
    n_prompt = encode(tok, prompt).shape[1]  # nnsight tokenizes the raw text the same way
    return tok.decode(out[0, n_prompt:], skip_special_tokens=True)
