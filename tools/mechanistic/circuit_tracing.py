"""Circuit tracing: find the few attention heads and MLPs that carry the answer, then test them together.

A minimal tracer over the model's own parts. attribution_patching estimates, for every head and MLP at
once, how much copying its output from the clean run into the corrupt run would restore the target:
(clean output - corrupt output) . gradient on the corrupt run (Nanda 2023,
https://www.neelnanda.io/mechanistic-interpretability/attribution-patching). That costs two runs and
one backward pass instead of one run per part, but it is only a first-order guess, so patch_circuit
then patches the chosen parts for real. Like activation_patching, both work at the last word only, so
the two prompts may differ in length. Anthropic's attribution graphs trace transcoder features instead
of heads and MLPs; this is the simpler, component-level version.
"""

from functools import partial

import nnsight

from tools.core.anatomy import get_head_outputs, get_mlp, n_layers
from tools.core.observations import logprob_each_edit, logprob_trace


def _outputs(nn_model, spec, grad=False):
    """Grab every attention layer's head outputs and every MLP's output, in forward order; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        spec (dict): The model facts from model_spec, with "attention_layers".
        grad (bool): Set each output to track gradients, which a backward pass needs because the
            weights are frozen. Leave it off when there is no backward pass: tracking would record
            every later step of the run for nothing.

    Returns:
        dict: ("attn", layer) -> all heads' outputs side by side (o_proj's input), [1, seq, n_heads * head_size];
        ("mlp", layer) -> the MLP's output, [1, seq, d_model].
    """
    outs = {}
    for layer in range(n_layers(nn_model)):
        if layer in spec["attention_layers"]:
            outs["attn", layer] = get_head_outputs(nn_model, layer).input.requires_grad_(grad)
        outs["mlp", layer] = get_mlp(nn_model, layer).output.requires_grad_(grad)
    return outs


def _last_word_outputs(nn_model, spec, prompt):
    """Run the prompt and keep every attention layer's and MLP's output at the last word.

    The run stops after the last layer: the output layer is not needed.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        spec (dict): The model facts from model_spec, with "attention_layers".
        prompt (str): The text to run.

    Returns:
        dict: The same keys as _outputs; each value has shape [n_heads * head_size] or [d_model].
    """
    with nn_model.trace(prompt) as tracer:
        values = nnsight.save({k: out[0, -1].clone() for k, out in _outputs(nn_model, spec).items()})
        tracer.stop()
    return values


def attribution_patching(nn_model, spec, clean_prompt, corrupt_prompt, target_id):
    """Estimate, for every attention head and MLP, how much patching it alone would restore the target.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        spec (dict): The model facts from model_spec, with "n_heads" and "attention_layers".
        clean_prompt (str): The prompt whose answer is the target.
        corrupt_prompt (str): A similar prompt with a different answer.
        target_id (int): Token id of the target word.

    Returns:
        list[tuple[tuple, float]]: (part, estimated rise in log p(target) on the corrupt prompt) pairs,
        biggest rise first. A part is ("head", layer, head) or ("mlp", layer); hybrid models only have
        heads in their full-attention layers.
    """
    clean = _last_word_outputs(nn_model, spec, clean_prompt)
    with nn_model.trace(corrupt_prompt):
        outs = _outputs(nn_model, spec, grad=True)
        corrupt = nnsight.save({k: out[0, -1].detach().clone() for k, out in outs.items()})
        lp = logprob_trace(nn_model, target_id)
        with lp.backward():  # gradients arrive last layer first, so ask for them in that order
            grads = nnsight.save({k: outs[k].grad[0, -1] for k in reversed(outs)})
    scores = []
    for key in clean:
        change = (clean[key] - corrupt[key]) * grads[key]  # first-order change in log p(target), per dimension
        if key[0] == "mlp":
            scores.append((key, change.sum().item()))
        else:  # split the attention layer into its heads
            per_head = change.view(spec["n_heads"], -1).sum(-1).tolist()
            scores += [(("head", key[1], head), s) for head, s in enumerate(per_head)]
    return sorted(((part, round(s, 3)) for part, s in scores), key=lambda r: r[1], reverse=True)


def _patch_in(nn_model, spec, clean, circuit):
    """Copy the circuit's parts at the last word from the clean run; call this inside a trace.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model being traced.
        spec (dict): The model facts from model_spec, with "n_heads".
        clean (dict): The clean run's last-word outputs, keyed as _outputs keys them.
        circuit (list[tuple]): Parts named as attribution_patching names them.

    Returns:
        None: The parts' outputs at the last word are replaced in the run in progress.
    """
    for layer in range(n_layers(nn_model)):
        heads = [part[2] for part in circuit if part[:2] == ("head", layer)]
        if heads:
            o_proj = get_head_outputs(nn_model, layer)
            acts = o_proj.input.clone()
            size = acts.shape[-1] // spec["n_heads"]
            for head in heads:
                acts[0, -1, head * size:(head + 1) * size] = clean["attn", layer][head * size:(head + 1) * size]
            o_proj.input = acts
        if ("mlp", layer) in circuit:
            get_mlp(nn_model, layer).output[0, -1] = clean["mlp", layer]


def patch_circuit(nn_model, spec, clean_prompt, corrupt_prompt, target_id, circuit):
    """Patch a set of parts from the clean run into the corrupt run together, to test them as a circuit.

    Two runs: the clean prompt, then the corrupt prompt unchanged and patched, as one batch.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        spec (dict): The model facts from model_spec, with "n_heads" and "attention_layers".
        clean_prompt (str): The prompt whose answer is the target.
        corrupt_prompt (str): A similar prompt with a different answer.
        target_id (int): Token id of the target word.
        circuit (list[tuple]): Parts named as attribution_patching names them, e.g. its first five.

    Returns:
        float: The share of the gap in log p(target) between the corrupt and the clean prompt that
        patching closes: 1 means these parts alone bring the clean answer back, 0 means no change.
    """
    with nn_model.trace(clean_prompt):  # the parts' clean values, and the log p to aim for
        clean = nnsight.save({k: out[0, -1].clone() for k, out in _outputs(nn_model, spec).items()})
        high = logprob_trace(nn_model, target_id)
    edits = [lambda: None, partial(_patch_in, nn_model, spec, clean, circuit)]
    low, patched = logprob_each_edit(nn_model, corrupt_prompt, target_id, edits)
    return round((patched - low) / (high.item() - low), 3)
