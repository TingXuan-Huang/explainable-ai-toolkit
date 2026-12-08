"""Linear probing: can one linear layer read a property off a layer's residual stream?"""

import torch

from tools.core.generation import same_length_groups
from tools.core.observations import get_residual_all_layers


def last_word_residuals(nn_model, prompts):
    """Run the prompts and keep each one's last word's residual stream after every layer.

    Prompts with the same number of tokens run together as one batch, which needs no padding.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompts (list[str]): The texts to run.

    Returns:
        torch.Tensor: The residual streams, shape [n_prompts, n_layers, d_model], in the order given;
        [:, layer] is what a probe at that layer sees.
    """
    rows = {}
    for group in same_length_groups(nn_model.tokenizer, prompts):
        hs = get_residual_all_layers(nn_model, [prompts[i] for i in group])  # [len(group), n_layers, seq, d_model]
        rows.update(zip(group, hs[:, :, -1]))
    return torch.stack([rows[i] for i in range(len(prompts))])


def train_probe(x, labels, steps=1000, lr=0.001, weight_decay=0.001):
    """Fit a logistic-regression probe: one linear layer from activations to class scores.

    Args:
        x (torch.Tensor): Training activations, shape [n_examples, d_model].
        labels (list[int]): The class of each example, numbered from 0.
        steps (int): Full-batch training steps.
        lr (float): Learning rate (Adam).
        weight_decay (float): Pull toward small weights, so the probe is less able to memorize a few examples.

    Returns:
        torch.nn.Linear: The probe; probe(x) gives class scores, shape [n_examples, n_classes].
        Each row of probe.weight is a direction in residual space.
    """
    return train_probes(x[:, None], labels, steps, lr, weight_decay)[0]  # one probe: n_probes = 1


def train_probes(x, labels, steps=1000, lr=0.001, weight_decay=0.001):
    """Fit one probe per slice x[:, j], all at once, e.g. one per layer.

    The same probes as calling train_probe on each slice in turn, in `steps` training steps instead of
    n_probes x steps: no weight is shared between probes, and Adam updates each weight on its own.

    Args:
        x (torch.Tensor): Training activations, shape [n_examples, n_probes, d_model].
        labels (list[int]): The class of each example, numbered from 0; the same for every probe.
        steps (int): Full-batch training steps.
        lr (float): Learning rate (Adam).
        weight_decay (float): Pull toward small weights, so a probe is less able to memorize a few examples.

    Returns:
        list[torch.nn.Linear]: One probe per slice, as train_probe returns it.
    """
    x = x.float()
    y = torch.as_tensor(labels, device=x.device)
    mean = x.mean(0)                       # [n_probes, d_model]
    scale = (x - mean).std(dim=(0, 2))     # one number per probe: layers differ widely in size
    centred = (x - mean) / scale[:, None]  # train on centred, unit-sized inputs
    probes = [torch.nn.Linear(x.shape[-1], int(y.max()) + 1).to(x.device) for _ in range(x.shape[1])]
    weight = torch.stack([p.weight for p in probes]).detach().requires_grad_()  # [n_probes, n_classes, d_model]
    bias = torch.stack([p.bias for p in probes]).detach().requires_grad_()      # [n_probes, n_classes]
    opt = torch.optim.Adam([weight, bias], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        # every probe's class scores: n examples, p probes, d dimensions, c classes
        scores = torch.einsum("npd,pcd->npc", centred, weight) + bias
        losses = torch.nn.functional.cross_entropy(
            scores.transpose(1, 2), y[:, None].expand(-1, len(probes)), reduction="none"
        )  # [n_examples, n_probes]
        losses.mean(0).sum().backward()  # each probe's average loss, added up: no probe's loss reaches another
        opt.step()
    with torch.no_grad():  # fold the centring and scaling into the weights, so each probe reads raw activations
        for j, probe in enumerate(probes):
            probe.weight.copy_(weight[j] / scale[j])
            probe.bias.copy_(bias[j] - probe.weight @ mean[j])
    return probes


@torch.no_grad()
def probe_accuracy(probe, x, labels):
    """Score a probe: the share of examples it puts in the right class.

    Args:
        probe (torch.nn.Linear): A probe from train_probe.
        x (torch.Tensor): Activations it did not train on, shape [n_examples, d_model].
        labels (list[int]): The true class of each example.

    Returns:
        float: Accuracy between 0 and 1. Compare it with the share of the most common class,
        which a probe that learned nothing also reaches.
    """
    y = torch.as_tensor(labels, device=x.device)
    return (probe(x.float()).argmax(-1) == y).float().mean().item()


def probe_each_layer(nn_model, train_prompts, train_labels, test_prompts, test_labels):
    """Train one probe per layer on some prompts and test it on others, to see where a property becomes readable.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        train_prompts (list[str]): Prompts to train on; the probes read each one's last word.
        train_labels (list[int]): The class of each training prompt, numbered from 0.
        test_prompts (list[str]): Different prompts to score the probes on.
        test_labels (list[int]): The class of each test prompt.

    Returns:
        list[float]: Test accuracy per layer, length n_layers.
    """
    train_x = last_word_residuals(nn_model, train_prompts)  # [n_train, n_layers, d_model]
    test_x = last_word_residuals(nn_model, test_prompts)
    probes = train_probes(train_x, train_labels)  # one per layer, trained together
    return [round(probe_accuracy(probe, test_x[:, i], test_labels), 3) for i, probe in enumerate(probes)]
