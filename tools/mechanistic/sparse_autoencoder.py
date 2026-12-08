"""Sparse autoencoder (SAE): split one layer's residual stream into many sparse directions, called latents."""

import torch

from tools.core.generation import decode_residual, encode, same_length_groups
from tools.core.observations import get_residual


class SparseAutoencoder(torch.nn.Module):
    """A TopK sparse autoencoder (Gao et al. 2024, https://arxiv.org/abs/2406.04093).

    It rebuilds each vector from only k of its n_latents directions. Keeping exactly k latents
    replaces the L1 penalty of the first SAEs, so there is no sparsity weight to tune.
    """

    def __init__(self, d_model, n_latents, k):
        """Make an untrained SAE.

        Args:
            d_model (int): Width of the vectors it reads, e.g. the residual stream's.
            n_latents (int): Number of directions in the dictionary; usually several times d_model.
            k (int): How many latents may be on for each vector.
        """
        super().__init__()
        self.k = k
        self.encoder = torch.nn.Linear(d_model, n_latents)
        self.decoder = torch.nn.Linear(n_latents, d_model)              # decoder.weight[:, i] is latent i's direction
        self.decoder.weight.data = self.encoder.weight.data.T.clone()  # start each latent writing what it reads

    def encode(self, x):
        """Find each vector's latents: the k largest of ReLU(encoder(x - decoder.bias)), the rest set to 0.

        Args:
            x (torch.Tensor): Vectors, shape [..., d_model].

        Returns:
            torch.Tensor: Latent activations, shape [..., n_latents], at most k of them non-zero per vector.
        """
        pre = torch.relu(self.encoder(x - self.decoder.bias))
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, top.values)

    def forward(self, x):
        """Rebuild vectors from their latents.

        Args:
            x (torch.Tensor): Vectors, shape [..., d_model].

        Returns:
            torch.Tensor: The rebuilt vectors, shape [..., d_model].
        """
        return self.decoder(self.encode(x))


def collect_residuals(nn_model, prompts, layer):
    """Run the prompts and pool every word's residual stream after one layer, to train an SAE on.

    Each prompt's first word is left out: in many models its residual stream is far larger than the
    others' (attention uses it as a resting place) and would dominate training. Prompts with the same
    number of tokens run together as one batch, and each run stops after the layer.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        prompts (list[str]): The texts to run; published SAEs use millions of words.
        layer (int): Layer index, starting at 0.

    Returns:
        torch.Tensor: The pooled vectors, shape [n_words, d_model], prompt after prompt in the order given.
    """
    rows = {}
    for group in same_length_groups(nn_model.tokenizer, prompts):
        hs = get_residual(nn_model, [prompts[i] for i in group], layer)  # [len(group), seq, d_model]
        rows.update(zip(group, hs[:, 1:]))
    return torch.cat([rows[i] for i in range(len(prompts))])


def train_sae(acts, n_latents, k, steps=1000, batch_size=256, lr=0.001):
    """Train a TopK SAE to rebuild a pile of vectors.

    Args:
        acts (torch.Tensor): Training vectors, shape [n_vectors, d_model], e.g. from collect_residuals.
        n_latents (int): Number of directions in the dictionary.
        k (int): How many latents may be on for each vector.
        steps (int): Training steps, each on batch_size vectors drawn at random.
        batch_size (int): Vectors per step.
        lr (float): Learning rate (Adam).

    Returns:
        SparseAutoencoder: The trained SAE, on the same device as acts. Every latent's direction has
        length 1, so a latent's activation is how far it moves the vector.
    """
    acts = acts.float()
    sae = SparseAutoencoder(acts.shape[-1], n_latents, k).to(acts.device)
    sae.decoder.bias.data = acts.mean(0)  # start from the average vector
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        batch = acts[torch.randint(len(acts), (batch_size,), device=acts.device)]
        loss = (sae(batch) - batch).pow(2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae.decoder.weight /= sae.decoder.weight.norm(dim=0, keepdim=True)
    return sae


@torch.no_grad()
def sae_quality(sae, acts):
    """Check an SAE on vectors: how much of them it keeps, and how many latents it never uses.

    Args:
        sae (SparseAutoencoder): A trained SAE.
        acts (torch.Tensor): Vectors to check on, shape [n_vectors, d_model]; ideally not the training ones.

    Returns:
        dict: "variance_explained", 1 for a perfect rebuild and 0 for no better than the average vector;
        and "dead_fraction", the share of latents that are 0 on every vector (wasted).
    """
    acts = acts.float()
    z = sae.encode(acts)
    error = (sae.decoder(z) - acts).pow(2).sum()
    spread = (acts - acts.mean(0)).pow(2).sum()
    return {
        "variance_explained": round(1 - (error / spread).item(), 3),
        "dead_fraction": round((z.amax(0) == 0).float().mean().item(), 3),
    }


@torch.no_grad()
def top_activations(tok, sae, prompts, acts, latent, n):
    """Find the words that switch one latent on most strongly: the usual first look at what it stands for.

    It reads residual streams already collected, so looking at many latents runs the model no more.

    Args:
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        sae (SparseAutoencoder): An SAE trained on the layer acts were read after.
        prompts (list[str]): The texts to search.
        acts (torch.Tensor): collect_residuals(nn_model, prompts, layer) for these prompts, shape [n_words, d_model].
        latent (int): Index of the latent, in [0, n_latents).
        n (int): How many words to return.

    Returns:
        list[tuple[str, str, float]]: (word, its prompt, activation) triples, strongest first, length at
        most n; only words where the latent is on. Each prompt's first word is skipped, as in collect_residuals.

    Raises:
        ValueError: If acts does not have one row per word of the prompts (all but each prompt's first).
    """
    words = [(w, p) for p in prompts for w in tok.convert_ids_to_tokens(encode(tok, p)[0, 1:].tolist())]
    if len(words) != len(acts):
        raise ValueError(f"acts has {len(acts)} rows but the prompts have {len(words)} words after their first; "
                         "collect acts from these prompts with collect_residuals")
    z = sae.encode(acts.float())[:, latent]  # [n_words]
    found = [(w, p, round(a, 3)) for (w, p), a in zip(words, z.tolist()) if a > 0]
    return sorted(found, key=lambda f: f[2], reverse=True)[:n]


def latent_words(model, tok, sae, latent, n):
    """List the next words a latent's direction pushes toward, read through the unembedding.

    Most telling for latents of later layers, whose writes reach the output with fewer changes.

    Args:
        model (transformers.PreTrainedModel): The plain HF model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        sae (SparseAutoencoder): A trained SAE.
        latent (int): Index of the latent, in [0, n_latents).
        n (int): How many words to return.

    Returns:
        list[tuple[str, float]]: (word, probability) pairs, most likely first, length n.
    """
    return decode_residual(model, tok, sae.decoder.weight[:, latent], n)
