import os

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(name, trust_remote_code=False, device=None, dtype=None):
    """Download (or load from the cache or a local folder) a model and its tokenizer.

    Args:
        name (str): Hugging Face repo id (e.g. "Qwen/Qwen3-0.6B") or a local directory.
        trust_remote_code (bool): Whether to run model code shipped inside the checkpoint.
        device (str | None): Device to load onto; None picks cuda, then mps, then cpu.
        dtype (torch.dtype | None): Weight precision; None picks float32 on cpu and bfloat16 elsewhere.

    Returns:
        tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]: The model in eval
        mode and its tokenizer; the model's device is model.device.
    """
    path = name if os.path.isdir(name) else snapshot_download(name)
    if device is None:
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    if dtype is None:
        dtype = torch.float32 if device == "cpu" else torch.bfloat16

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, trust_remote_code=trust_remote_code
    ).to(device).eval()
    return model, tok


@torch.no_grad()
def forward_pass(model, tok, prompt, temperature=1.0, top_k=None, top_p=None,
                 repetition_penalty=1.0, n_show=5, seed=None):
    """Run one forward pass on a prompt and pick the next token.

    Args:
        model (transformers.PreTrainedModel): The model from load_model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.
        temperature (float): 0 is greedy (argmax); below 1 is sharper; above 1 is flatter.
        top_k (int | None): Keep only the k most likely tokens; None turns this off.
        top_p (float | None): Keep the smallest set of tokens whose probabilities sum to p; None turns this off.
        repetition_penalty (float): Above 1 discourages tokens already in the prompt; 1.0 turns this off.
        n_show (int): How many top candidates to return.
        seed (int | None): Set for reproducible sampling.

    Returns:
        dict: "input_ids" (tensor [1, seq]), "logits" (tensor [1, seq, vocab]), "loss" (float, the
        loss on the prompt), "probs" (tensor [vocab], next-token probabilities after the sampling
        settings), "top" (list of (token, probability) pairs, length n_show), "next_token_id" (int)
        and "next_token" (str).
    """
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)    # [1, seq]
    out = model(input_ids=ids, labels=ids)                                # the forward pass
    logits = out.logits[0, -1].float().clone()                            # next-token logits [vocab]

    # Repetition penalty (as in HF / CTRL): push down logits of seen tokens
    if repetition_penalty != 1.0:
        seen = ids[0].unique()
        vals = logits[seen]
        logits[seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

    if temperature == 0:                                                  # greedy
        probs = torch.zeros_like(logits)
        probs[logits.argmax()] = 1.0
    else:
        logits = logits / temperature
        if top_k is not None:
            kth = logits.topk(min(top_k, logits.numel())).values[-1]
            logits[logits < kth] = float("-inf")
        if top_p is not None:
            sorted_logits, order = logits.sort(descending=True)
            cum = sorted_logits.softmax(-1).cumsum(-1)
            drop = cum - sorted_logits.softmax(-1) > top_p                # keep the token that crosses p
            logits[order[drop]] = float("-inf")
        probs = logits.softmax(-1)

    gen = torch.Generator(device=probs.device).manual_seed(seed) if seed is not None else None
    next_id = int(torch.multinomial(probs, 1, generator=gen))

    top = probs.topk(n_show)
    return {
        "input_ids": ids,
        "logits": out.logits,
        "loss": out.loss.item(),
        "probs": probs,
        "top": [(tok.decode(int(i)), p.item()) for p, i in zip(top.values, top.indices)],
        "next_token_id": next_id,
        "next_token": tok.decode(next_id),
    }