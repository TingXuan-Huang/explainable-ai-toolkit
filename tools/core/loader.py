import warnings

import torch
import transformers

MIN_TRANSFORMERS_MAJOR = 5  # a fact about this code, not a setting: AutoModelForMultimodalLM arrived in 5.0

# Checked before the import below, which would otherwise fail with a less helpful message.
if int(transformers.__version__.split(".")[0]) < MIN_TRANSFORMERS_MAJOR:
    raise ImportError(f"this toolkit needs transformers >= {MIN_TRANSFORMERS_MAJOR}, found {transformers.__version__}")

from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

# Only the newer multimodal checkpoints (e.g. Qwen3.5) load here.
# TODO(prototype): add text-only checkpoints such as Qwen3 back (AutoModelForCausalLM + AutoTokenizer)


def get_device():
    """Pick the best device this machine has.

    Returns:
        str: "cuda" if available, else "mps", else "cpu".
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name, revision, dtype, attn_implementation, use_kernels, device=None):
    """Load a multimodal checkpoint with its tokenizer and processor, frozen and in eval mode.

    Args:
        name (str): Hub repo id, e.g. "Qwen/Qwen3.5-0.8B".
        revision (str | None): Hub commit to pin; None loads the latest.
        dtype (str): A torch dtype name such as "float32".
        attn_implementation (str): Attention code path; "eager" is the one that returns attention weights.
        use_kernels (bool): Whether to use Hub kernels, which can fuse ops whose activations we want to see.
        device (str | None): Device to load onto; None picks cuda, then mps, then cpu.

    Returns:
        tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase, transformers.ProcessorMixin]:
        The model, its tokenizer, and the image+text processor that tokenizer belongs to. Loading the
        processor needs Pillow and torchvision (pip install pillow torchvision).
    """
    torch_dtype = getattr(torch, dtype)
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = AutoModelForMultimodalLM.from_pretrained(
        name, revision=revision, dtype=torch_dtype, attn_implementation=attn_implementation, use_kernels=use_kernels
    )
    model.to(device or get_device()).eval()
    model.requires_grad_(False)
    loaded_dtype = next(model.parameters()).dtype
    if loaded_dtype != torch_dtype:
        warnings.warn(f"asked for {torch_dtype} but the weights loaded as {loaded_dtype}")
    return model, processor.tokenizer, processor


def describe(model, revision):
    """Collect the facts to save next to every result, so runs can be compared.

    Args:
        model (transformers.PreTrainedModel): The plain HF model from load_model.
        revision (str | None): The Hub commit that was given to load_model.

    Returns:
        dict: Keys name, revision, class, n_layers, d_model, dtype, device,
        transformers and torch (the last two are package versions).
    """
    text_cfg = model.config.get_text_config()
    return {
        "name": model.config.name_or_path,
        "revision": revision or "latest",
        "class": type(model).__name__,
        "n_layers": text_cfg.num_hidden_layers,
        "d_model": text_cfg.hidden_size,
        "dtype": str(next(model.parameters()).dtype),
        "device": str(model.device),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
    }


def to_nnsight(model, processor):
    """Wrap the plain HF model so its insides can be read and edited inside a trace.

    Args:
        model (transformers.PreTrainedModel): The plain HF model from load_model.
        processor (transformers.ProcessorMixin): The processor from load_model.

    Returns:
        nnsight.TransformersModel: The wrapped model, sharing the same weights. It traces text alone,
        nn_model.trace(prompt), or text with images, nn_model.trace(prompt, images=[image]).
    """
    from nnsight import TransformersModel

    return TransformersModel(model, processor=processor, task="image-text-to-text")


def _next_word(nn_model, tok, prompt, **inputs):
    """Trace one prompt and read off the likeliest next word.

    Args:
        nn_model (nnsight.TransformersModel): The wrapped model.
        tok (transformers.PreTrainedTokenizerBase): The model's tokenizer.
        prompt (str): The text to run.
        **inputs: Extra trace inputs, e.g. images=[image].

    Returns:
        str: The most probable next token, decoded.
    """
    with nn_model.trace(prompt, **inputs):
        next_id = nn_model.output.logits[0, -1].argmax().save()
    return tok.decode(int(next_id))


def main():
    """Self-check: load the model in settings.yaml, then trace a text prompt and an image prompt.

    Returns:
        None: Prints the model's description and the next word from each trace.
    """
    from settings import load_settings  # top-level run config, not a core module; run from the project folder

    settings = load_settings()
    chosen, loading = settings["model"], settings["loading"]

    model, tok, processor = load_model(
        chosen["name"],
        chosen["revision"],
        dtype=loading["dtype"],
        attn_implementation=loading["attn_implementation"],
        use_kernels=loading["use_kernels"],
    )
    nn_model = to_nnsight(model, processor)
    print(describe(model, chosen["revision"]))
    print("text prompt:", repr(_next_word(nn_model, tok, settings["demo"]["clean_prompt"])))

    content = [{"type": "image"}, {"type": "text", "text": "What colour is this image?"}]
    image_prompt = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    image = Image.new("RGB", (224, 224), "red")
    print("image + text prompt:", repr(_next_word(nn_model, tok, image_prompt, images=[image])))


if __name__ == "__main__":  # from the project folder: python -m tools.core.loader
    main()
