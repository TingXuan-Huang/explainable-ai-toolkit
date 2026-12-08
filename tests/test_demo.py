"""End-to-end check: demo.py runs every tool once, here on the tiny model instead of Qwen3.5."""

from tiny_transformer import make_model, make_tokenizer, wrap


def test_demo_runs_every_tool_on_the_tiny_model(monkeypatch, capsys):
    import demo

    tiny, tok = make_model(), make_tokenizer()
    monkeypatch.setattr(demo, "load_model", lambda *args, **kwargs: (tiny, tok, None))
    monkeypatch.setattr(demo, "to_nnsight", lambda model, processor: wrap(model, tok))
    demo.main()
    printed = capsys.readouterr().out
    for section in ["logit lens", "MLP ablation", "activation patching", "neurons in layer",
                    "heads in layer", "steered toward", "saliency (gradient x input)"]:
        assert section in printed
