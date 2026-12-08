"""Tests for settings.py."""

from settings import load_settings


def test_default_file_has_all_four_sections():
    """settings.yaml has the model, loading, display and demo sections."""
    settings = load_settings()
    assert {"model", "loading", "display", "demo"} <= set(settings)


def test_values_keep_their_types():
    """Numbers come back as numbers, and a quoted string keeps its leading space."""
    settings = load_settings()
    assert isinstance(settings["display"]["n_show"], int)
    assert settings["demo"]["target"].startswith(" ")


def test_reads_any_yaml_file_it_is_given(tmp_path):
    """Passing a path reads that file instead of settings.yaml."""
    path = tmp_path / "my_settings.yaml"
    path.write_text("display:\n  n_show: 3\n")
    assert load_settings(path) == {"display": {"n_show": 3}}
