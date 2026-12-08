"""Read settings.yaml, the one place every setting is written."""

from pathlib import Path

import yaml  # PyYAML; installed together with transformers

SETTINGS_FILE = Path(__file__).parent / "settings.yaml"


def load_settings(path=SETTINGS_FILE):
    """Read the settings file into a nested dict.

    Args:
        path (str | pathlib.Path): The YAML file to read; defaults to settings.yaml in the project folder.

    Returns:
        dict: The settings, with the sections model, loading, display and demo,
        e.g. load_settings()["display"]["n_show"].
    """
    with open(path) as f:
        return yaml.safe_load(f)
