# SPDX-License-Identifier: GPL-3.0-or-later
"""Source checkouts use the workspace version. build.py freezes it in the ZIP."""
from pathlib import Path
import tomllib

with (Path(__file__).resolve().parents[3] / "Cargo.toml").open("rb") as manifest:
    VERSION = tomllib.load(manifest)["workspace"]["package"]["version"]
