# Copyright 2026 Cisco Systems, Inc. and its affiliates
# Apache-2.0

"""Participant-facing LRAC submission validator and packager."""

import sys
from pathlib import Path


def main() -> int:
    try:
        from .submission2026 import main as validate
    except ModuleNotFoundError as error:
        if error.name not in {"numpy", "openpyxl", "pypdf", "soundfile"}:
            raise
        print("Install the validator extra: uv sync --extra validator --no-dev", file=sys.stderr)
        return 2
    return validate(contract_path=Path(__file__).with_name("contract.json"))
