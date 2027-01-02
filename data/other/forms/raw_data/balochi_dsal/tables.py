"""The small tables of decisions beside this file: fields between bars, comments behind a number sign."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).parent
CLAUDE = "claude-opus-5-6"                                        # stands behind what no printed book says


def lines(name: str) -> list[str]:
    text = (HERE / name).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def rows_of(name: str) -> list[list[str]]:
    return [[part.strip() for part in line.split("|")] for line in lines(name)]
