"""Reading two-column text files (wavelength, value) written with decimal points or decimal commas."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable, List, Tuple

_NUMBER_START = re.compile(r"""^["'\s]*[-+]?[.,]?\d""")


def _to_float(token: str, decimal_comma: bool) -> float:
    """'0,0123' or '1.234,5' (decimal comma), '0.0123' or '1,234.5' (decimal point)."""
    t = token.strip().strip("\"'").strip()
    return float(t.replace(".", "").replace(",", ".") if decimal_comma else t.replace(",", ""))


def _split(lines: List[str]) -> Tuple[List[List[str]], bool]:
    """Columns of every data line, and whether the commas inside the columns may be decimal commas."""
    if any(";" in s for s in lines):
        return [s.split(";") for s in lines], True
    if any("\t" in s for s in lines):
        rows = [[c for c in s.split("\t") if c.strip()] for s in lines]
        if all(len(r) >= 2 for r in rows):
            return rows, True
    rows = [s.split() for s in lines]
    if any(len(r) >= 2 for r in rows) and not any(c.endswith(",") or c.startswith(",") for r in rows for c in r[:2]):
        return rows, True  # columns separated by spaces: a comma inside a column is a decimal comma
    return [[c for c in re.split(r"[,\s]+", s) if c] for s in lines], False


def two_columns(lines: Iterable[str], name: str) -> List[Tuple[float, float]]:
    """The first two columns of all data lines. Header lines (not starting with a number) are skipped.

    Columns may be separated by semicolons, tabs, spaces or commas. With semicolons, tabs or spaces a comma is
    a decimal comma, as in files saved by a German Excel. A file whose commas could be either is refused: guessing
    would change the values without anyone noticing.
    """
    data = [s for s in (ln.strip() for ln in lines) if s and _NUMBER_START.match(s)]
    if not data:
        return []
    rows, may_be_decimal = _split(data)
    cells = [c for r in rows for c in r[:2]]
    decimal_comma = False
    if may_be_decimal:
        both = [c for c in cells if "," in c and "." in c]
        decimal_comma = all(c.rfind(",") > c.rfind(".") for c in both) if both else any("," in c for c in cells)
        if not both and decimal_comma and any("." in c for c in cells):
            raise ValueError(f"{name}: some numbers use a decimal point and others a decimal comma. Use one of them.")
    elif any(len(r) > 2 for r in rows) and not any("." in s for s in data):
        raise ValueError(f"{name}: the commas could separate columns or be decimal commas (e.g. '{data[0]}'). "
                         "Separate the columns with semicolons or tabs, or use decimal points.")
    out = []
    for r in rows:
        try:
            pair = _to_float(r[0], decimal_comma), _to_float(r[1], decimal_comma)
        except (ValueError, IndexError):
            continue
        if not all(map(math.isfinite, pair)):
            raise ValueError(f"{name}: the value at {r[0]} is not a finite number.")
        out.append(pair)
    return out


def read_text(path: str | Path) -> str:
    """The text of a file: UTF-8 (with or without a byte-order mark), else Latin-1, as old Excel versions write."""
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")
