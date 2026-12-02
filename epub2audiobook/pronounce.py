"""Respelling of words the speech engines get wrong ("Wyrd = Weird")."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

PRONUNCIATIONS_FILE = Path.home() / ".epub2audiobook" / "pronunciations.txt"


def parse_rules(lines: Iterable[str]) -> dict[str, str]:
    """'written = spoken' lines -> {written (lower case): spoken}. Blank lines and # comments are skipped."""
    rules: dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        written, eq, spoken = (x.strip() for x in line.partition("="))
        if not (written and eq and spoken):
            raise ValueError(f"not a 'written = spoken' pronunciation: {line!r}")
        rules[written.replace("’", "'").lower()] = spoken
    return rules


def load_rules(path: Path = PRONUNCIATIONS_FILE) -> dict[str, str]:
    return parse_rules(path.read_text(encoding="utf-8").splitlines()) if path.is_file() else {}


def load_text(path: Path = PRONUNCIATIONS_FILE) -> str:
    """The file as written, for editing; a commented example if there is none yet."""
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return "# written = spoken (whole words, any capitalisation), for example:\n# Wyrd = Weird\n"


def save_text(text: str, path: Path = PRONUNCIATIONS_FILE) -> None:
    """Raises ValueError, without saving, if a line is not a valid rule."""
    parse_rules(text.splitlines())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip("\n") + "\n", encoding="utf-8")


def respell(text: str, rules: dict[str, str]) -> str:
    """Replace whole words, in any capitalisation. Expects text that went through normalize_text."""
    if not rules:
        return text
    words = "|".join(re.escape(w) for w in sorted(rules, key=len, reverse=True))

    def repl(m: re.Match) -> str:
        spoken = rules[m.group(0).lower()]
        return spoken[0].upper() + spoken[1:] if m.group(0)[0].isupper() else spoken
    return re.sub(rf"(?<!\w)(?:{words})(?!\w)", repl, text, flags=re.I)
