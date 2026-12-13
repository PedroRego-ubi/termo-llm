"""Carregar as listas de palavras de data/processed/ (geradas por scripts/build_wordlists.py)."""
import json
from pathlib import Path

from wordfreq import word_frequency

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"


def load_allowed() -> list[str]:
    return (PROC / "allowed.txt").read_text(encoding="utf-8").split()


def load_targets() -> list[str]:
    return (PROC / "targets.txt").read_text(encoding="utf-8").split()


def load_display_map() -> dict[str, str]:
    return json.loads((PROC / "display_map.json").read_text(encoding="utf-8"))


def ranked_by_frequency(allowed: list[str], display_map: dict[str, str]) -> list[str]:
    """allowed ordenado por frequência (wordfreq 'pt', forma acentuada), desempate alfabético."""
    freq = {w: word_frequency(display_map[w], "pt") for w in allowed}
    return sorted(allowed, key=lambda w: (-freq[w], w))
