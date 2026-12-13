"""Corre os baselines (random_consistent, top_frequency e entropy) nos alvos fixos.

top_frequency usa a mesma ordem da lista de candidatos do M2 (wordlist.ranked_by_frequency).

Saída: results/baselines.csv (uma linha por solver x alvo) e tabela resumo no ecrã.
A matriz de padrões (allowed x allowed) e a 1.ª jogada da entropia ficam em cache/.
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from termo.metrics import wilson  # noqa: E402
from termo.solvers import (EntropySolver, RandomConsistentSolver, TopFrequencySolver,  # noqa: E402
                           pattern_matrix, play)
from termo.wordlist import load_display_map, ranked_by_frequency  # noqa: E402

SEED = 42
PROC = ROOT / "data" / "processed"
CACHE = ROOT / "cache"
OUT = ROOT / "results" / "baselines.csv"


def load_matrix(allowed: list[str]) -> np.ndarray:
    key = hashlib.sha1("\n".join(allowed).encode()).hexdigest()[:12]
    path = CACHE / f"pattern_matrix_{key}.npy"
    if path.exists():
        return np.load(path)
    t0 = time.time()
    pm = pattern_matrix(allowed, allowed)
    CACHE.mkdir(exist_ok=True)
    np.save(path, pm)
    print(f"matriz {pm.shape} calculada em {time.time() - t0:.1f} s -> {path.name}")
    return pm


def first_guess(solver: EntropySolver, allowed: list[str]) -> str:
    key = hashlib.sha1("\n".join(allowed).encode()).hexdigest()[:12]
    path = CACHE / f"entropy_first_{key}.json"
    if path.exists():
        return json.loads(path.read_text())["first_guess"]
    t0 = time.time()
    g = solver.next_guess([])
    path.write_text(json.dumps({"first_guess": g}))
    print(f"1.ª jogada da entropia: {g} ({time.time() - t0:.1f} s)")
    return g


def main() -> None:
    allowed = (PROC / "allowed.txt").read_text(encoding="utf-8").split()
    targets = (PROC / "targets.txt").read_text(encoding="utf-8").split()
    allowed_set = set(allowed)
    pm = load_matrix(allowed)

    entropy = EntropySolver(allowed, pm)
    entropy.first_guess = first_guess(entropy, allowed)
    top = TopFrequencySolver(allowed, pm, ranked=ranked_by_frequency(allowed, load_display_map()))

    rows = []
    for pos, target in enumerate(targets, 1):
        # seed por alvo: o resultado de um alvo não depende da ordem dos outros
        rnd = RandomConsistentSolver(allowed, pm, rng=random.Random(f"{SEED}-{target}"))
        for name, solver in [("random_consistent", rnd), ("top_frequency", top),
                             ("entropy", entropy)]:
            r = play(solver, target, allowed_set)
            rows.append({"solver": name, "pos": pos, "target": target, "won": r["won"],
                         "attempts": r["attempts"],
                         "guesses": " ".join(g for g, _ in r["history"]),
                         "feedbacks": " ".join(f for _, f in r["history"])})
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"gravado {OUT.relative_to(ROOT)} ({len(df)} linhas)\n")

    for subset, n in [("todos", len(targets)), ("50 primeiros", 50), ("30 primeiros", 30)]:
        print(f"== {subset} os alvos (n={n})")
        for name, g in df[df.pos <= n].groupby("solver", sort=False):
            k = int(g.won.sum())
            lo, hi = wilson(k, len(g))
            dist = g[g.won].attempts.value_counts().reindex(range(1, 7), fill_value=0)
            print(f"  {name:18s} vitórias {k}/{len(g)} = {k/len(g):.0%} "
                  f"[IC95 {lo:.0%}–{hi:.0%}]  média tentativas (vitórias) "
                  f"{g[g.won].attempts.mean():.2f}  distribuição 1–6: {list(dist)}  "
                  f"derrotas: {len(g) - k}")


if __name__ == "__main__":
    main()
