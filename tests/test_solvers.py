import math
import random

import numpy as np
import pytest

from termo.game import feedback, is_consistent
from termo.solvers import (
    EntropySolver,
    RandomConsistentSolver,
    TopFrequencySolver,
    decode,
    encode,
    expected_entropy,
    pattern_matrix,
    play,
)

WORDS = ["termo", "rapaz", "arara", "amora", "turma", "casas", "sacas",
         "ossos", "sorte", "aaaaa", "morte", "forte", "porte", "corte", "norte"]


def test_encode_decode_ida_e_volta():
    for code in range(243):
        assert encode(decode(code)) == code
    assert encode("BBBBB") == 0
    assert encode("GGGGG") == 242


def test_matriz_igual_a_funcao_feedback():
    pm = pattern_matrix(WORDS, WORDS, chunk=4)   # chunk pequeno para testar os blocos
    for i, g in enumerate(WORDS):
        for j, t in enumerate(WORDS):
            assert decode(int(pm[i, j])) == feedback(g, t), (g, t)


def test_matriz_casos_obrigatorios():
    casos = [("rapaz", "arara", "YYBYB"), ("ossos", "sorte", "YYBBB"),
             ("aaaaa", "arara", "GBGBG"), ("casas", "sacas", "YGYGG")]
    for g, t, f in casos:
        assert decode(int(pattern_matrix([g], [t])[0, 0])) == f


def test_matriz_pares_aleatorios():
    rng = random.Random(0)
    letras = "aeiorst"   # poucas letras -> muitas repetidas
    ws = ["".join(rng.choice(letras) for _ in range(5)) for _ in range(60)]
    pm = pattern_matrix(ws, ws, chunk=7)
    for i, g in enumerate(ws):
        for j, t in enumerate(ws):
            assert decode(int(pm[i, j])) == feedback(g, t)


def test_entropia_esperada():
    # todos os padrões diferentes -> log2(n); todos iguais -> 0
    assert expected_entropy(np.array([0, 1, 2, 3])) == pytest.approx(2.0)
    assert expected_entropy(np.array([5, 5, 5])) == pytest.approx(0.0)
    # 2 num grupo, 1 noutro, 1 noutro: H = -(1/2 log 1/2 + 2 * 1/4 log 1/4) = 1.5
    assert expected_entropy(np.array([7, 7, 1, 2])) == pytest.approx(1.5)


def test_random_consistent_so_joga_consistentes():
    solver = RandomConsistentSolver(WORDS, rng=random.Random(1))
    for target in ["turma", "sorte", "aaaaa"]:
        r = play(solver, target, set(WORDS))
        hist = []
        for g, f in r["history"]:
            assert is_consistent(g, hist)
            hist.append((g, f))
        assert r["won"]   # com 15 palavras, ganha sempre em <= 6


def test_entropia_ganha_e_joga_candidato_unico():
    solver = EntropySolver(WORDS)
    for target in WORDS:
        r = play(solver, target, set(WORDS))
        assert r["won"], target
    # com um só candidato restante, joga-o
    hist = [("sorte", feedback("sorte", "turma"))]
    cands = [w for w in WORDS if is_consistent(w, hist)]
    if len(cands) == 1:
        assert solver.next_guess(hist) == cands[0]


def test_primeira_jogada_maximiza_entropia():
    solver = EntropySolver(WORDS)
    pm = pattern_matrix(WORDS, WORDS)
    melhor = max(expected_entropy(pm[i]) for i in range(len(WORDS)))
    g = solver.next_guess([])
    assert expected_entropy(pm[WORDS.index(g)]) == pytest.approx(melhor)
    assert math.isfinite(melhor)


def test_top_frequencia_joga_o_consistente_mais_frequente():
    # ordem de "frequência" inventada: a ordem da lista dada ao solver
    ranked = ["norte", "corte", "porte", "forte", "morte", "sorte", "termo", "turma",
              "rapaz", "arara", "amora", "casas", "sacas", "ossos", "aaaaa"]
    solver = TopFrequencySolver(WORDS, ranked=ranked)
    assert solver.next_guess([]) == "norte"                  # sem histórico: o 1.º
    hist = [("norte", feedback("norte", "sorte"))]           # BGGGG: corte..sorte
    cands = [w for w in ranked if is_consistent(w, hist)]
    assert solver.next_guess(hist) == cands[0] == "corte"
    for target in WORDS:                                      # só joga consistentes
        r = play(solver, target, set(WORDS))
        h = []
        for g, f in r["history"]:
            assert is_consistent(g, h)
            h.append((g, f))
