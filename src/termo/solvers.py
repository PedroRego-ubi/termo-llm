"""Baselines sem LLM: random_consistent (piso), top_frequency e entropy (teto).

Padrão de feedback codificado como inteiro 0-242 (base 3, posição i vale 3**i):
B = 0, Y = 1, G = 2.  Ex.: "BBBBB" = 0, "GGGGG" = 242.

A matriz pm[g, t] guarda o padrão da tentativa g contra o alvo t para todas as
palavras de `allowed` (5427 x 5427 uint8 ~ 29 MB). É calculada uma vez e guardada
em cache/.
"""
import random

import numpy as np

from termo.game import MAX_ATTEMPTS, Game, WORD_LEN

LETTER = {"B": 0, "Y": 1, "G": 2}
SYMBOL = "BYG"
POW3 = 3 ** np.arange(WORD_LEN)          # [1, 3, 9, 27, 81]


def encode(fb: str) -> int:
    return sum(LETTER[c] * 3 ** i for i, c in enumerate(fb))


def decode(code: int) -> str:
    out = []
    for _ in range(WORD_LEN):
        out.append(SYMBOL[code % 3])
        code //= 3
    return "".join(out)


def _to_array(words: list[str]) -> np.ndarray:
    return np.array([[ord(c) - 97 for c in w] for w in words], dtype=np.int8)


def pattern_matrix(guesses: list[str], targets: list[str], chunk: int = 256) -> np.ndarray:
    """Mesma lógica de game.feedback (duas passagens), vetorizada por blocos de tentativas."""
    G, T = _to_array(guesses), _to_array(targets)
    out = np.empty((len(guesses), len(targets)), dtype=np.uint8)
    for s in range(0, len(guesses), chunk):
        g = G[s:s + chunk]                                   # (c, 5)
        green = g[:, None, :] == T[None, :, :]               # (c, n, 5)
        # 1.ª passagem: stock de letras do alvo que não ficaram verdes, por letra (c, n, 26)
        stock = np.zeros((len(g), len(T), 26), dtype=np.int8)
        for i in range(WORD_LEN):
            not_green = ~green[:, :, i]
            stock[:, np.arange(len(T)), T[:, i]] += not_green
        code = (green * 2 * POW3).sum(axis=2)                # contribuição dos verdes
        # 2.ª passagem: amarelos da esquerda para a direita, enquanto houver stock
        for i in range(WORD_LEN):
            letra = g[:, i]                                  # (c,)
            disp = stock[np.arange(len(g)), :, letra]        # (c, n)
            yellow = (~green[:, :, i]) & (disp > 0)
            code += yellow * POW3[i]
            stock[np.arange(len(g)), :, letra] -= yellow
        out[s:s + chunk] = code
    return out


def expected_entropy(patterns: np.ndarray) -> float:
    """H = -sum_p P(p) log2 P(p), com P(p) = fração dos candidatos que dariam o padrão p."""
    counts = np.bincount(patterns, minlength=243)
    p = counts[counts > 0] / len(patterns)
    return float(-(p * np.log2(p)).sum())


class _MatrixSolver:
    def __init__(self, words: list[str], matrix: np.ndarray | None = None):
        self.words = list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.pm = pattern_matrix(self.words, self.words) if matrix is None else matrix

    def candidates(self, history: list[tuple[str, str]]) -> np.ndarray:
        """Índices das palavras consistentes com todo o histórico."""
        mask = np.ones(len(self.words), dtype=bool)
        for g, f in history:
            mask &= self.pm[self.index[g]] == encode(f)
        return np.flatnonzero(mask)


class RandomConsistentSolver(_MatrixSolver):
    """Escolhe ao acaso entre as palavras ainda consistentes (piso)."""

    def __init__(self, words, matrix=None, rng: random.Random | None = None):
        super().__init__(words, matrix)
        self.rng = rng or random.Random(42)

    def next_guess(self, history):
        return self.words[self.rng.choice(list(self.candidates(history)))]


class TopFrequencySolver(_MatrixSolver):
    """Joga sempre o candidato consistente mais frequente.

    `ranked` é a mesma ordem da lista de candidatos do M2 (wordlist.ranked_by_frequency),
    por isso este solver é o M2 com um "LLM" que escolhe sempre o 1.º da lista.
    """

    def __init__(self, words, matrix=None, ranked: list[str] | None = None):
        super().__init__(words, matrix)
        pos = {w: i for i, w in enumerate(ranked or self.words)}
        self.rank = np.array([pos[w] for w in self.words])     # posição de cada palavra

    def next_guess(self, history):
        cands = self.candidates(history)
        return self.words[cands[int(np.argmin(self.rank[cands]))]]


class EntropySolver(_MatrixSolver):
    """Escolhe a palavra que maximiza a entropia esperada do feedback (teto).

    1.ª jogada: avalia todas as palavras contra todas (calculada uma vez, guardável).
    Jogadas seguintes: avalia só entre os candidatos restantes (tentativa e alvo).
    Desempate: a primeira por ordem alfabética (determinístico).
    """

    def __init__(self, words, matrix=None, first_guess: str | None = None):
        super().__init__(words, matrix)
        self.first_guess = first_guess

    def best_among(self, cands: np.ndarray) -> str:
        sub = self.pm[np.ix_(cands, cands)]                 # tentativas x alvos possíveis
        h = [expected_entropy(row) for row in sub]
        return self.words[cands[int(np.argmax(h))]]         # argmax devolve o 1.º empate

    def next_guess(self, history):
        if not history:
            if self.first_guess is None:
                self.first_guess = self.best_among(np.arange(len(self.words)))
            return self.first_guess
        return self.best_among(self.candidates(history))


def play(solver, target: str, allowed: set[str], max_attempts: int = MAX_ATTEMPTS) -> dict:
    """Joga um jogo completo no motor do jogo (game.Game)."""
    game = Game(target, allowed)
    while not game.over:
        game.guess(solver.next_guess(game.history))
    return {"target": target, "won": game.won, "attempts": game.n_attempts,
            "history": list(game.history)}
