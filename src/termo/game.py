"""Motor do jogo Termo: feedback, consistência e estado de um jogo.

Feedback: G = letra na posição certa, Y = existe noutra posição, B = não existe (ou esgotada).
Trabalha só com palavras normalizadas (a-z, 5 letras).
"""
from collections import Counter
from dataclasses import dataclass, field

from termo.normalize import normalize

WORD_LEN = 5
MAX_ATTEMPTS = 6
MAX_INVALID_STREAK = 3


def feedback(guess: str, target: str) -> str:
    result = ["B"] * WORD_LEN
    # 1.ª passagem: verdes; contar as letras do alvo que não ficaram verdes
    restantes = Counter()
    for i in range(WORD_LEN):
        if guess[i] == target[i]:
            result[i] = "G"
        else:
            restantes[target[i]] += 1
    # 2.ª passagem: amarelos, da esquerda para a direita, enquanto houver "stock"
    for i in range(WORD_LEN):
        if result[i] == "G":
            continue
        if restantes[guess[i]] > 0:
            result[i] = "Y"
            restantes[guess[i]] -= 1
    return "".join(result)


def is_consistent(word: str, history: list[tuple[str, str]]) -> bool:
    """`word` é candidata se teria dado exatamente o mesmo feedback a cada tentativa."""
    return all(feedback(g, word) == f for g, f in history)


@dataclass
class GuessResult:
    word: str            # forma normalizada
    valid: bool
    feedback: str | None  # None se inválida


@dataclass
class Game:
    target: str
    allowed: set[str]
    history: list[tuple[str, str]] = field(default_factory=list)
    n_invalid_total: int = 0
    invalid_streak: int = 0
    won: bool = False
    lost: bool = False

    @property
    def n_attempts(self) -> int:
        return len(self.history)

    @property
    def over(self) -> bool:
        return self.won or self.lost

    def guess(self, raw_word: str) -> GuessResult:
        if self.over:
            raise RuntimeError("O jogo já terminou.")
        word = normalize(raw_word)
        if word not in self.allowed:
            # inválida: não gasta tentativa, mas conta para o limite de inválidas seguidas
            self.n_invalid_total += 1
            self.invalid_streak += 1
            if self.invalid_streak >= MAX_INVALID_STREAK:
                self.lost = True
            return GuessResult(word, False, None)
        self.invalid_streak = 0
        fb = feedback(word, self.target)
        self.history.append((word, fb))
        if fb == "G" * WORD_LEN:
            self.won = True
        elif self.n_attempts >= MAX_ATTEMPTS:
            self.lost = True
        return GuessResult(word, True, fb)
