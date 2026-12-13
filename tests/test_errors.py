import random

from termo.errors import violation_types
from termo.game import feedback, is_consistent
from termo.wordlist import load_allowed


def test_tipos_basicos():
    h = [("amora", feedback("amora", "turma"))]          # BYBYG: m e r presentes, a fixo no fim
    assert violation_types("turma", h) == []
    assert "ignora_verde" in violation_types("termo", h)  # 5.ª letra não é a
    assert "reusa_excluida" in violation_types("sobra", h)  # o excluído
    assert "posicao_proibida" in violation_types("mirra", h)  # r na 4.ª posição, onde deu Y
    assert "ignora_amarela" in violation_types("pasta", h)  # falta m e r
    assert "repete_tentativa" in violation_types("amora", h)


def test_excede_contagem():
    h = [("arara", feedback("arara", "turma"))]          # BYBBG: exatamente 1 r, 1 a
    assert "excede_contagem" in violation_types("rarra", h)


def test_propriedade_consistente_sse_sem_violacoes():
    # para palavras e históricos aleatórios do dicionário real:
    # is_consistent(w, h) <=> violation_types(w, h) não tem tipos (sem contar a repetição)
    allowed = load_allowed()
    rng = random.Random(42)
    for _ in range(300):
        target = rng.choice(allowed)
        h = [(g, feedback(g, target)) for g in rng.sample(allowed, rng.randint(1, 3))]
        for w in rng.sample(allowed, 20):
            tipos = [t for t in violation_types(w, h) if t != "repete_tentativa"]
            assert is_consistent(w, h) == (tipos == []), (w, h, tipos)
