import pytest

from termo.game import feedback, is_consistent, Game

# Mandatory scoring cases (repeated-letter edge cases)
CASOS = [
    ("termo", "termo", "GGGGG"),
    ("rapaz", "arara", "YYBYB"),
    ("amora", "turma", "BYBYG"),
    ("arara", "turma", "BYBBG"),
    ("casas", "sacas", "YGYGG"),
    ("ossos", "sorte", "YYBBB"),
    ("aaaaa", "arara", "GBGBG"),
]


@pytest.mark.parametrize("guess,target,esperado", CASOS)
def test_feedback_casos_obrigatorios(guess, target, esperado):
    assert feedback(guess, target) == esperado


def test_feedback_tudo_errado():
    assert feedback("pulsy", "termo") == "BBBBB"


def test_consistencia():
    historico = [("rapaz", "YYBYB")]
    assert is_consistent("arara", historico)
    assert not is_consistent("termo", historico)
    # sem histórico, tudo é consistente
    assert is_consistent("termo", [])


ALLOWED = {"termo", "arara", "rapaz", "turma", "amora", "sorte", "ossos"}


def test_jogo_vitoria():
    g = Game("turma", ALLOWED)
    r = g.guess("amora")
    assert r.valid and r.feedback == "BYBYG"
    assert not g.over
    r = g.guess("turma")
    assert r.feedback == "GGGGG"
    assert g.won and g.over
    assert g.n_attempts == 2


def test_invalida_nao_gasta_tentativa():
    g = Game("turma", ALLOWED)
    r = g.guess("xxxxx")
    assert not r.valid and r.feedback is None
    assert g.n_attempts == 0
    assert g.n_invalid_total == 1
    assert not g.over


def test_normaliza_a_tentativa():
    g = Game("turma", ALLOWED)
    r = g.guess("TÚRMA")
    assert r.valid and r.feedback == "GGGGG"


def test_tres_invalidas_seguidas_derrota():
    g = Game("turma", ALLOWED)
    for _ in range(3):
        g.guess("zzzzz")
    assert g.over and not g.won
    assert g.n_invalid_total == 3


def test_invalidas_seguidas_reiniciam_apos_valida():
    g = Game("turma", ALLOWED)
    g.guess("zzzzz")
    g.guess("zzzzz")
    g.guess("amora")          # válida: repõe o contador
    g.guess("zzzzz")
    g.guess("zzzzz")
    assert not g.over
    assert g.n_invalid_total == 4


def test_seis_tentativas_derrota():
    g = Game("turma", ALLOWED)
    for w in ["amora", "termo", "rapaz", "arara", "sorte", "ossos"]:
        g.guess(w)
    assert g.over and not g.won
    assert g.n_attempts == 6
    with pytest.raises(RuntimeError):
        g.guess("turma")
