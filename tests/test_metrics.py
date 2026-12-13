import pytest

from termo.metrics import wilson


def test_wilson_valores_conhecidos():
    # 50/100 -> [0.404, 0.596] (valor de referência, z = 1.96)
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)


def test_wilson_extremos_ficam_em_0_1():
    lo, hi = wilson(100, 100)
    assert hi == pytest.approx(1.0) and 0.95 < lo < 1.0
    lo, hi = wilson(0, 100)
    assert lo == pytest.approx(0.0) and 0.0 < hi < 0.05


import pandas as pd

from termo.metrics import summarize


def _toy():
    games = pd.DataFrame([
        {"run": "r", "model": "m", "mode": "M0", "target": "a", "won": True, "attempts": 3,
         "latency_s": 10.0, "gen_tokens": 30, "prompt_tokens": 900},
        {"run": "r", "model": "m", "mode": "M0", "target": "b", "won": False, "attempts": 6,
         "latency_s": 20.0, "gen_tokens": 60, "prompt_tokens": 1800},
    ])
    mv = lambda t, valid, reason, cons, src="llm": {  # noqa: E731
        "run": "r", "model": "m", "mode": "M0", "target": t, "source": src, "valid": valid,
        "invalid_reason": reason, "consistent": cons}
    moves = pd.DataFrame([
        mv("a", True, None, None, "abertura"),            # injetada: não conta
        mv("a", True, None, True), mv("a", True, None, False),
        mv("b", False, "mal_formatada", None), mv("b", False, "fora_do_dicionario", None),
        mv("b", True, None, True),
    ])
    return games, moves


def test_summarize():
    s = summarize(*_toy()).iloc[0]
    assert s["jogos"] == 2 and s["vitorias"] == 1 and s["taxa"] == 0.5
    assert s["tent_med_vitorias"] == 3
    assert s["pedidos"] == 5                   # sem o move da abertura
    assert s["pct_invalidas"] == 40.0          # 2 de 5 pedidos
    assert s["pct_mal_formatadas"] == 20.0     # 1 de 5
    assert s["pct_violacoes"] == pytest.approx(100 / 3)  # 1 de 3 válidas do LLM
    # só tentativas com histórico (a abertura conta como histórico; em "b" a única válida
    # é a 1.ª, sem histórico, e fica de fora): 1 violação em 2
    assert s["validas_c_hist"] == 2 and s["pct_violacoes_c_hist"] == 50.0
    assert s["lat_jogo_s"] == 15.0 and s["horas"] == pytest.approx(30 / 3600)


def test_trajetorias_distintas():
    # temperatura 0: dois alvos com a mesma sequência de respostas do LLM = 1 trajetória
    games = pd.DataFrame([
        {"run": "r", "model": "m", "mode": "M0", "target": t, "won": False, "attempts": 0,
         "latency_s": 1.0, "gen_tokens": 1, "prompt_tokens": 1} for t in "abc"])
    mv = lambda t, w: {"run": "r", "model": "m", "mode": "M0", "target": t, "source": "llm",  # noqa: E731
                       "valid": False, "invalid_reason": "comprimento", "consistent": None,
                       "parsed_word": w}
    moves = pd.DataFrame([mv("a", "abacax"), mv("a", "abacax"),
                          mv("b", "abacax"), mv("b", "abacax"),
                          mv("c", "abacax"), mv("c", None)])
    assert summarize(games, moves).iloc[0]["trajetorias"] == 2
