from termo.game import feedback
from termo.llm import build_prompt, constraints, parse_word


# ---------- parser ----------

def test_parser_formato_normal():
    assert parse_word("Penso que é casas.\nPALAVRA: casas") == "casas"


def test_parser_maiusculas_acentos_markdown():
    assert parse_word("PALAVRA: **OPÇÃO**") == "opcao"
    assert parse_word("palavra: \"Termo\".") == "termo"
    assert parse_word("Palavra:turma") == "turma"


def test_parser_letras_separadas_por_espacos():
    assert parse_word("PALAVRA: C A S A S") == "casas"


def test_parser_usa_a_ultima_linha_palavra():
    texto = "Talvez PALAVRA: arara? Não.\nPALAVRA: turma"
    assert parse_word(texto) == "turma"


def test_parser_sem_linha_palavra_devolve_none():
    assert parse_word("A resposta é casas") is None
    assert parse_word("") is None
    assert parse_word("PALAVRA:") is None


def test_parser_devolve_o_que_la_esta_mesmo_que_invalido():
    # validade é decidida pelo jogo (allowed), não pelo parser
    assert parse_word("PALAVRA: NÃO É") == "nao"
    assert parse_word("PALAVRA: ENFORC") == "enforc"


# ---------- resumo de restrições (M1) ----------

def h(*pairs):
    return [(g, feedback(g, t)) for g, t in pairs]


def test_restricoes_verdes_amarelos_excluidas():
    c = constraints(h(("seria", "chave"), ("poder", "chave")))
    # seria/chave = BYBBY ; poder/chave = BBBYB
    assert c["fixed"] == {}
    assert c["forbidden"]["e"] == {1, 3}
    assert c["forbidden"]["a"] == {4}
    assert c["excluded"] == {"s", "r", "i", "p", "o", "d"}
    assert c["min"] == {"e": 1, "a": 1}


def test_restricoes_contagem_exata_com_letra_repetida():
    # ossos contra sorte = YYBBB: há exatamente 1 'o' e exatamente 1 's'
    c = constraints(h(("ossos", "sorte"),))
    assert c["exact"] == {"o": 1, "s": 1}
    assert "o" not in c["excluded"] and "s" not in c["excluded"]


def test_restricoes_minimo_sem_exato():
    # arara contra turma = BYBBG: o 'a' verde + os 'a' a B -> exatamente 1 'a';
    # o 'r' amarelo + o 2.º 'r' a B -> exatamente 1 'r' 
    c = constraints(h(("arara", "turma"),))
    assert c["exact"]["a"] == 1
    assert c["min"]["r"] == 1 and "r" in c["exact"]  # 2.º r é B -> exatamente 1
    assert c["fixed"] == {4: "a"}


def test_restricoes_minimo_dois():
    # casas contra sacas = YGYGG: 2 'a' (ambos verdes ou amarelos), 2 's', 1 'c'
    c = constraints(h(("casas", "sacas"),))
    assert c["min"]["a"] == 2 and c["min"]["s"] == 2
    assert "a" not in c["exact"]


# ---------- prompts ----------

HIST = h(("seria", "turma"),)   # BBGBG


def test_prompt_m0_sem_resumo_nem_candidatos():
    p = build_prompt("M0", HIST)
    assert "seria" in p.lower() and "BBGBG" in p
    assert "Resumo" not in p and "Candidatos" not in p
    assert "PALAVRA: <a sua palavra de 5 letras>" in p


def test_prompt_m1_tem_letras_separadas_e_resumo():
    p = build_prompt("M1", HIST)
    assert "S E R I A" in p and "B B G B G" in p
    assert "Resumo" in p and "Candidatos" not in p


def test_prompt_m2_tem_candidatos():
    p = build_prompt("M2", HIST, candidates=["turma", "curta"])
    assert "Candidatos" in p and "TURMA" in p and "CURTA" in p


def test_prompt_inclui_rejeitadas():
    p = build_prompt("M0", HIST, rejected=[("xyzzy", "fora_do_dicionario")])
    assert "XYZZY" in p
