from termo.player import play_llm

ALLOWED = ["termo", "turma", "amora", "arara", "sorte", "curta", "rapaz", "forte"]


class FakeClient:
    """Devolve respostas pré-definidas e guarda os prompts recebidos."""
    model, temperature, num_predict = "fake", 0.0, 64

    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def chat(self, prompt):
        self.prompts.append(prompt)
        return {"text": self.answers.pop(0), "latency_s": 0.1, "prompt_tokens": 10,
                "gen_tokens": 5, "done_reason": "stop"}


def test_vitoria_com_invalidas_e_mal_formatada():
    c = FakeClient(["PALAVRA: xyzzy", "não sei", "PALAVRA: amora", "PALAVRA: turma"])
    moves, game = play_llm(c, "M0", "turma", ALLOWED)
    assert game["won"] and game["attempts"] == 2
    assert [m["invalid_reason"] for m in moves] == ["fora_do_dicionario", "mal_formatada", None, None]
    assert moves[0]["parsed_word"] == "xyzzy" and moves[1]["parsed_word"] is None
    assert game["n_invalid"] == 2 and game["n_malformed"] == 1
    # o 3.º prompt já mostra as rejeitadas
    assert "XYZZY" in c.prompts[2]


def test_violacao_de_restricoes_contada():
    # depois de amora/turma = BYBYG, 'termo' não é consistente
    c = FakeClient(["PALAVRA: amora", "PALAVRA: termo", "PALAVRA: turma"])
    moves, game = play_llm(c, "M1", "turma", ALLOWED)
    assert [m["consistent"] for m in moves] == [True, False, True]
    assert game["n_violations"] == 1


def test_tres_invalidas_seguidas_perde():
    c = FakeClient(["PALAVRA: aaaaa", "PALAVRA: bbbbb", "PALAVRA: ccccc"])
    moves, game = play_llm(c, "M0", "turma", ALLOWED)
    assert not game["won"] and game["attempts"] == 0 and len(moves) == 3


def test_m2_mostra_candidatos_por_frequencia():
    c = FakeClient(["PALAVRA: turma"])
    moves, game = play_llm(c, "M2", "turma", ALLOWED, ranked=ALLOWED[::-1], k=3)
    assert "FORTE, RAPAZ, CURTA" in c.prompts[0]
    assert moves[0]["n_candidates"] == len(ALLOWED)


def test_abertura_fixa_injetada_no_historico():
    # a 1.ª tentativa (amora) é injetada; o LLM só joga a partir da 2.ª
    c = FakeClient(["PALAVRA: turma"])
    moves, game = play_llm(c, "M1", "turma", ALLOWED, opening="amora")
    assert game["won"] and game["attempts"] == 2 and game["guesses"] == ["amora", "turma"]
    assert game["opening"] == "amora"
    # o 1.º prompt já mostra a abertura como uma jogada normal
    assert len(c.prompts) == 1 and "A M O R A -> B Y B Y G" in c.prompts[0]
    # a abertura fica registada como move injetado, que não conta como pedido ao LLM
    assert moves[0]["source"] == "abertura" and moves[0]["response"] is None
    assert moves[1]["source"] == "llm" and moves[1]["attempt_no"] == 2
    assert game["n_calls"] == 1 and game["n_violations"] == 0


def test_abertura_fixa_conta_para_as_6_tentativas():
    c = FakeClient(["PALAVRA: sorte"] * 5)
    moves, game = play_llm(c, "M0", "turma", ALLOWED, opening="amora")
    assert not game["won"] and game["attempts"] == 6 and game["n_calls"] == 5


def test_sem_abertura_todos_os_moves_sao_do_llm():
    c = FakeClient(["PALAVRA: turma"])
    moves, game = play_llm(c, "M0", "turma", ALLOWED)
    assert game["opening"] is None and moves[0]["source"] == "llm"
