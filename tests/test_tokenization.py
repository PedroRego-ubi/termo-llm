from termo.tokenization import FORMS, token_counts


class FakeTok:
    """Divide em blocos de 2 caracteres (o espaço inicial fica colado ao 1.º bloco)."""
    def encode(self, text, add_special_tokens=False):
        return [text[i:i + 2] for i in range(0, len(text), 2)]


def test_formas_da_palavra():
    assert FORMS["texto"]("opção") == " opção"
    assert FORMS["prompt"]("opção") == " OPCAO"
    assert FORMS["separada"]("opção") == "O P C A O"


def test_token_counts():
    rows = token_counts(FakeTok(), ["opção"])
    r = rows[0]
    assert r["word"] == "opcao" and r["display"] == "opção"
    assert r["tok_texto"] == 3          # " o|pç|ão"
    assert r["tok_prompt"] == 3         # " O|PC|AO"
    assert r["tok_separada"] == 5       # "O |P |C |A |O"
    assert r["pieces_prompt"] == [" O", "PC", "AO"]
