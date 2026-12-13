from termo.normalize import normalize


def test_macas():
    assert normalize("Maçãs") == "macas"


def test_cedilha_conta_como_c():
    assert normalize("ç") == "c"
    assert normalize("Ç") == "c"


def test_acentos_e_maiusculas():
    assert normalize("ÁRVORE") == "arvore"
    assert normalize("pêssego") == "pessego"
    assert normalize("ação") == "acao"
    assert normalize("pinguim") == "pinguim"
    assert normalize("agüentar") == "aguentar"


def test_espacos_removidos_nas_pontas():
    assert normalize("  termo\n") == "termo"
