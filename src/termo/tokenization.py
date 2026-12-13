"""RQ4 (leve, sem inferência): quantos tokens ocupa cada palavra de 5 letras.

O qwen2.5:3b e o qwen2.5:7b usam o MESMO tokenizador (verificado: vocabulário e
configuração iguais), por isso há uma só tabela. Conta-se a palavra em 3 formas:
- texto:    " opção"     (como aparece num texto corrido em português: minúsculas, acentos,
                          espaço antes, que no BPE fica colado ao token);
- prompt:   " OPCAO"     (como o modelo a vê e a escreve no jogo: maiúsculas sem acentos,
                          depois de "PALAVRA:" ou de "1.");
- separada: "O P C A O"  (letras separadas por espaço, como no M1/M2).
"""
from termo.normalize import normalize

FORMS = {
    "texto": lambda d: " " + d.lower(),
    "prompt": lambda d: " " + normalize(d).upper(),
    "separada": lambda d: " ".join(normalize(d).upper()),
}


def token_counts(tok, displays: list[str]) -> list[dict]:
    """Uma linha por palavra (forma acentuada em `displays`) com o nº de tokens de cada forma."""
    rows = []
    for d in displays:
        row = {"word": normalize(d), "display": d}
        for name, f in FORMS.items():
            ids = tok.encode(f(d), add_special_tokens=False)
            row[f"tok_{name}"] = len(ids)
            if name == "prompt":
                row["pieces_prompt"] = [tok.decode([i]) if hasattr(tok, "decode") else i
                                        for i in ids]
        rows.append(row)
    return rows
