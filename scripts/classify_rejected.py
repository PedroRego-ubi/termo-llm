"""Classificação das palavras rejeitadas (results/rejected_words.csv, de error_analysis.py).

Separa os erros do modelo das limitações do dicionário `allowed`.
A classificação é MANUAL (feita a 11/12 sobre as 218 palavras distintas das corridas
completas; revista pelo Pedro). Uma palavra "existe" se estiver num dicionário de
português (Priberam/Houaiss), incluindo plurais e formas verbais.

Categorias:
  comprimento             não tem 5 letras depois da normalização (erro do modelo)
  existe_fora_dicionario  palavra portuguesa que falta no `allowed` (limitação do dicionário)
  nome_proprio_sigla      nome próprio ou sigla (não é jogada válida no Termo)
  outra_lingua            palavra de outra língua (ex.: inglês, espanhol, italiano)
  nao_existe              fragmento, palavra truncada ou inventada (erro do modelo)

Escreve results/rejected_classified.csv e imprime o resumo (distintas e ocorrências).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

EXISTE = {"sarau", "carma", "coche", "coima", "meloa", "monos", "nonas", "herma",
          "idear", "ideam",
          "perro"}   # PT: "fechadura perra" (Priberam); pode ter sido o espanhol "cão"
NOME_SIGLA = {"renan", "macau", "marin", "serpa", "petro", "secom", "supla"}
OUTRA_LINGUA = {"ideas", "cocoa", "siren", "mondo", "sever", "carat", "ceros",
                "soare"}  # "soare": abertura conhecida do Wordle em inglês


def categoria(word: str, reason: str) -> str:
    if reason == "comprimento":
        return "comprimento"
    if word in EXISTE:
        return "existe_fora_dicionario"
    if word in NOME_SIGLA:
        return "nome_proprio_sigla"
    if word in OUTRA_LINGUA:
        return "outra_lingua"
    return "nao_existe"


def main():
    r = pd.read_csv(ROOT / "results" / "rejected_words.csv", keep_default_na=False)
    r["categoria"] = [categoria(w, why) for w, why in zip(r["parsed_word"], r["invalid_reason"])]
    r.to_csv(ROOT / "results" / "rejected_classified.csv", index=False)
    s = r.groupby("categoria").agg(distintas=("parsed_word", "size"), ocorrencias=("n", "sum"))
    s["pct_ocorrencias"] = (100 * s["ocorrencias"] / s["ocorrencias"].sum()).round(1)
    print(s.sort_values("ocorrencias", ascending=False).to_string())
    print("\nexiste_fora_dicionario:",
          ", ".join(r.loc[r["categoria"] == "existe_fora_dicionario", "parsed_word"]))


if __name__ == "__main__":
    main()
