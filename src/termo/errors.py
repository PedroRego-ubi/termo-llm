"""Tipos de violação de restrições (para a análise de erros do Bloco 4).

Uma tentativa válida viola as restrições quando não é consistente com o histórico
(feedback(g, w) != f para algum (g, f)). Aqui decompõe-se a violação em tipos,
a partir do mesmo resumo de restrições que o M1/M2 mostram ao modelo (llm.constraints).
Uma tentativa pode ter vários tipos.
"""
from collections import Counter

from termo.llm import constraints

TYPES = ["ignora_verde", "reusa_excluida", "posicao_proibida", "ignora_amarela",
         "excede_contagem", "repete_tentativa"]


def violation_types(word: str, history: list[tuple[str, str]]) -> list[str]:
    c = constraints(history)
    n = Counter(word)
    out = []
    if any(word[i] != l for i, l in c["fixed"].items()):
        out.append("ignora_verde")              # não pôs uma letra verde no sítio
    if any(ch in c["excluded"] for ch in word):
        out.append("reusa_excluida")            # usa uma letra que não existe
    if any(i in c["forbidden"].get(ch, ()) for i, ch in enumerate(word)):
        out.append("posicao_proibida")          # letra amarela onde já se sabe que não está
    if any(n[l] < k for l, k in c["min"].items()):
        out.append("ignora_amarela")            # falta uma letra que se sabe existir
    if any(n[l] > k for l, k in c["exact"].items()):
        out.append("excede_contagem")           # mais ocorrências do que o feedback permite
    if word in {g for g, _ in history}:
        out.append("repete_tentativa")
    return out
