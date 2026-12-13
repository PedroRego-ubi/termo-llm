"""LLM: cliente Ollama, prompts M0/M1/M2 e parser da resposta.

Prompts sem estado: cada jogada é um pedido novo com o estado completo do jogo
(não há conversa acumulada), o que torna cada pedido reprodutível e de tamanho
controlado.
"""
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter

from termo.normalize import normalize

OLLAMA_URL = "http://localhost:11434"
PROMPT_VERSION = "v2"


# ---------------------------------------------------------------- cliente

class OllamaClient:
    def __init__(self, model: str, num_predict: int, temperature: float = 0.0,
                 seed: int = 42, keep_alive: str = "30m"):
        self.model, self.num_predict = model, num_predict
        self.temperature, self.seed, self.keep_alive = temperature, seed, keep_alive

    def _post(self, path: str, body: dict, timeout: int = 600) -> dict:
        req = urllib.request.Request(OLLAMA_URL + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def chat(self, prompt: str, retries: int = 3) -> dict:
        body = {"model": self.model, "stream": False, "keep_alive": self.keep_alive,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": self.temperature, "seed": self.seed,
                            "num_predict": self.num_predict}}
        for attempt in range(retries + 1):
            try:
                t0 = time.time()
                out = self._post("/api/chat", body)
                return {"text": out["message"]["content"],
                        "latency_s": round(time.time() - t0, 3),
                        "prompt_tokens": out.get("prompt_eval_count"),
                        "gen_tokens": out.get("eval_count"),
                        "done_reason": out.get("done_reason")}
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == retries:
                    raise
                time.sleep(5 * (attempt + 1))

    def unload(self) -> None:
        """Descarrega o modelo da memória (keep_alive = 0)."""
        self._post("/api/generate", {"model": self.model, "keep_alive": 0})


# ---------------------------------------------------------------- parser

_PALAVRA = re.compile(r"palavra\s*:[ \t]*(.*)", re.IGNORECASE)
_MARKDOWN = re.compile(r"[*_`\"'“”‘’\[\]()<>]")
_SPACED5 = re.compile(r"(?:[^\W\d_]\s+){4}[^\W\d_]")
_WORD = re.compile(r"[^\W\d_]+")


def parse_word(text: str) -> str | None:
    """Palavra da ÚLTIMA linha 'PALAVRA: ...', normalizada; None se não houver.

    Não verifica se a palavra é válida (isso é o jogo que decide):
    devolve o que o modelo escreveu, para se poder analisar o erro.
    """
    matches = _PALAVRA.findall(text or "")
    if not matches:
        return None
    rest = _MARKDOWN.sub("", matches[-1]).strip()
    if _SPACED5.fullmatch(rest):                  # "C A S A S" -> "casas"
        return normalize(rest.replace(" ", ""))
    m = _WORD.match(rest)
    return normalize(m.group(0)) if m else None


# ---------------------------------------------------------------- estado (M1)

def constraints(history: list[tuple[str, str]]) -> dict:
    """Resumo das restrições, calculado por código a partir do histórico.

    fixed:     {posição: letra} (verdes)
    forbidden: {letra: posições onde NÃO está} (amarelos e cinzentos de letras presentes)
    min:       {letra: nº mínimo de ocorrências} (verdes + amarelos numa tentativa)
    exact:     {letra: nº exato} (quando a letra também teve um B nessa tentativa)
    excluded:  letras com 0 ocorrências
    Posições começam em 0 (o prompt mostra-as a partir de 1).
    """
    fixed, forbidden, mins, exact = {}, {}, {}, {}
    for g, f in history:
        present = Counter(c for c, s in zip(g, f) if s in "GY")
        for i, (c, s) in enumerate(zip(g, f)):
            if s == "G":
                fixed[i] = c
            elif s == "Y" or present[c] > 0:      # Y, ou B de uma letra que existe
                forbidden.setdefault(c, set()).add(i)
        for c, n in present.items():
            mins[c] = max(mins.get(c, 0), n)
        for c in {c for c, s in zip(g, f) if s == "B"}:
            exact[c] = present[c]                 # B => não há mais do que estas
    excluded = {c for c, n in exact.items() if n == 0}
    return {"fixed": fixed, "forbidden": forbidden, "min": mins,
            "exact": {c: n for c, n in exact.items() if n > 0}, "excluded": excluded}


def _render_constraints(history) -> str:
    c = constraints(history)
    pos = " ".join(c["fixed"].get(i, "_").upper() for i in range(5))
    linhas = []
    for letra in sorted(c["min"]):
        n = c["min"][letra]
        qt = f"exatamente {c['exact'][letra]}" if letra in c["exact"] else f"pelo menos {n}"
        proib = sorted(i + 1 for i in c["forbidden"].get(letra, ()))
        extra = f"; não está na(s) posição(ões) {', '.join(map(str, proib))}" if proib else ""
        linhas.append(f"  - {letra.upper()}: {qt} vez(es){extra}")
    presentes = "\n".join(linhas) if linhas else "  - nenhuma conhecida"
    excl = ", ".join(sorted(x.upper() for x in c["excluded"])) or "nenhuma"
    return (f"Resumo das restrições (calculado a partir do feedback):\n"
            f"- Posições já certas: {pos}\n"
            f"- Letras que estão na palavra:\n{presentes}\n"
            f"- Letras que não estão na palavra: {excl}")


# ---------------------------------------------------------------- prompts

RULES = """Você está jogando Termo (Wordle em português do Brasil).
Objetivo: descobrir uma palavra secreta de 5 letras em no máximo 6 tentativas.
Acentos e cedilha são ignorados (por exemplo, "opção" = "opcao").
Depois de cada tentativa, cada letra recebe um feedback:
- G = a letra está na palavra e na posição certa;
- Y = a letra está na palavra, mas noutra posição;
- B = a letra não está na palavra (ou não há mais ocorrências dela).
Só são aceitas palavras portuguesas que existem no dicionário."""

REASONS = {"mal_formatada": "resposta sem a linha PALAVRA",
           "comprimento": "não tem 5 letras",
           "fora_do_dicionario": "não é aceita pelo dicionário do jogo"}

# v1 -> v2 (afinação única, depois do piloto v1):
#  - v1 pedia "pense brevemente (máx. 3 frases)": o 7B escrevia raciocínios longos,
#    batia no limite de tokens (16/45 pedidos em M0) e perdia a linha PALAVRA;
#  - v1 mostrava o formato como "PALAVRA: xxxxx": o 3B copiava o molde ("ANIMA: xxxxx").
#  v2: só a linha de resposta, sem explicação, com um exemplo concreto do formato.
ANSWER = """Responda com UMA ÚNICA linha, sem explicações, neste formato:
PALAVRA: <a sua palavra de 5 letras>
Exemplo do formato (não é uma sugestão de palavra): PALAVRA: NORTE"""


def build_prompt(mode: str, history: list[tuple[str, str]], candidates: list[str] | None = None,
                 n_candidates: int | None = None,
                 rejected: list[tuple[str | None, str]] | None = None) -> str:
    """mode: M0 (histórico cru), M1 (+ letras separadas e resumo), M2 (+ candidatos)."""
    partes = [RULES, ""]
    n_restantes = 6 - len(history)
    if not history:
        partes.append("Ainda não houve tentativas.")
    elif mode == "M0":
        partes.append("Tentativas até agora (palavra -> feedback):")
        partes += [f"{i}. {g.upper()} -> {f}" for i, (g, f) in enumerate(history, 1)]
    else:
        partes.append("Tentativas até agora (letras separadas -> feedback de cada letra):")
        partes += [f"{i}. {' '.join(g.upper())} -> {' '.join(f)}"
                   for i, (g, f) in enumerate(history, 1)]
    partes.append(f"Restam {n_restantes} tentativa(s).")

    if mode in ("M1", "M2") and history:
        partes += ["", _render_constraints(history)]

    if mode == "M2":
        total = n_candidates if n_candidates is not None else len(candidates)
        cab = (f"Candidatos: todas as {total} palavras do dicionário consistentes com o feedback"
               if total <= len(candidates) else
               f"Candidatos: as {len(candidates)} mais frequentes de {total} palavras "
               f"consistentes com o feedback")
        partes += ["", cab + " (mais frequentes primeiro):",
                   ", ".join(w.upper() for w in candidates),
                   "Escolha UMA palavra desta lista."]

    if rejected:
        rej = "; ".join(f"{(w or '(sem palavra)').upper()} ({REASONS[r]})" for w, r in rejected)
        partes += ["", f"Respostas suas já rejeitadas (não contaram como tentativa): {rej}. "
                       "Não as repita."]

    partes += ["", "Qual é a sua próxima tentativa?", ANSWER]
    return "\n".join(partes)
