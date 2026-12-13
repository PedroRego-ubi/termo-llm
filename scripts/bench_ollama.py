"""Mede segundos por jogada de um modelo Ollama com um prompt M1 realista (Bloco 2).

Uso: python scripts/bench_ollama.py qwen2.5:3b [--num-predict 128]

Estados de jogo reais: histórico do random_consistent (results/baselines.csv) em
3 alvos, cortado depois da 1.ª, 2.ª e 3.ª tentativa (9 prompts). Temperatura 0.
O 1.º pedido (que carrega o modelo) é medido à parte. No fim o modelo é
descarregado (keep_alive = 0). Grava results/bench_<modelo>.json.

NOTA: o prompt M1 aqui é um rascunho para medir velocidade; o prompt final
fica em src/termo/llm.py (Bloco 3).
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "http://localhost:11434/api/chat"
TARGETS = ["casou", "gesto", "chave"]


def m1_prompt(history: list[tuple[str, str]]) -> str:
    fixed, present, excluded = {}, {}, set()
    for g, f in history:
        for i, (c, s) in enumerate(zip(g, f)):
            if s == "G":
                fixed[i] = c
            elif s == "Y":
                present.setdefault(c, set()).add(i + 1)
        for c, s in zip(g, f):   # excluída só se nunca foi G/Y nesta tentativa
            if s == "B" and not any(g[j] == c and f[j] in "GY" for j in range(5)):
                excluded.add(c)
    excluded -= set(fixed.values()) | set(present)
    linhas = "\n".join(
        f"{n}. {' '.join(g.upper())}  ->  {' '.join(f)}" for n, (g, f) in enumerate(history, 1))
    pos = " ".join(fixed.get(i, "_").upper() for i in range(5))
    pres = ", ".join(f"{c.upper()} (não na posição {', '.join(map(str, sorted(p)))})"
                     for c, p in sorted(present.items())) or "nenhuma"
    exc = ", ".join(sorted(c.upper() for c in excluded)) or "nenhuma"
    return f"""Estás a jogar Termo (Wordle em português do Brasil).
Regras: adivinha uma palavra de 5 letras em 6 tentativas. Acentos e cedilha são ignorados.
Feedback por letra: G = letra certa na posição certa; Y = a letra existe na palavra mas noutra posição; B = a letra não existe (ou já não há mais ocorrências).

Tentativas até agora (letras separadas por espaços):
{linhas}

Resumo das restrições:
- Posições conhecidas: {pos}
- Letras presentes: {pres}
- Letras excluídas: {exc}

Escolhe a próxima tentativa: uma palavra portuguesa real de 5 letras, consistente com todas as restrições.
Podes pensar brevemente (no máximo 3 frases). Termina com uma linha no formato exato:
PALAVRA: xxxxx"""


def chat(model: str, prompt: str, num_predict: int, keep_alive="10m") -> dict:
    body = {"model": model, "stream": False, "keep_alive": keep_alive,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 42, "num_predict": num_predict}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    out["wall_s"] = time.time() - t0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--num-predict", type=int, default=128)
    a = ap.parse_args()

    df = pd.read_csv(ROOT / "results" / "baselines.csv")
    df = df[df.solver == "random_consistent"].set_index("target")
    prompts = []
    for t in TARGETS:
        gs, fs = df.loc[t, "guesses"].split(), df.loc[t, "feedbacks"].split()
        for k in (1, 2, 3):
            prompts.append(m1_prompt(list(zip(gs[:k], fs[:k]))))

    warm = chat(a.model, prompts[0], a.num_predict)
    print(f"[{a.model}] 1.º pedido (inclui carregar): {warm['wall_s']:.1f} s "
          f"(load {warm.get('load_duration', 0) / 1e9:.1f} s)")
    runs = []
    for p in prompts:
        r = chat(a.model, p, a.num_predict)
        runs.append({"wall_s": r["wall_s"], "prompt_tokens": r.get("prompt_eval_count"),
                     "gen_tokens": r.get("eval_count"),
                     "gen_tok_s": r["eval_count"] / (r["eval_duration"] / 1e9),
                     "prompt_tok_s": (r.get("prompt_eval_count", 0) /
                                      (r.get("prompt_eval_duration", 1) / 1e9)),
                     "answer_tail": r["message"]["content"][-60:]})
        print(f"  {r['wall_s']:5.1f} s | prompt {runs[-1]['prompt_tokens']} tok | "
              f"gerados {runs[-1]['gen_tokens']} tok ({runs[-1]['gen_tok_s']:.1f} tok/s) | "
              f"...{runs[-1]['answer_tail']!r}")
    chat(a.model, "ok", 1, keep_alive=0)   # descarregar o modelo

    s = [r["wall_s"] for r in runs]
    summary = {"model": a.model, "num_predict": a.num_predict, "n": len(s),
               "s_per_move_mean": statistics.mean(s), "s_per_move_median": statistics.median(s),
               "s_per_move_max": max(s),
               "gen_tok_s_mean": statistics.mean(r["gen_tok_s"] for r in runs),
               "gen_tokens_mean": statistics.mean(r["gen_tokens"] for r in runs),
               "load_s": warm["wall_s"], "runs": runs, "example_prompt": prompts[4]}
    out = ROOT / "results" / f"bench_{a.model.replace(':', '_')}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"média {summary['s_per_move_mean']:.1f} s/jogada, mediana "
          f"{summary['s_per_move_median']:.1f}, máx {summary['s_per_move_max']:.1f} -> {out.name}")


if __name__ == "__main__":
    sys.exit(main())
