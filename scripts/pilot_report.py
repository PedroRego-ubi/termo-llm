"""Resumo de uma corrida (piloto): python scripts/pilot_report.py results/pilot_v1.jsonl

Mostra: tabela por modelo x modo, palavras rejeitadas (com pista automática
'existe?' pelo wordfreq, a confirmar à mão) e 1 jogo completo por modo.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from wordfreq import zipf_frequency


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return (pd.DataFrame([r for r in rows if r["type"] == "move"]),
            pd.DataFrame([r for r in rows if r["type"] == "game"]))


def main(path, show_games_for=None):
    mv, gm = load(path)
    print(f"== {path}: {len(gm)} jogos, {len(mv)} pedidos\n")
    t = gm.groupby(["model", "mode"]).agg(
        jogos=("won", "size"), vitorias=("won", "sum"),
        tent_med=("attempts", "mean"), pedidos=("n_calls", "sum"),
        invalidas=("n_invalid", "sum"), mal_form=("n_malformed", "sum"),
        violacoes=("n_violations", "sum"))
    lat = mv.groupby(["model", "mode"]).agg(
        s_pedido=("latency_s", "mean"), s_max=("latency_s", "max"),
        tok_gerados=("gen_tokens", "mean"), tok_prompt=("prompt_tokens", "mean"),
        truncados=("done_reason", lambda s: int((s == "length").sum())))
    valid = mv[mv.valid].groupby(["model", "mode"]).consistent.apply(lambda s: f"{(1 - s.astype(bool).mean()):.0%}")
    t = t.join(lat).join(valid.rename("viol_%_validas"))
    print(t.round(2).to_string(), "\n")

    rej = mv[~mv.valid]
    print(f"== Palavras rejeitadas ({len(rej)}):")
    cnt = Counter(zip(rej.parsed_word.fillna("(nenhuma)"), rej.invalid_reason))
    for (w, why), n in sorted(cnt.items(), key=lambda x: (x[0][1], x[0][0])):
        z = zipf_frequency(w, "pt") if w != "(nenhuma)" else 0
        pista = "" if why == "mal_formatada" else (f"zipf={z:.1f} -> provavelmente "
                                                   f"{'existe' if z >= 2 else 'não existe'}")
        print(f"  {w:12s} {why:20s} x{n}  {pista}")

    print("\n== Respostas mal formatadas (amostra):")
    for _, r in rej[rej.invalid_reason == "mal_formatada"].head(8).iterrows():
        print(f"  [{r.model} {r['mode']}] {r.response.strip()[-140:]!r}")

    for model, mode in (show_games_for or []):
        g = gm[(gm.model == model) & (gm["mode"] == mode)]
        g = g[g.won].head(1) if g.won.any() else g.head(1)
        if g.empty:
            continue
        target = g.iloc[0].target
        print(f"\n== Jogo completo: {model} {mode} alvo={target} "
              f"({'VITÓRIA' if g.iloc[0].won else 'derrota'})")
        ms = mv[(mv.model == model) & (mv["mode"] == mode) & (mv.target == target)]
        for i, (_, m) in enumerate(ms.iterrows()):
            if i == 0 or i == len(ms) - 1:
                print("  --- prompt ---\n    " + m.prompt.replace("\n", "\n    "))
            estado = (m.feedback if m.valid else f"REJEITADA ({m.invalid_reason})")
            cons = "" if m.consistent is None or pd.isna(m.consistent) else \
                ("consistente" if m.consistent else "VIOLA restrições")
            print(f"  pedido {m.call_idx}: resposta={m.response.strip()[-160:]!r}\n"
                  f"     -> {m.parsed_word} | {estado} {cons} | {m.latency_s:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1], [tuple(x.split("/")) for x in sys.argv[2:]])
