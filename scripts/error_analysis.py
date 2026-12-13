"""Análise de erros + ligação à RQ4, a partir dos JSONL em results/.

Uso: python scripts/error_analysis.py [JSONL ...]  (por omissão: main_v2 e opener_v2)
Escreve:
  results/error_types.csv     por (corrida, modelo, modo): nº de pedidos, inválidas por
                              motivo e % das violações com cada tipo (errors.TYPES)
  results/error_examples.md   até 3 exemplos por categoria, para escolher os 10 do relatório
  results/rq4_by_tokens.csv   vitórias e violações por nº de tokens do alvo (forma do prompt)
  results/rejected_words.csv  palavras rejeitadas (contagem e zipf), para a classificação
                              manual "não existe" vs "fora do dicionário"
  results/m2_rank.csv         M2: posição, na lista mostrada, da palavra escolhida pelo LLM
                              (só pedidos com mais de um candidato). Diz se o LLM escolhe
                              ou se se limita a jogar o 1.º (o mais frequente).
  results/m2_vs_top.csv       M2 contra o baseline top_frequency, alvo a alvo: jogos idênticos
                              (mesma sequência de tentativas) e alvos com resultado diferente.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from termo.errors import TYPES, violation_types  # noqa: E402
from termo.metrics import load_run  # noqa: E402

OUT = ROOT / "results"
KEYS = ["run", "model", "mode"]


def history_before(moves_game: pd.DataFrame, call_row) -> list[tuple[str, str]]:
    """Histórico (tentativas válidas) antes de um pedido, a partir dos moves do jogo."""
    prev = moves_game[(moves_game["valid"].astype(bool))
                      & (moves_game.index < call_row.name)]
    return list(zip(prev["parsed_word"], prev["feedback"]))


def main(paths):
    games, moves = [], []
    for p in paths:
        g, m = load_run(p)
        games.append(g)
        moves.append(m)
    games = pd.concat(games, ignore_index=True)
    moves = pd.concat(moves, ignore_index=True)

    # tipos de violação para cada tentativa válida mas inconsistente
    moves["vtypes"] = None
    for _, mg in moves.groupby(KEYS + ["target"]):
        for idx, row in mg.iterrows():
            if row["source"] == "llm" and row["consistent"] is False:
                moves.at[idx, "vtypes"] = violation_types(row["parsed_word"],
                                                          history_before(mg, row))
    llm = moves[moves["source"] == "llm"]

    rows = []
    for k, m in llm.groupby(KEYS):
        viol = m[m["consistent"] == False]  # noqa: E712
        c = Counter(t for ts in viol["vtypes"] for t in ts)
        rows.append({**dict(zip(KEYS, k)), "pedidos": len(m),
                     **{f"inv_{r}": int((m["invalid_reason"] == r).sum())
                        for r in ["mal_formatada", "comprimento", "fora_do_dicionario"]},
                     "violacoes": len(viol),
                     **{f"%{t}": round(100 * c[t] / len(viol), 1) if len(viol) else None
                        for t in TYPES}})
    et = pd.DataFrame(rows)
    et.to_csv(OUT / "error_types.csv", index=False)
    with pd.option_context("display.width", 250):
        print(et.to_string(index=False))

    # exemplos por categoria
    lines = ["# Exemplos de erros (gerado por scripts/error_analysis.py)\n"]
    cats = [("inválida: " + r, llm[llm["invalid_reason"] == r])
            for r in ["mal_formatada", "comprimento", "fora_do_dicionario"]]
    cats += [("violação: " + t, llm[llm["vtypes"].apply(lambda v: bool(v) and t in v)])
             for t in TYPES]
    for name, sub in cats:
        lines.append(f"\n## {name} ({len(sub)})\n")
        for idx, row in sub.drop_duplicates(["model", "mode", "parsed_word"]).head(3).iterrows():
            mg = moves[(moves[KEYS + ["target"]] == row[KEYS + ["target"]]).all(axis=1)]
            hist = " ".join(f"{g.upper()}={f}" for g, f in history_before(mg, row)) or "(vazio)"
            lines.append(f"- {row['model']} {row['mode']} [{row['run']}] alvo={row['target']} | "
                         f"histórico: {hist} | resposta: `{row['response']!s:.80}`")
    (OUT / "error_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # RQ4: desempenho por nº de tokens do alvo (forma do prompt, maiúsculas)
    tok = pd.read_csv(OUT / "tokenization_targets.csv")[["word", "tok_prompt"]]
    gv = llm.assign(v=llm["valid"].astype(bool), viol=llm["consistent"] == False)  # noqa: E712
    per_game = gv.groupby(KEYS + ["target"]).agg(validas=("v", "sum"),
                                                 violacoes=("viol", "sum")).reset_index()
    per_game = per_game.merge(games[KEYS + ["target", "won"]], on=KEYS + ["target"])
    per_game = per_game.merge(tok, left_on="target", right_on="word")
    rq4 = (per_game.groupby(KEYS + ["tok_prompt"])
           .agg(jogos=("won", "size"), vitorias=("won", "sum"),
                validas=("validas", "sum"), violacoes=("violacoes", "sum")).reset_index())
    rq4["taxa_vitoria"] = (rq4["vitorias"] / rq4["jogos"]).round(3)
    rq4["pct_violacoes"] = (100 * rq4["violacoes"] / rq4["validas"]).round(1)
    rq4.to_csv(OUT / "rq4_by_tokens.csv", index=False)
    print(rq4.to_string(index=False))

    # palavras rejeitadas (para a classificação manual)
    rej = llm[llm["invalid_reason"].isin(["comprimento", "fora_do_dicionario"])]
    rw = (rej.groupby(["parsed_word", "invalid_reason"]).size().rename("n").reset_index()
          .sort_values("n", ascending=False))
    rw["zipf"] = rw["parsed_word"].apply(lambda w: zipf_frequency(w, "pt"))
    rw.to_csv(OUT / "rejected_words.csv", index=False)
    print(f"{len(rw)} palavras rejeitadas distintas -> results/rejected_words.csv")

    # M2: posição da palavra escolhida na lista de candidatos (lida do prompt gravado)
    m2 = llm[(llm["mode"] == "M2") & llm["parsed_word"].notna()]
    rank_rows = []
    for _, row in m2.iterrows():
        found = re.search(r"Candidatos:[^\n]*\n([^\n]+)\n", row["prompt"])
        cands = [w.strip().lower() for w in found.group(1).split(",")] if found else []
        if len(cands) < 2:
            continue
        w = row["parsed_word"]
        pos = cands.index(w) + 1 if w in cands else None
        rank_rows.append({**{k: row[k] for k in KEYS},
                          "posicao": "fora" if pos is None else ("4+" if pos > 3 else str(pos))})
    rk = pd.DataFrame(rank_rows)
    if len(rk):
        rk = (rk.groupby(KEYS)["posicao"].value_counts().unstack(fill_value=0)
              .reindex(columns=["1", "2", "3", "4+", "fora"], fill_value=0).reset_index())
        rk["pedidos"] = rk[["1", "2", "3", "4+", "fora"]].sum(axis=1)
        rk["pct_1o"] = (100 * rk["1"] / rk["pedidos"]).round(1)
        rk.to_csv(OUT / "m2_rank.csv", index=False)
        print(rk.to_string(index=False))

    # M2 contra top_frequency (mesma ordem de candidatos, sem LLM), alvo a alvo
    base = pd.read_csv(OUT / "baselines.csv")
    top = base[base["solver"] == "top_frequency"].set_index("target")
    cmp_rows = []
    for k, g in games[games["mode"] == "M2"].groupby(KEYS):
        same = sum(" ".join(r["guesses"]) == top.loc[r["target"], "guesses"]
                   for _, r in g.iterrows())
        won_m2 = g.set_index("target")["won"].astype(bool)
        won_top = top.loc[won_m2.index, "won"].astype(bool)
        cmp_rows.append({**dict(zip(KEYS, k)), "jogos": len(g), "identicos": int(same),
                         "vitorias_m2": int(won_m2.sum()), "vitorias_top": int(won_top.sum()),
                         "so_top_ganha": int((won_top & ~won_m2).sum()),
                         "so_m2_ganha": int((won_m2 & ~won_top).sum())})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / "m2_vs_top.csv", index=False)
    print(cmp.to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:] or [str(p) for p in [OUT / "main_v2.jsonl", OUT / "opener_v2.jsonl"]
                            if p.exists()]
    main(args)
