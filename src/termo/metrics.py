"""Métricas: IC de Wilson, leitura dos JSONL e tabela principal por (corrida, modelo, modo)."""
import math


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """IC 95% de Wilson para uma proporção (melhor do que o normal perto de 0 e 1)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_run(path) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Lê um JSONL do runner -> (jogos, pedidos). Linhas partidas são ignoradas."""
    import json

    import pandas as pd
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    games = pd.DataFrame([r for r in rows if r["type"] == "game"])
    moves = pd.DataFrame([r for r in rows if r["type"] == "move"])
    if "source" not in moves:               # JSONL anteriores à condição "abertura fixa"
        moves["source"] = "llm"
    moves["source"] = moves["source"].fillna("llm")
    return games, moves


def summarize(games, moves, keys=("run", "model", "mode")):
    """Tabela principal por (corrida, modelo, modo). Percentagens em pontos (0-100).

    - taxa de vitória com IC 95% de Wilson;
    - tentativas médias nas vitórias;
    - % inválidas e % mal formatadas: sobre os pedidos ao LLM (a abertura injetada não conta);
    - % violações: sobre as tentativas VÁLIDAS do LLM (consistent == False);
    - % violações c/ histórico: idem, só nas tentativas com pelo menos uma tentativa válida
      antes (a abertura injetada conta). Sem histórico não é possível violar nada, por
      isso esta é a medida que compara modos com o mesmo denominador;
    - % fora da lista (só M2): tentativas válidas que não estavam entre os candidatos mostrados;
    - latência e tokens médios por jogo; horas de computação (soma das latências).
    """
    import pandas as pd
    keys = list(keys)
    llm = moves[moves["source"] != "abertura"]
    out = []
    for k, g in games.groupby(keys):
        m = llm.merge(g[keys + ["target"]], on=keys + ["target"])
        n, w = len(g), int(g["won"].sum())
        lo, hi = wilson(w, n)
        valid = m[m["valid"].astype(bool)]
        # nº de tentativas válidas antes de cada pedido (ordem do ficheiro, abertura incluída)
        allm = moves.merge(g[keys + ["target"]], on=keys + ["target"])
        allm["hist"] = allm.groupby("target", sort=False)["valid"].transform(
            lambda s: s.astype(bool).shift(fill_value=False).cumsum())
        vh = allm[(allm["source"] != "abertura") & allm["valid"].astype(bool)
                  & (allm["hist"] > 0)]
        # Temperatura 0: alvos que dão o mesmo prompt recebem a mesma resposta. Conta as
        # sequências distintas de palavras pedidas ao LLM (ordem do ficheiro) -> nº de
        # trajetórias realmente diferentes; os jogos não são observações independentes.
        if "parsed_word" in m:
            traj = m.groupby("target", sort=False)["parsed_word"].apply(
                lambda s: tuple(s.fillna("")))
            n_traj = traj.nunique()
        else:
            n_traj = float("nan")
        out.append({
            **dict(zip(keys, k)), "jogos": n, "vitorias": w, "taxa": w / n,
            "ic_lo": lo, "ic_hi": hi, "trajetorias": n_traj,
            "tent_med_vitorias": g.loc[g["won"].astype(bool), "attempts"].mean(),
            "pedidos": len(m),
            "pct_invalidas": 100 * (~m["valid"].astype(bool)).mean(),
            "pct_mal_formatadas": 100 * (m["invalid_reason"] == "mal_formatada").mean(),
            "pct_violacoes": 100 * (valid["consistent"] == False).mean()  # noqa: E712
            if len(valid) else float("nan"),
            "validas_c_hist": len(vh),
            "pct_violacoes_c_hist": 100 * (vh["consistent"] == False).mean()  # noqa: E712
            if len(vh) else float("nan"),
            # M2: % das tentativas válidas que NÃO estavam na lista de candidatos mostrada
            "pct_fora_lista": 100 * (valid["in_shown_list"] == False).mean()  # noqa: E712
            if "in_shown_list" in valid and valid["in_shown_list"].notna().any()
            else float("nan"),
            "lat_jogo_s": g["latency_s"].mean(), "tok_ger_jogo": g["gen_tokens"].mean(),
            "tok_prompt_jogo": g["prompt_tokens"].mean(),
            "horas": g["latency_s"].sum() / 3600})
    return pd.DataFrame(out)
