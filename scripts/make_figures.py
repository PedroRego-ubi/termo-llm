"""Tabela principal + figuras a partir dos JSONL em results/ (números só de results/).

Uso: python scripts/make_figures.py [JSONL ...]
     (por omissão: results/main_v2.jsonl e results/opener_v2.jsonl, os que existirem)
Escreve:
  results/summary.csv                tabela por (corrida, modelo, modo) + baselines
  results/figures/winrate.{pdf,png}  taxa de vitória com IC 95% de Wilson
  results/figures/attempts.{pdf,png} distribuição de tentativas (vitórias) e derrotas
  results/figures/calls.{pdf,png}    pedidos ao LLM: consistente / viola restrições / inválida
                                     (distingue M0 de M1 quando a taxa de vitória é 0)
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from termo.metrics import load_run, summarize, wilson  # noqa: E402

OUT = ROOT / "results"
FIG = OUT / "figures"
# paleta categórica validada (dataviz, modo claro): uma cor por modo, ordem fixa
COLORS = {"M0": "#257de0", "M1": "#f47230", "M2": "#00b894"}
TEXT, GRID = "#333333", "#e5e5e5"
OPENER_RUN = "opener_v2"


def condition(row) -> str:
    """Nome da condição: o modo, mais '+abertura' na corrida da abertura fixa."""
    return row["mode"] + ("+abertura" if row["run"].startswith("opener") else "")


def load_all(paths):
    games, moves = [], []
    for p in paths:
        g, m = load_run(p)
        games.append(g)
        moves.append(m)
    return pd.concat(games, ignore_index=True), pd.concat(moves, ignore_index=True)


def baselines_rows(n_targets: int) -> list[dict]:
    b = pd.read_csv(OUT / "baselines.csv")
    b = b[b["pos"] <= n_targets]
    rows = []
    for solver, g in b.groupby("solver"):
        w, n = int(g["won"].sum()), len(g)
        lo, hi = wilson(w, n)
        rows.append({"run": "baseline", "model": solver, "mode": "-", "jogos": n,
                     "vitorias": w, "taxa": w / n, "ic_lo": lo, "ic_hi": hi,
                     "tent_med_vitorias": g.loc[g["won"], "attempts"].mean()})
    return rows


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_winrate(summ: pd.DataFrame, base: list[dict]):
    llm = summ[summ["run"] != "baseline"].copy()
    llm["cond"] = llm.apply(condition, axis=1)
    order = [c for c in ["M0", "M1", "M2", "M0+abertura", "M1+abertura"]
             if c in set(llm["cond"])]
    models = sorted(llm["model"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = 0.8 / len(order)
    for i, cond in enumerate(order):
        sub = llm[llm["cond"] == cond].set_index("model").reindex(models)
        xs = [j + (i - (len(order) - 1) / 2) * width for j in range(len(models))]
        mode = cond.split("+")[0]
        ax.bar(xs, 100 * sub["taxa"], width=width, color=COLORS[mode],
               edgecolor="white", linewidth=1.5,
               hatch="///" if "abertura" in cond else None, label=cond)
        err = [100 * (sub["taxa"] - sub["ic_lo"]), 100 * (sub["ic_hi"] - sub["taxa"])]
        ax.errorbar(xs, 100 * sub["taxa"], yerr=err, fmt="none", ecolor=TEXT,
                    elinewidth=1, capsize=2)
        for x, v, hi in zip(xs, sub["taxa"], sub["ic_hi"]):
            if pd.notna(v):   # valor por cima do IC, para não colidir com a barra de erro
                ax.text(x, 100 * hi + 1.5, f"{100 * v:.0f}", ha="center", va="bottom",
                        fontsize=7, color=TEXT)
    for b in base:
        ax.axhline(100 * b["taxa"], color="#777777", linewidth=1,
                   linestyle={"entropy": "--", "top_frequency": "-."}.get(b["model"], ":"),
                   label=f"{b['model']} ({100 * b['taxa']:.0f}%)")
    ax.set_xticks(range(len(models)), models)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("vitórias (%), IC 95% Wilson", color=TEXT, fontsize=9)
    style(ax)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"winrate.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_attempts(games: pd.DataFrame):
    games = games.copy()
    games["cond"] = games.apply(condition, axis=1)
    games["res"] = games.apply(lambda r: str(int(r["attempts"])) if r["won"] else "X", axis=1)
    cats = ["1", "2", "3", "4", "5", "6", "X"]
    models = sorted(games["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7.2, 2.8), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        g = games[games["model"] == model]
        conds = [c for c in ["M0", "M1", "M2", "M0+abertura", "M1+abertura"]
                 if c in set(g["cond"])]
        width = 0.8 / len(conds)
        for i, cond in enumerate(conds):
            sub = g[g["cond"] == cond]
            share = sub["res"].value_counts(normalize=True).reindex(cats, fill_value=0)
            xs = [j + (i - (len(conds) - 1) / 2) * width for j in range(len(cats))]
            ax.bar(xs, 100 * share.values, width=width, color=COLORS[cond.split("+")[0]],
                   edgecolor="white", linewidth=1,
                   hatch="///" if "abertura" in cond else None, label=cond)
        ax.set_xticks(range(len(cats)), cats)
        ax.set_title(model, fontsize=9, color=TEXT)
        ax.set_xlabel("tentativas da vitória (X = derrota)", fontsize=8, color=TEXT)
        style(ax)
    axes[0][0].set_ylabel("% dos jogos", fontsize=9, color=TEXT)
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"attempts.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_calls(moves: pd.DataFrame):
    """Barras empilhadas: % dos pedidos ao LLM (sem a abertura injetada) por resultado."""
    m = moves[moves["source"] != "abertura"].copy()
    m["cond"] = m.apply(condition, axis=1)
    valid = m["valid"].astype(bool)
    m["res"] = "inválida"
    m.loc[valid & (m["consistent"] == True), "res"] = "consistente"   # noqa: E712
    m.loc[valid & (m["consistent"] == False), "res"] = "viola restrições"  # noqa: E712
    cats = {"consistente": "#3b8a5a", "viola restrições": "#e0a030", "inválida": "#c0392b"}
    conds = ["M0", "M1", "M2", "M0+abertura", "M1+abertura"]
    rows = [(mo, c) for mo in sorted(m["model"].unique()) for c in conds
            if ((m["model"] == mo) & (m["cond"] == c)).any()]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    for y, (mo, c) in enumerate(rows):
        sub = m[(m["model"] == mo) & (m["cond"] == c)]
        share = sub["res"].value_counts(normalize=True).reindex(list(cats), fill_value=0)
        left = 0.0
        for cat, col in cats.items():
            v = 100 * share[cat]
            ax.barh(y, v, left=left, color=col, edgecolor="white", linewidth=1,
                    label=cat if y == 0 else None)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center",
                        fontsize=7, color="white")
            left += v
    ax.set_yticks(range(len(rows)), [f"{mo}  {c}" for mo, c in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% dos pedidos ao LLM", fontsize=9, color=TEXT)
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"calls.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(paths):
    FIG.mkdir(parents=True, exist_ok=True)
    games, moves = load_all(paths)
    summ = summarize(games, moves)
    n_targets = int(games.groupby(["run", "model", "mode"]).size().max())
    base = baselines_rows(n_targets)
    summ = pd.concat([summ, pd.DataFrame(base)], ignore_index=True)
    summ.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.round(3).to_string(index=False))
    fig_winrate(summ, base)
    fig_attempts(games)
    fig_calls(moves)
    print(f"figuras em {FIG}")


if __name__ == "__main__":
    args = sys.argv[1:] or [str(p) for p in [OUT / "main_v2.jsonl", OUT / "opener_v2.jsonl"]
                            if p.exists()]
    main(args)
