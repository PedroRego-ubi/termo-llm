"""Corre N jogos (modelos x modos x alvos), grava JSONL e retoma se o processo cair.

Cada jogo é escrito de uma vez (linhas 'move' + linha 'game') quando termina, com
flush + fsync. Ao arrancar, os jogos que já têm linha 'game' no JSONL são saltados:
uma queda perde no máximo o jogo em curso.
Os modelos correm um de cada vez; no fim de cada modelo, é descarregado (keep_alive 0).
"""
import json
import os
import time
from pathlib import Path

from termo.llm import OllamaClient
from termo.player import play_llm
from termo.wordlist import load_allowed, load_display_map, load_targets, ranked_by_frequency


def done_games(path: Path) -> set[tuple[str, str, str]]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:      # linha cortada por uma queda: ignorar
                continue
            if r.get("type") == "game":
                done.add((r["model"], r["mode"], r["target"]))
    return done


def run(cfg: dict, root: Path) -> None:
    allowed = load_allowed()
    ranked = ranked_by_frequency(allowed, load_display_map())
    targets = cfg.get("targets") or load_targets()[: cfg["n_targets"]]
    out = root / cfg["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_games(out)
    jobs = [(m, mode, t) for m in cfg["models"] for mode in cfg["modes"] for t in targets]
    todo = [j for j in jobs if j not in done]
    print(f"[{cfg['name']}] {len(jobs)} jogos, {len(jobs) - len(todo)} já feitos, "
          f"{len(todo)} por fazer -> {out}", flush=True)

    t_start, n_done = time.time(), 0
    for model in cfg["models"]:
        model_jobs = [j for j in todo if j[0] == model]
        if not model_jobs:
            continue
        client = OllamaClient(model, num_predict=cfg["num_predict"],
                              temperature=cfg.get("temperature", 0.0), seed=cfg.get("seed", 42))
        for _, mode, target in model_jobs:
            t0 = time.time()
            moves, game = play_llm(client, mode, target, allowed, ranked=ranked,
                                   k=cfg.get("k_candidates", 30),
                                   opening=cfg.get("opening"))
            with out.open("a", encoding="utf-8") as fh:
                for rec in moves + [game]:
                    fh.write(json.dumps({"run": cfg["name"], **rec}, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            n_done += 1
            eta_h = (time.time() - t_start) / n_done * (len(todo) - n_done) / 3600
            print(f"[{n_done}/{len(todo)}] {model} {mode} {target}: "
                  f"{'VITÓRIA' if game['won'] else 'derrota'} em {game['attempts']} "
                  f"({game['n_calls']} pedidos, {game['n_invalid']} inválidas, "
                  f"{game['n_violations']} violações) {time.time() - t0:.0f} s | "
                  f"ETA {eta_h:.1f} h", flush=True)
        client.unload()
        print(f"[{cfg['name']}] {model} terminado e descarregado.", flush=True)
    print(f"[{cfg['name']}] FIM em {(time.time() - t_start) / 3600:.2f} h", flush=True)
