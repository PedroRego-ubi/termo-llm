"""RQ4: nº de tokens das palavras de 5 letras no tokenizador do Qwen2.5 (3B = 7B).

Escreve results/tokenization_targets.csv (100 alvos) e results/tokenization_summary.csv
(média e distribuição, alvos vs todo o allowed). Só descarrega o tokenizer (sem pesos).
"""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoTokenizer  # noqa: E402

from termo.tokenization import token_counts  # noqa: E402
from termo.wordlist import load_allowed, load_display_map, load_targets  # noqa: E402

TOKENIZERS = {"qwen2.5:3b": "Qwen/Qwen2.5-3B-Instruct", "qwen2.5:7b": "Qwen/Qwen2.5-7B-Instruct"}


def main():
    toks = {m: AutoTokenizer.from_pretrained(h) for m, h in TOKENIZERS.items()}
    a, b = toks.values()
    same = a.backend_tokenizer.to_str() == b.backend_tokenizer.to_str()
    print(f"tokenizador 3B == 7B: {same}")
    tok = a
    dmap = load_display_map()
    disp = lambda w: dmap.get(w, w)  # noqa: E731
    targets = pd.DataFrame(token_counts(tok, [disp(w) for w in load_targets()]))
    allowed = pd.DataFrame(token_counts(tok, [disp(w) for w in load_allowed()]))
    out = ROOT / "results"
    targets.insert(0, "pos", range(1, len(targets) + 1))
    targets.to_csv(out / "tokenization_targets.csv", index=False)
    rows = []
    for name, df in [("alvos (100)", targets), (f"allowed ({len(allowed)})", allowed)]:
        for form in ["texto", "prompt", "separada"]:
            s = df[f"tok_{form}"]
            rows.append({"conjunto": name, "forma": form, "media": round(s.mean(), 2),
                         **{f"n={k}": int((s == k).sum()) for k in range(1, 6)},
                         "n>=6": int((s >= 6).sum())})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "tokenization_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
