"""Constrói as listas de palavras do projeto.

Entrada:  data/raw/br-utf8.txt  (dicionário IME-USP, https://www.ime.usp.br/~pf/dicios/)
Saídas:   data/processed/allowed.txt      tentativas aceites (5 letras a-z, normalizadas)
          data/processed/targets.txt      100 alvos fixos (seed 42, entre as 2000 mais frequentes)
          data/processed/display_map.json forma normalizada -> forma acentuada mais frequente

Frequência: wordfreq, língua 'pt', consultada na forma ACENTUADA original
(ex.: 'não' tem frequência muito maior do que 'nao'). Se várias formas acentuadas
dão a mesma forma normalizada, fica a mais frequente (e é essa a frequência usada).

Nomes próprios: entradas do dicionário com maiúscula inicial (ex.: 'Dário') ficam em
allowed (são aceites como tentativa), mas uma forma normalizada só pode ser alvo se
existir no dicionário pelo menos uma vez em minúscula (o Termo não usa nomes próprios).

Amostragem: as 2000 mais frequentes são baralhadas com seed 42 (ordem fixa).
Os alvos são as 100 primeiras dessa ordem. As que estão em
data/processed/targets_removed.txt (remoção manual, critério no próprio ficheiro)
são substituídas NA MESMA POSIÇÃO pelas reservas (posições 101, 102, ... da ordem),
por ordem, saltando reservas que também estejam no ficheiro de removidas.
Assim os cortes a 50 e 30 alvos (prefixos) continuam coerentes.
"""
import json
import random
import re
import sys
from pathlib import Path

from wordfreq import available_languages, word_frequency

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from termo.normalize import normalize  # noqa: E402

RAW = ROOT / "data" / "raw" / "br-utf8.txt"
OUT = ROOT / "data" / "processed"
REMOVED = OUT / "targets_removed.txt"
SEED = 42
TOP_N = 2000
N_TARGETS = 100
FIVE_LETTERS = re.compile(r"^[a-z]{5}$")


def load_removed() -> set[str]:
    """Uma palavra (normalizada) por linha; '#' inicia comentário."""
    if not REMOVED.exists():
        return set()
    words = set()
    for line in REMOVED.read_text(encoding="utf-8").splitlines():
        w = line.split("#", 1)[0].strip()
        if w:
            words.add(normalize(w))
    return words


def main() -> None:
    if not RAW.exists():
        sys.exit(f"ERRO: falta {RAW}. Descarregar com: curl -L -o {RAW} "
                 "https://www.ime.usp.br/~pf/dicios/br-utf8.txt")
    if "pt" not in available_languages():
        sys.exit("ERRO: wordfreq não tem a língua 'pt'.")

    # forma normalizada -> (frequência, forma original)
    best: dict[str, tuple[float, str]] = {}
    common: set[str] = set()  # formas com pelo menos uma entrada em minúscula
    with RAW.open(encoding="utf-8") as fh:
        for line in fh:
            original = line.strip()
            if not original:
                continue
            norm = normalize(original)
            if not FIVE_LETTERS.match(norm):
                continue
            if not original[0].isupper():
                common.add(norm)
            freq = word_frequency(original.lower(), "pt")
            if norm not in best or freq > best[norm][0]:
                best[norm] = (freq, original.lower())

    allowed = sorted(best)
    display_map = {w: best[w][1] for w in allowed}

    # alvos: 2000 mais frequentes (desempate alfabético, para ser determinístico)
    by_freq = sorted((w for w in allowed if w in common), key=lambda w: (-best[w][0], w))
    top = by_freq[:TOP_N]
    order = top[:]
    random.Random(SEED).shuffle(order)
    removed = load_removed()
    reserves = iter(w for w in order[N_TARGETS:] if w not in removed)
    targets = [next(reserves) if w in removed else w for w in order[:N_TARGETS]]
    replaced = [(i + 1, display_map[a], display_map[b])
                for i, (a, b) in enumerate(zip(order[:N_TARGETS], targets)) if a != b]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "allowed.txt").write_text("\n".join(allowed) + "\n", encoding="utf-8")
    (OUT / "targets.txt").write_text("\n".join(targets) + "\n", encoding="utf-8")
    (OUT / "target_order.txt").write_text(
        "".join(f"{w}\t{best[w][1]}\t{best[w][0]:.3e}\n" for w in order), encoding="utf-8")
    (OUT / "display_map.json").write_text(
        json.dumps(display_map, ensure_ascii=False, indent=0), encoding="utf-8")

    print(f"allowed: {len(allowed)} palavras ({len(allowed) - len(common)} só como nome próprio, excluídas dos alvos)")
    print(f"frequência mínima no top {TOP_N}: {best[top[-1]][0]:.2e} ({top[-1]})")
    print(f"removidas manualmente: {len(removed)}")
    for pos, old, new in replaced:
        print(f"  posição {pos}: {old} -> {new}")
    print(f"targets: {len(targets)} (cortes usam um prefixo: 50 ou 30 primeiros)")
    print("10 alvos de exemplo:", ", ".join(display_map[w] for w in targets[:10]))


if __name__ == "__main__":
    main()
