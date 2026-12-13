"""Ciclo de jogo de um LLM num dos modos M0/M1/M2."""
from termo.game import Game, is_consistent
from termo.llm import PROMPT_VERSION, build_prompt, parse_word


def play_llm(client, mode: str, target: str, allowed: list[str],
             ranked: list[str] | None = None, k: int = 30,
             opening: str | None = None) -> tuple[list[dict], dict]:
    """Joga um jogo. Devolve (registos por pedido ao LLM, resumo do jogo).

    opening: condição "abertura fixa" (acrescentada depois do piloto). A 1.ª tentativa
    é esta palavra (a abertura do solver de entropia), jogada pelo código e posta no
    histórico como uma jogada normal; o LLM joga a partir da 2.ª. Fica registada como
    move com source="abertura", que não conta como pedido ao LLM.

    ranked: allowed ordenado por frequência (para a lista de candidatos do M2).
    Uma resposta mal formatada ou inválida não gasta tentativa (regra do jogo), mas
    conta para o limite de 3 inválidas seguidas e fica registada COM a palavra.
    """
    ranked = ranked or allowed
    game = Game(target, set(allowed))
    moves, rejected = [], []
    if opening:
        r = game.guess(opening)
        assert r.valid, f"abertura fora do dicionário: {opening}"
        moves.append({
            "type": "move", "source": "abertura", "model": client.model, "mode": mode,
            "target": target, "prompt_version": PROMPT_VERSION,
            "temperature": client.temperature, "num_predict": client.num_predict,
            "call_idx": 0, "attempt_no": 1, "n_candidates": None, "prompt": None,
            "response": None, "parsed_word": opening, "valid": True, "invalid_reason": None,
            "feedback": r.feedback, "consistent": None, "in_shown_list": None,
            "latency_s": 0.0, "prompt_tokens": 0, "gen_tokens": 0, "done_reason": None})
    n_llm = 0
    while not game.over:
        hist = list(game.history)
        cands = [w for w in ranked if is_consistent(w, hist)]
        shown = cands[:k] if mode == "M2" else None
        prompt = build_prompt(mode, hist, candidates=shown, n_candidates=len(cands),
                              rejected=rejected)
        resp = client.chat(prompt)
        n_llm += 1
        word = parse_word(resp["text"])
        r = game.guess(word or "")
        if r.valid:
            reason = None
        elif word is None:
            reason = "mal_formatada"
        elif len(word) != 5:
            reason = "comprimento"
        else:
            reason = "fora_do_dicionario"
        if reason:
            rejected.append((word, reason))
        moves.append({
            "type": "move", "source": "llm", "model": client.model, "mode": mode,
            "target": target, "prompt_version": PROMPT_VERSION,
            "temperature": client.temperature, "num_predict": client.num_predict,
            "call_idx": n_llm,
            "attempt_no": game.n_attempts if r.valid else None,
            "n_candidates": len(cands), "prompt": prompt, "response": resp["text"],
            "parsed_word": word, "valid": r.valid, "invalid_reason": reason,
            "feedback": r.feedback,
            "consistent": is_consistent(word, hist) if r.valid else None,
            "in_shown_list": (word in shown) if shown is not None and word else None,
            "latency_s": resp["latency_s"], "prompt_tokens": resp["prompt_tokens"],
            "gen_tokens": resp["gen_tokens"], "done_reason": resp["done_reason"]})
    summary = {
        "type": "game", "model": client.model, "mode": mode, "target": target,
        "prompt_version": PROMPT_VERSION, "opening": opening,
        "won": game.won, "attempts": game.n_attempts, "n_calls": n_llm, "n_invalid": game.n_invalid_total,
        "n_malformed": sum(m["invalid_reason"] == "mal_formatada" for m in moves),
        "n_violations": sum(m["consistent"] is False for m in moves),
        "guesses": [g for g, _ in game.history], "feedbacks": [f for _, f in game.history],
        "rejected": rejected,
        "latency_s": round(sum(m["latency_s"] for m in moves), 3),
        "gen_tokens": sum(m["gen_tokens"] or 0 for m in moves),
        "prompt_tokens": sum(m["prompt_tokens"] or 0 for m in moves)}
    return moves, summary
