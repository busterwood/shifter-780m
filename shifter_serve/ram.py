"""Worker-local Qwen4 checkpoints. All calls run under the engine lock."""


from . import engine as serving


class RamCheckpoints:
    def __init__(self, budget_mib, reserve_mib, minimum):
        self.budget = budget_mib << 20
        self.reserve = reserve_mib
        self.minimum = minimum
        self.full = None

    def drop(self, engine):
        self.full = engine.prompt_snapshot = None
        engine.call(op="ram_drop")

    def save(self, engine, full, growth_mib=0):
        if len(engine.tokens) < self.minimum:
            return None
        free = serving._mem_available_mib()
        if free is None or free <= self.reserve + growth_mib:
            self.drop(engine)
            return None
        result = engine.call(op="ram_point", restore=False, full=full, expected=len(engine.tokens),
                             budget=self.budget, available=int((free - self.reserve - growth_mib) * (1 << 20)))
        return list(engine.tokens) if result.get("ok") else None

    def park(self, engine, prompt_len):
        if len(engine.tokens) >= self.minimum:
            self.full = self.save(engine, True, engine._kv_growth_mib(prompt_len - engine._kv_committed))
        engine.prompt_snapshot = None

    def restore(self, engine, tokens, full):
        if full:
            self.full = None
        elif engine.tokens[:len(tokens)] != tokens:
            return False
        result = engine.call(op="ram_point", restore=True, full=full, expected=len(tokens))
        return result.get("ok") and result.get("pos") == len(tokens)

    def select(self, engine, prompt):
        # Only a checkpoint restore clears pending speculative tokens and
        # guarantees next-token logits, including after an aborted decode.
        exact = engine.caps.get("ram_logits", False)
        candidates = [("live", engine.tokens), ("ram-state", engine.prompt_snapshot),
                      ("ram-full", self.full)]
        kind, tokens = max(((k, t) for k, t in candidates
                            if t and (len(t) < len(prompt) or (exact and k != "live"))
                            and prompt[:len(t)] == t),
                           key=lambda pair: len(pair[1]), default=("miss", None))
        if kind == "miss":
            self.park(engine, len(prompt))
        # A restore can itself bind sparse pages, before the first feed.
        engine._prepare_live_kv(len(prompt))
        if ((kind == "ram-full" and self.full is None) or
                (kind == "ram-state" and engine.prompt_snapshot is None)):
            kind = "miss"
        if kind == "live" or (kind != "miss" and self.restore(engine, tokens, kind == "ram-full")):
            engine.last_cache = f"{kind}@{len(tokens)}"
            return len(tokens)
        engine.call(op="reset")
        engine.last_cache = "miss"
        return 0
