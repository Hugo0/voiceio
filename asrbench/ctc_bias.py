"""CTC prefix beam search with a name list: a prototype of voiceio's hotword
biasing for a CTC model (numpy only). Each token that continues a listed name
earns `score`; the bonus is kept only when the name is completed."""
import numpy as np


def build_trie(token_lists):
    root = {}
    for toks in token_lists:
        node = root
        for t in toks:
            node = node.setdefault(t, {})
        node[-1] = {}          # end of a name
    return root


def beam_search(logp, trie=None, score=2.0, beam=8, top=8, floor=-12.0, blank=0):
    """logp: frames x vocabulary, log-probabilities. Returns token ids."""
    trie = trie or {}
    starts = np.array(sorted(t for t in trie if t >= 0), dtype=np.int64)
    inner = set()
    stack = [trie]
    while stack:
        n = stack.pop()
        for t, c in n.items():
            if t >= 0:
                if n is not trie:
                    inner.add(t)
                stack.append(c)
    listed = np.union1d(starts, np.array(sorted(inner), dtype=np.int64)).astype(np.int64)
    # prefix -> [log p ending in blank, log p ending in token, node, pending, kept]
    beams = {(): [0.0, -np.inf, trie, 0.0, 0.0]}
    for row in logp:
        if row[blank] > -0.001:                       # a silent frame: only blank matters
            for b in beams.values():
                b[0], b[1] = np.logaddexp(b[0], b[1]) + row[blank], -np.inf
            continue
        cand = np.argpartition(row, -top)[-top:]
        if len(listed):
            cand = np.union1d(cand, listed[row[listed] > floor])
        cand = [(int(t), float(row[t])) for t in cand if t != blank]
        new = {}
        for pre, (pb, pt, node, pend, kept) in beams.items():
            both, last = np.logaddexp(pb, pt), pre[-1] if pre else None
            e = new.setdefault(pre, [-np.inf, -np.inf, node, pend, kept])
            e[0] = np.logaddexp(e[0], both + row[blank])
            for t, lp in cand:
                if t == last:
                    e[1] = np.logaddexp(e[1], pt + lp)
                    add = pb + lp
                else:
                    add = both + lp
                if add == -np.inf:
                    continue
                key = pre + (t,)
                n = new.get(key)
                if n is None:
                    child = node.get(t) if node is not trie else None
                    p2 = pend
                    if child is None:                 # the name broke off: its bonus goes
                        child, p2 = trie.get(t), 0.0
                    k2 = kept
                    if child is None:
                        child, p2 = trie, 0.0
                    else:
                        p2 += score
                        if -1 in child:
                            k2, p2 = kept + p2, 0.0
                    n = new[key] = [-np.inf, -np.inf, child, p2, k2]
                n[1] = np.logaddexp(n[1], add)
        ranked = sorted(new.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]) + kv[1][3] + kv[1][4], reverse=True)
        beams = dict(ranked[:beam])
    best = max(beams.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]) + kv[1][4])
    return list(best[0])


if __name__ == "__main__":      # self-test on made-up scores
    rng = np.random.default_rng(0)

    def greedy(x):
        ids = x.argmax(-1)
        return [int(t) for i, t in enumerate(ids) if t and (i == 0 or t != ids[i - 1])]
    for _ in range(20):
        x = rng.normal(size=(60, 30))
        x[np.arange(60), rng.integers(0, 30, 60)] += 25
        x -= np.log(np.exp(x).sum(-1, keepdims=True))
        assert beam_search(x) == greedy(x)
    p = np.full((6, 10), 1e-4)
    for i, (a, b) in enumerate([(3, 3), (0, 0), (5, 4), (0, 0), (6, 6), (0, 0)]):
        p[i, a] += .8
        p[i, b] += .15
    x = np.log(p / p.sum(-1, keepdims=True))
    assert beam_search(x) == [3, 5, 6]
    assert beam_search(x, build_trie([[3, 4, 6]])) == [3, 4, 6]   # the listed name wins
    assert beam_search(x, build_trie([[3, 4, 7]])) == [3, 5, 6]   # a name not finished changes nothing
    print("ok")
