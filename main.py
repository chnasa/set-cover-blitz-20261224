import sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    taken = 0
    uncovered = full
    # iterative reduction: dominance + essential elements
    while True:
        masks = list({m & uncovered for m in masks if m & uncovered})
        masks.sort(key=int.bit_count, reverse=True)
        kept = []
        for m in masks:
            for b in kept:
                if m | b == b:
                    break
            else:
                kept.append(m)
        masks = kept
        cnt = [0] * U
        owner = [-1] * U
        for i, m in enumerate(masks):
            mm = m
            while mm:
                lsb = mm & -mm
                e = lsb.bit_length() - 1
                cnt[e] += 1
                owner[e] = i
                mm ^= lsb
        essential = set()
        mm = uncovered
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            if cnt[e] == 1:
                essential.add(owner[e])
            mm ^= lsb
        if not essential:
            break
        for i in essential:
            uncovered &= ~masks[i]
            taken += 1
        if not uncovered:
            return taken
        masks = [m for i, m in enumerate(masks) if i not in essential]
    if not uncovered:
        return taken
    # upper bound: greedy max-gain cover
    def greedy(unc):
        rem = unc; c = 0
        while rem:
            best = None; bestg = -1
            for m in masks:
                g = (m & rem).bit_count()
                if g > bestg:
                    bestg = g; best = m
            rem &= ~best; c += 1
        return c
    ub = greedy(uncovered)
    by_elem = [[] for _ in range(U)]
    compat = [0] * U
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            by_elem[e].append(m)
            compat[e] |= m
            mm ^= lsb
    elems = [e for e in range(U) if (uncovered >> e) & 1]
    pack = [(1 << e, compat[e]) for e in sorted(elems, key=lambda e: compat[e].bit_count())]
    branch = [(1 << e, by_elem[e]) for e in sorted(elems, key=lambda e: len(by_elem[e]))]
    max_size = max(m.bit_count() for m in masks)
    cand = uncovered; plb = 0
    for bit, comp in pack:
        if cand & bit:
            plb += 1; cand &= ~comp
            if not cand:
                break
    lb0 = max((uncovered.bit_count() + max_size - 1) // max_size, plb)
    if lb0 >= ub:
        return taken + ub
    if ub <= 5 or (ub == 6 and max_size >= 12):
        # iterative-deepening decision, k ascending from lower bound
        failed = {}
        def can(unc, k):
            if not unc:
                return True
            if k <= 0:
                return False
            if failed.get(unc, -1) >= k:
                return False
            if unc.bit_count() > k * max_size:
                failed[unc] = max(failed.get(unc, -1), k)
                return False
            if k == 1:
                for m in masks:
                    if m & unc == unc:
                        return True
                failed[unc] = max(failed.get(unc, -1), 1)
                return False
            cand2 = unc; lb = 0
            for bit, comp in pack:
                if cand2 & bit:
                    lb += 1
                    if lb > k:
                        failed[unc] = max(failed.get(unc, -1), k)
                        return False
                    cand2 &= ~comp
                    if not cand2:
                        break
            for bit, cands in branch:
                if unc & bit:
                    break
            gains = sorted((m & unc for m in cands), key=int.bit_count, reverse=True)
            kept = []
            for g in gains:
                for h in kept:
                    if g | h == h:
                        break
                else:
                    kept.append(g)
            for g in kept:
                if can(unc & ~g, k - 1):
                    return True
            failed[unc] = max(failed.get(unc, -1), k)
            return False
        for k in range(lb0, ub):
            if can(uncovered, k):
                return taken + k
        return taken + ub
    # branch and bound optimization for larger optima
    best = [ub]
    seen = {}
    def dfs(unc, depth):
        pop = unc.bit_count()
        need = (pop + max_size - 1) // max_size
        if depth + need >= best[0]:
            return
        prev = seen.get(unc)
        if prev is not None and prev <= depth:
            return
        seen[unc] = depth
        cand2 = unc; lb = 0
        limit = best[0] - depth
        for bit, comp in pack:
            if cand2 & bit:
                lb += 1
                if lb >= limit:
                    return
                cand2 &= ~comp
                if not cand2:
                    break
        for bit, cands in branch:
            if unc & bit:
                break
        gains = sorted((m & unc for m in cands), key=int.bit_count, reverse=True)
        kept = []
        for g in gains:
            for h in kept:
                if g | h == h:
                    break
            else:
                kept.append(g)
        nd = depth + 1
        for g in kept:
            rest = unc & ~g
            if not rest:
                if nd < best[0]:
                    best[0] = nd
                return
            dfs(rest, nd)
    dfs(uncovered, 0)
    return taken + best[0]

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]; i = 1
    out = []
    for _ in range(t):
        U = data[i]; M = data[i + 1]; i += 2
        masks = []
        for _ in range(M):
            k = data[i]; i += 1
            m = 0
            for _ in range(k):
                m |= 1 << data[i]; i += 1
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
