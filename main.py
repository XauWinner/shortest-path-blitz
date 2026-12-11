# Shortest Path Blitz — single-source shortest path, exact integers.
# Reads the one case file in /input/<id>.in, writes /output/<id>.out.
# Stdlib only. Dijkstra per distinct source, early stop once that source's
# targets settle, versioned distance arrays (no O(N) reset per source),
# (s, t) dedup, fast whole-file parse. Exact Python ints throughout.
import os
from heapq import heappush, heappop


def find_case():
    in_dir = "/input"
    try:
        names = os.listdir(in_dir)
    except OSError:
        in_dir = "input"
        names = os.listdir(in_dir)
    for nm in names:
        if nm.endswith(".in"):
            return in_dir, nm[:-3]
    raise FileNotFoundError("no .in file in " + in_dir)


def solve():
    in_dir, case_id = find_case()
    with open(os.path.join(in_dir, case_id + ".in"), "rb") as f:
        data = f.read().split()
    nums = list(map(int, data))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    adj = [[] for _ in range(n)]
    idx = 3
    maxw = 0
    dummies = 0
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        adj[u].append((v, w))
        if w > maxw:
            maxw = w
        if w > 1:
            dummies += w - 1

    # Small integer weights (0..64, bounded dummy expansion): 0-1 BFS on a
    # graph where every edge of weight w > 1 is split into w unit edges
    # through dummy nodes. A deque replaces the heap; measurably faster
    # (~20%) on 0/1/2-weight graphs. Otherwise plain heap Dijkstra.
    use_bfs = maxw <= 64 and dummies <= 100000
    n2 = n
    if use_bfs:
        nxt = n
        for u in range(n):
            orig = adj[u]
            if not orig:
                continue
            new = []
            for v, w in orig:
                if w <= 1:
                    new.append((v, w))
                else:
                    prev = u
                    for _ in range(w - 1):
                        d = nxt
                        nxt += 1
                        adj.append([])
                        if prev == u:
                            new.append((d, 1))
                        else:
                            adj[prev].append((d, 1))
                        prev = d
                    adj[prev].append((v, 1))
            adj[u] = new
        n2 = nxt

    # Group queries by source, then by target (dedupe repeated pairs).
    by_src = {}
    for i in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [i]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [i]
            else:
                lst.append(i)

    ans = [-1] * q
    if m == 0:
        # No edges: only s == t is reachable (distance 0).
        for s, d in by_src.items():
            lst = d.get(s)
            if lst is not None:
                for i in lst:
                    ans[i] = 0
    else:
        from collections import deque

        dist = [0] * n2
        seen = [0] * n2
        stamp = 0
        for s, tmap in by_src.items():
            # s == t answers are 0 without any search.
            self_lst = tmap.pop(s, None)
            if self_lst is not None:
                for i in self_lst:
                    ans[i] = 0
            if not tmap:
                continue
            stamp += 1
            remaining = len(tmap)
            dist[s] = 0
            seen[s] = stamp
            if use_bfs:
                dq = deque([s])
                while dq:
                    u = dq.popleft()
                    du = dist[u]
                    # tmap.pop: a node can sit in the deque twice; count it
                    # only the first time it is settled.
                    lst = tmap.pop(u, None)
                    if lst is not None:
                        for i in lst:
                            ans[i] = du
                        remaining -= 1
                        if remaining == 0:
                            break
                    for v, w in adj[u]:
                        nd = du + w
                        if seen[v] != stamp or nd < dist[v]:
                            dist[v] = nd
                            seen[v] = stamp
                            if w == 0:
                                dq.appendleft(v)
                            else:
                                dq.append(v)
            else:
                heap = [(0, s)]
                push = heappush
                pop = heappop
                while heap:
                    du, u = pop(heap)
                    if seen[u] != stamp or du != dist[u]:
                        continue
                    lst = tmap.get(u)
                    if lst is not None:
                        for i in lst:
                            ans[i] = du
                        remaining -= 1
                        if remaining == 0:
                            break
                    for v, w in adj[u]:
                        nd = du + w
                        if seen[v] != stamp or nd < dist[v]:
                            dist[v] = nd
                            seen[v] = stamp
                            push(heap, (nd, v))

    out_dir = "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        out_dir = "output"
        os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


solve()
