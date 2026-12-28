import json, numpy as np
from pathlib import Path

def generate(seed=10210):
    rng = np.random.default_rng(seed)
    ports = list("ABCDEF")
    pos = [[0, 1], [1, 2], [1, 0], [2.3, 2], [2.3, 0], [3.3, 1]]
    sur = rng.integers(180, 321, 3); total = int(round(sur.sum() / 1.22))
    w = rng.dirichlet([8, 8, 8]); dem = np.floor(w * total).astype(int); dem[-1] += total - dem.sum()
    bal = [int(sur[0]), int(sur[1]), -int(dem[0]), int(sur[2]), -int(dem[1]), -int(dem[2])]
    links = [("A","B"),("A","C"),("B","C"),("B","D"),("C","E"),("B","E"),("C","D"),("D","E"),("D","F"),("E","F")]
    arcs = []
    for a, b in links:
        dist = np.hypot(*np.subtract(pos[ports.index(a)], pos[ports.index(b)]))
        for u, v in ((a, b), (b, a)):
            arcs.append(dict(src=u, dst=v, cost=int(round(100 * dist * rng.uniform(.8, 1.25))),
                             cap=int(rng.integers(10, 25) * 10)))
    return dict(seed=seed, ports=ports, pos=pos, balance=bal, arcs=arcs)

if __name__ == "__main__":
    Path(__file__).with_name("data.json").write_text(json.dumps(generate(), indent=1), encoding="utf-8")
