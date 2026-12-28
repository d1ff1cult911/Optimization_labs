import sys, json, copy, heapq
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, networkx as nx
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent / "common")]
from solver import solve
from generate_data import generate
from model import build
from check import check
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)

def run(d, tag, integer=False):
    m = build(d)
    r = solve(**m, log=OUT / f"solver_{tag}.log", integer=np.ones(len(m["c"])) if integer else None)
    if r["ok"]: r["check"] = check(d, r["x"], r["obj"])
    return r

def shortfall(d):
    m = build(d); short = [i for i, b in enumerate(d["balance"]) if b < 0]
    E = np.zeros((len(d["ports"]), len(short)))
    for k, i in enumerate(short): E[i, k] = -1
    r = solve(np.r_[np.zeros(len(m["c"])), np.ones(len(short))], np.c_[m["A"], E], m["lo"], m["hi"],
              np.r_[m["lb"], np.zeros(len(short))], np.r_[m["ub"], [-d["balance"][i] for i in short]])
    return {d["ports"][i]: float(v) for i, v in zip(short, r["x"][len(m["c"]):]) if v > 1e-7}

def damage(d, penalty=10000):
    m = build(d); n = len(m["c"]); short = [i for i, b in enumerate(d["balance"]) if b < 0]
    E = np.zeros((len(d["ports"]), len(short)))
    for k, i in enumerate(short): E[i, k] = -1
    r = solve(np.r_[m["c"], np.full(len(short), penalty)], np.c_[m["A"], E], m["lo"], m["hi"],
              np.r_[m["lb"], np.zeros(len(short))], np.r_[m["ub"], [-d["balance"][i] for i in short]])
    return float(m["c"] @ r["x"][:n]), float(r["x"][n:].sum()), r["x"][:n]

def greedy(d):
    bal = dict(zip(d["ports"], d["balance"])); f = np.zeros(len(d["arcs"]))
    while any(v < 0 for v in bal.values()):
        heap = [(0, p, []) for p, v in bal.items() if v > 0]; heapq.heapify(heap)
        seen, found = set(), None
        while heap:
            cost, u, path = heapq.heappop(heap)
            if u in seen: continue
            seen.add(u)
            if bal[u] < 0: found = (u, path); break
            for k, a in enumerate(d["arcs"]):
                if a["src"] == u and a["cap"] - f[k] > 0:
                    heapq.heappush(heap, (cost + a["cost"], a["dst"], path + [k]))
        if not found: break
        end, path = found; start = d["arcs"][path[0]]["src"]
        q = min([bal[start], -bal[end]] + [d["arcs"][k]["cap"] - f[k] for k in path])
        for k in path: f[k] += q
        bal[start] -= q; bal[end] += q
    return f, -sum(v for v in bal.values() if v < 0)

def draw(d, f, title, path):
    G = nx.DiGraph(); pos = dict(zip(d["ports"], map(tuple, d["pos"])))
    G.add_nodes_from(d["ports"])
    for a, v in zip(d["arcs"], f):
        if a["cap"] > 0: G.add_edge(a["src"], a["dst"], f=v, cap=a["cap"])
    fig, ax = plt.subplots(figsize=(11, 7)); style = "arc3,rad=0.12"
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=2300,
        node_color=["#9fd49f" if b > 0 else "#f4a6a6" for b in d["balance"]])
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9,
        labels={p: f"{p}\n{b:+d}" for p, b in zip(d["ports"], d["balance"])})
    for u, v, e in G.edges(data=True):
        used = e["f"] > 1e-7; full = e["f"] >= e["cap"] - 1e-7
        nx.draw_networkx_edges(G, pos, [(u, v)], ax=ax, connectionstyle=style, node_size=2300,
            edge_color="red" if full else "black" if used else "#dddddd", width=2.5 if used else .7)
        if used:
            p, q = np.array(pos[u]), np.array(pos[v]); t = q - p
            xy = (p + q) / 2 + 0.07 * np.array([t[1], -t[0]])
            ax.text(*xy, f"{e['f']:.0f}/{e['cap']}", fontsize=9, ha="center",
                    bbox=dict(fc="white", ec="none", alpha=.85))
    ax.set_title(title); ax.axis("off"); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

def main():
    d = generate()
    (HERE / "data.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    base = run(d, "base"); assert base["ok"], base["status"]
    util = [v / a["cap"] for v, a in zip(base["x"], d["arcs"])]
    top = int(np.argmax(base["x"])); ta = d["arcs"][top]
    fail = copy.deepcopy(d); fail["arcs"][top]["cap"] = 0
    grow = copy.deepcopy(d); grow["balance"] = [b if b > 0 else b * 6 // 5 for b in d["balance"]]
    both = copy.deepcopy(grow); both["arcs"][top]["cap"] = 0
    scen = {"base": d, "arc_failure": fail, "demand_up20": grow, "stress_both": both}
    res = {k: run(v, k) for k, v in scen.items()}
    table = []
    for k, r in res.items():
        row = dict(scenario=k, status=r["status"], cost=r["obj"],
                   delta_pct=100 * (r["obj"] / base["obj"] - 1) if r["ok"] else None,
                   shortfall="" if r["ok"] else json.dumps(shortfall(scen[k])))
        table.append(row)
        if r["ok"]:
            pd.DataFrame(d["arcs"]).assign(cap=[a["cap"] for a in scen[k]["arcs"]], flow=r["x"]
                ).to_csv(OUT / f"solution_{k}.csv", index=False)
            pd.DataFrame(r["check"], index=["violation", "ok"]).T.to_csv(OUT / f"check_{k}.csv")
            draw(scen[k], r["x"], f"Сценарий {k}: стоимость {r['obj']:.0f}", OUT / f"net_{k}.png")
        else:
            cost, miss, f = damage(scen[k]); row.update(transport_cost=cost, unmet_teu=miss)
            pd.DataFrame(d["arcs"]).assign(cap=[a["cap"] for a in scen[k]["arcs"]], flow=f
                ).to_csv(OUT / f"solution_{k}_soft.csv", index=False)
            draw(scen[k], f, f"Сценарий {k}: дефицит {miss:.0f} TEU", OUT / f"net_{k}.png")
    g2, u2 = greedy(grow)
    greedy_grow = dict(cost=float(sum(a["cost"] * v for a, v in zip(d["arcs"], g2))), unmet=float(u2))
    pd.DataFrame(table).to_csv(OUT / "scenarios.csv", index=False)
    pd.DataFrame(dict(port=d["ports"], balance=d["balance"], dual=base["y"])
                 ).to_csv(OUT / "potentials.csv", index=False)
    bott = pd.DataFrame(d["arcs"]).assign(flow=base["x"], util=util, reduced_cost=base["d"])
    bott = bott[bott.util > 1 - 1e-9]; bott.to_csv(OUT / "bottlenecks.csv", index=False)
    f, unmet = greedy(d); gcost = float(sum(a["cost"] * v for a, v in zip(d["arcs"], f)))
    ip = run(d, "integer", integer=True)
    extra = dict(failed_arc=f"{ta['src']}->{ta['dst']}", greedy_cost=gcost, greedy_unmet=float(unmet),
                 greedy_gap_pct=100 * (gcost / base["obj"] - 1), greedy_check=check(d, f, gcost),
                 integer_cost=ip["obj"], greedy_demand_up=greedy_grow)
    (OUT / "extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d["balance"]); print(pd.DataFrame(d["arcs"]).assign(flow=base["x"], dual=base["d"]).to_string())
    print(pd.DataFrame(table).to_string()); print(base["y"]); print(bott.to_string())
    print({k: v for k, v in extra.items() if k != "greedy_check"})

if __name__ == "__main__": main()
