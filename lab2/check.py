import numpy as np

def check(d, f, obj, tol=1e-7):
    net = {p: 0.0 for p in d["ports"]}
    for a, v in zip(d["arcs"], f):
        net[a["src"]] += v; net[a["dst"]] -= v
    viol = {f"баланс {p}": max(0, net[p] - b) for p, b in zip(d["ports"], d["balance"])}
    viol["нижние границы"] = max(0, -min(f))
    viol["пропускные способности"] = max(0, max(v - a["cap"] for a, v in zip(d["arcs"], f)))
    viol["пересчёт цели"] = abs(sum(a["cost"] * v for a, v in zip(d["arcs"], f)) - obj)
    return {k: (float(v), bool(v <= tol)) for k, v in viol.items()}
