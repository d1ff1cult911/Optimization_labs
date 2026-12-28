import sys, json, copy
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent / "common")]
from solver import solve
from generate_data import generate
from model import build
from check import check
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)

def run(d, tag):
    m = build(d)
    r = solve(m["c"], m["A"], m["lo"], m["hi"], m["lb"], m["ub"], log=OUT / f"solver_{tag}.log")
    r["m"] = m
    if r["ok"]:
        r["X"] = r["x"].reshape(len(d["suppliers"]), -1)
        r["check"] = check(d, r["X"], r["obj"])
    return r

def modify(d, demand=1.0, cap=None):
    d = copy.deepcopy(d)
    d["demand"] = [v * demand for v in d["demand"]]
    for i, k in (cap or {}).items(): d["capacity"][i] *= k
    return d

def elastic(d):
    m = build(d); n, rows = len(m["c"]), len(m["names"])
    E, idx = [], []
    for k, name in enumerate(m["names"]):
        if name.startswith(("спрос", "мощность")):
            col = np.zeros(rows); col[k] = 1 if name.startswith("спрос") else -1
            E.append(col); idx.append(name)
    E = np.array(E).T
    r = solve(np.r_[np.zeros(n), np.ones(len(idx))], np.c_[m["A"], E], m["lo"], m["hi"],
              np.r_[m["lb"], np.zeros(len(idx))], np.r_[m["ub"], np.full(len(idx), np.inf)])
    return {name: v for name, v in zip(idx, r["x"][n:]) if v > 1e-7}

def dual_check(m):
    A, lo, hi, c, ub = m["A"], m["lo"], m["hi"], m["c"], m["ub"]
    ge, le = np.isfinite(lo), np.isfinite(hi)
    M = np.c_[A[ge].T, -A[le].T, -np.eye(len(c))]
    obj = np.r_[lo[ge], -hi[le], -ub]
    r = solve(-obj, M, np.full(len(c), -np.inf), c, np.zeros(len(obj)), np.full(len(obj), np.inf))
    return -r["obj"]

def main():
    d = generate()
    (HERE / "data.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    base = run(d, "base"); assert base["ok"], base["status"]
    top = int(np.argmax(base["X"].sum(1)))
    scen = {"base": d,
            "deficit": modify(d, cap={top: 0.8}),
            "stress": modify(d, demand=1.2, cap={top: 0.8}),
            "extreme": modify(d, demand=1.4, cap={top: 0.6})}
    res = {k: run(v, k) for k, v in scen.items()}
    table = []
    for k, r in res.items():
        table.append(dict(scenario=k, status=r["status"], cost_thous_rub=r["obj"],
                          delta_pct=None if not r["ok"] else 100 * (r["obj"] / base["obj"] - 1)))
        if r["ok"]:
            pd.DataFrame(r["X"], d["suppliers"], d["products"]).to_csv(OUT / f"solution_{k}.csv")
            pd.DataFrame(r["check"], index=["violation", "ok"]).T.to_csv(OUT / f"check_{k}.csv")
    pd.DataFrame(table).to_csv(OUT / "scenarios.csv", index=False)
    m = base["m"]
    _, rg = base["h"].getRanging()
    act = m["A"] @ base["x"]
    rows = pd.DataFrame(dict(constraint=m["names"], activity=act, lower=m["lo"], upper=m["hi"],
        shadow_price=base["y"], rhs_from=rg.row_bound_dn.value_, rhs_to=rg.row_bound_up.value_))
    rows.to_csv(OUT / "shadow_prices.csv", index=False)
    cols = pd.DataFrame(dict(var=[f"{s}/{p}" for s in d["suppliers"] for p in d["products"]],
        x=base["x"], price=m["c"], reduced_cost=base["d"],
        cost_from=rg.col_cost_dn.value_[:len(m["c"])], cost_to=rg.col_cost_up.value_[:len(m["c"])]))
    cols.to_csv(OUT / "cost_ranges.csv", index=False)
    pred = []
    for i, s in enumerate(d["suppliers"]):
        k = m["names"].index(f"мощность: {s}")
        for label, delta in (("-1", -1.0), ("-20%", -0.2 * d["capacity"][i])):
            r = run(modify(d, cap={i: 1 + delta / d["capacity"][i]}), "tmp")
            pred.append(dict(supplier=s, change=label, forecast=base["y"][k] * delta,
                             actual=r["obj"] - base["obj"] if r["ok"] else None, status=r["status"]))
    (OUT / "solver_tmp.log").unlink()
    pd.DataFrame(pred).to_csv(OUT / "shadow_vs_actual.csv", index=False)
    extra = dict(dual_objective=dual_check(m), primal_objective=base["obj"],
                 elastic_extreme=elastic(scen["extreme"]) if not res["extreme"]["ok"] else {})
    (OUT / "extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=1), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4.5)); bottom = np.zeros(4)
    for i, s in enumerate(d["suppliers"]):
        ax.bar(d["products"], base["X"][i], bottom=bottom, label=s); bottom += base["X"][i]
    ax.set_ylabel("тыс. шт."); ax.set_title("Базовый план закупок"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "plan.png", dpi=130)
    print(json.dumps(d, ensure_ascii=False)); print(pd.DataFrame(table).to_string())
    print(pd.DataFrame(base["X"], d["suppliers"], d["products"]).round(3))
    print(rows.round(3).to_string()); print(cols.round(2).to_string())
    print(pd.DataFrame(pred).round(2).to_string()); print(extra)
    for k, r in res.items():
        if r["ok"]: print(k, "top", d["suppliers"][top], r["X"].round(1).tolist(), r["check"])

if __name__ == "__main__": main()
