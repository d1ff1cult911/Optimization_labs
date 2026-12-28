import sys, json, copy, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent / "common")]
from solver import solve
from generate_data import generate
from model import build, unpack
from check import check
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)

def run(d, tag, relax=False, bigM=None, limit=60, presolve="choose"):
    m, integ = build(d, bigM)
    r = solve(**m, integer=None if relax else integ, log=OUT / f"solver_{tag}.log",
              options=dict(time_limit=float(limit), mip_rel_gap=1e-4, presolve=presolve))
    if r["ok"]:
        r["u"], r["v"], r["p"] = unpack(d, r["x"])
    return r

def dispatch(d, on):
    g = d["gens"]; G, T = on.shape; p = np.zeros((G, T))
    prev = [x["p0"] for x in g]; uprev = [x["u0"] for x in g]
    for t in range(T):
        lo, hi = np.zeros(G), np.zeros(G)
        for i, x in enumerate(g):
            if not on[i, t]: continue
            R = max(x["ramp"], x["pmin"])
            lo[i] = max(x["pmin"], prev[i] - R) if uprev[i] else x["pmin"]
            hi[i] = min(x["pmax"], prev[i] + R) if uprev[i] else x["pmax"]
        p[:, t] = lo; rest = d["demand"][t] - lo.sum()
        if rest < -1e-9 or d["demand"][t] > hi.sum() + 1e-9: return None
        for i in sorted(range(G), key=lambda i: g[i]["var"]):
            add = min(rest, hi[i] - lo[i]); p[i, t] += add; rest -= add
        prev, uprev = p[:, t].copy(), on[:, t].copy()
    return p

def greedy(d):
    g = d["gens"]; G, T = len(g), d["T"]; t0 = time.perf_counter()
    order = sorted(range(G), key=lambda i: g[i]["var"] + g[i]["fix"] / g[i]["pmax"])
    for extra in range(G):
        on = np.zeros((G, T))
        for t in range(T):
            cap, k = 0, 0
            while cap < (1 + d["reserve"]) * d["demand"][t] and k < G:
                cap += g[order[k]]["pmax"]; k += 1
            on[order[:min(G, k + extra)], t] = 1
        p = dispatch(d, on)
        if p is not None:
            prev = np.c_[[x["u0"] for x in g], on[:, :-1]]
            obj = sum((x["fix"] * on[i] + x["start"] * np.maximum(on[i] - prev[i], 0) + x["var"] * p[i]).sum()
                      for i, x in enumerate(g))
            return dict(u=on, p=p, obj=float(obj), time=time.perf_counter() - t0, extra=extra)
    return None

def scenarios(d):
    deficit = copy.deepcopy(d); deficit["gens"][0]["pmax"] = int(d["gens"][0]["pmax"] * .8)
    stress = copy.deepcopy(deficit); stress["demand"] = [round(v * 1.03) for v in d["demand"]]
    extreme = copy.deepcopy(deficit); extreme["demand"] = [round(v * 1.15) for v in d["demand"]]
    return {"base": d, "deficit": deficit, "stress": stress, "extreme": extreme}

def elastic(d):
    m, integ = build(d); n, T = len(m["c"]), d["T"]
    first = len(m["lo"]) - 2 * T
    E = np.zeros((len(m["lo"]), 2 * T))
    for k in range(2 * T): E[first + k, k] = 1
    r = solve(np.r_[np.zeros(n), np.ones(2 * T)], np.c_[m["A"], E], m["lo"], m["hi"],
              np.r_[m["lb"], np.zeros(2 * T)], np.r_[m["ub"], np.full(2 * T, np.inf)],
              integer=np.r_[integ, np.zeros(2 * T)])
    s = r["x"][n:]
    return {f"{'баланс' if k % 2 == 0 else 'резерв'}, час {k//2+1}": round(float(v), 1)
            for k, v in enumerate(s) if v > 1e-6}

def plot_dispatch(d, r, tag):
    h = np.arange(1, d["T"] + 1); bottom = np.zeros(d["T"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, x in enumerate(d["gens"]):
        ax.bar(h, r["p"][i], bottom=bottom, label=x["name"]); bottom += r["p"][i]
    ax.plot(h, d["demand"], "k.-", label="спрос"); ax.set_xlabel("час"); ax.set_ylabel("МВт")
    ax.set_title(tag); ax.legend(ncol=5, fontsize=8); fig.tight_layout()
    fig.savefig(OUT / f"dispatch_{tag}.png", dpi=130); plt.close(fig)

def main():
    d = generate()
    (HERE / "data.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    table, checks = [], {}
    for tag, s in scenarios(d).items():
        r, lp, gr = run(s, tag), run(s, tag + "_lp", relax=True), greedy(s)
        row = dict(scenario=tag, status=r["status"], milp=r["obj"], lp=lp["obj"])
        if r["ok"]:
            chk, _ = check(s, r["u"], r["p"], r["obj"]); checks[tag] = chk
            row.update(integrality_gap_pct=100 * (r["obj"] - lp["obj"]) / r["obj"],
                       bb_gap_pct=100 * r["gap"], nodes=r["nodes"], time_s=r["time"],
                       unit_hours=int(r["u"].round().sum()))
            names = [x["name"] for x in s["gens"]]; hours = range(1, s["T"] + 1)
            for key, mat in (("u", r["u"].round().astype(int)), ("p", r["p"]), ("u_lp", lp["u"])):
                pd.DataFrame(mat, names, hours).to_csv(OUT / f"solution_{tag}_{key}.csv")
            pd.DataFrame(chk, index=["violation", "ok"]).T.to_csv(OUT / f"check_{tag}.csv")
            plot_dispatch(s, r, tag)
        if gr:
            gc, _ = check(s, gr["u"], gr["p"], gr["obj"])
            row.update(greedy=gr["obj"], greedy_time_s=gr["time"], greedy_feasible=all(v[1] for v in gc.values()),
                       greedy_gap_pct=100 * (gr["obj"] / r["obj"] - 1) if r["ok"] else None)
        table.append(row)
    T = pd.DataFrame(table); T.to_csv(OUT / "scenarios.csv", index=False)

    bm = []
    for pre in ("choose", "off"):
        for M in (None, 1e3, 1e4, 1e6, 1e9):
            r = run(d, "bigM", bigM=M, presolve=pre)
            lp = run(d, "bigM_lp", relax=True, bigM=M, presolve=pre)
            row = dict(presolve=pre, M="Pmax" if M is None else f"{M:.0e}", status=r["status"], lp=lp["obj"])
            if r["ok"]:
                chk, true_cost = check(d, r["u"], r["p"], r["obj"])
                row.update(milp_reported=r["obj"], milp_recomputed=true_cost, nodes=r["nodes"], time_s=r["time"],
                           max_int_violation=chk["целочисленность u"][0],
                           max_link_violation_MW=chk["максимум (связка big-M)"][0],
                           feasible=all(v[1] for v in chk.values()))
            bm.append(row)
    conflict = elastic(scenarios(d)["extreme"])
    (OUT / "conflict_extreme.json").write_text(json.dumps(conflict, ensure_ascii=False, indent=1), encoding="utf-8")
    print(conflict)
    pd.DataFrame(bm).to_csv(OUT / "bigM.csv", index=False)

    sc = []
    for G in (4, 10, 20, 40):
        s = generate(G=G); r, gr = run(s, f"scale{G}"), greedy(s)
        sc.append(dict(generators=G, binaries=G * 12, status=r["status"], time_s=r["time"],
                       bb_gap_pct=100 * r["gap"], nodes=r["nodes"], milp=r["obj"],
                       greedy_time_s=gr["time"] if gr else None,
                       greedy_gap_pct=100 * (gr["obj"] / r["obj"] - 1) if gr else None))
    S = pd.DataFrame(sc); S.to_csv(OUT / "scaling.csv", index=False)
    for tag in ("bigM", "bigM_lp"): (OUT / f"solver_{tag}.log").unlink()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].semilogy(S.generators, S.time_s, "o-"); ax[0].set_ylabel("время, с")
    ax[1].plot(S.generators, S.bb_gap_pct, "o-"); ax[1].set_ylabel("MIP gap, %")
    for a in ax: a.set_xlabel("число генераторов")
    fig.tight_layout(); fig.savefig(OUT / "scaling.png", dpi=130)
    print(json.dumps(d)); print(T.T.to_string()); print(pd.DataFrame(bm).T.to_string()); print(S.T.to_string())
    base = run(d, "base")
    print(base["u"].round().astype(int)); print(base["p"].round(1))
    print(run(d, "base_lp", relax=True)["u"].round(2)); g = greedy(d); print(g["u"].astype(int), g["extra"])

if __name__ == "__main__":
    main()
    import runpy; runpy.run_path(str(HERE / "demo_bigM_leak.py"))
