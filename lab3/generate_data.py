import json, numpy as np
from pathlib import Path

def generate(seed=10210, G=4, T=12):
    rng = np.random.default_rng(seed)
    types = [
        (400, .40, 1500, 90000, 600000, .25), (300, .35, 1900, 60000, 300000, .35),
        (200, .25, 2500, 30000, 100000, .50), (120, .20, 3400, 12000, 30000, .80)]
    gens = []
    for g in range(G):
        P, mn, var, fix, st, rr = types[g % 4]; k = rng.uniform(.9, 1.1, 5)
        pmax = int(round(P * k[0]))
        gens.append(dict(name=f"G{g+1}", pmax=pmax, pmin=int(round(mn * pmax)), var=int(round(var * k[1])),
                         fix=int(round(fix * k[2])), start=int(round(st * k[3])),
                         ramp=int(round(rr * pmax * k[4])), u0=int(g % 4 == 0), p0=0))
        if gens[-1]["u0"]: gens[-1]["p0"] = int(round(.6 * pmax))
    shape = np.array([.45, .43, .47, .58, .70, .78, .80, .74, .72, .82, .76, .60])[:T]
    cap = sum(x["pmax"] for x in gens)
    demand = [int(round(cap * s * rng.uniform(.97, 1.03))) for s in shape]
    return dict(seed=seed, T=T, reserve=0.10, gens=gens, demand=demand)

if __name__ == "__main__":
    Path(__file__).with_name("data.json").write_text(json.dumps(generate(), indent=1), encoding="utf-8")
