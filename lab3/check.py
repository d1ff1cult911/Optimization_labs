import numpy as np

def check(d, u, p, obj, tol=1e-6):
    g = d["gens"]; col = lambda k: np.array([x[k] for x in g], float)[:, None]
    pmax, pmin, ramp = col("pmax"), col("pmin"), col("ramp")
    R = np.maximum(ramp, pmin); ur = np.round(u)
    uprev = np.c_[col("u0"), ur[:, :-1]]; pprev = np.c_[col("p0"), p[:, :-1]]
    start = np.maximum(ur - uprev, 0); stop = np.maximum(uprev - ur, 0)
    D = np.array(d["demand"], float)
    cost = (col("fix") * ur + col("start") * start + col("var") * p).sum()
    v = {"целочисленность u": np.abs(u - ur).max(),
         "баланс": np.abs(p.sum(0) - D).max(),
         "резерв": ((1 + d["reserve"]) * D - (pmax * ur).sum(0)).max(),
         "максимум (связка big-M)": (p - pmax * ur).max(),
         "минимум": (pmin * ur - p).max(),
         "рампа вверх": (p - pprev - np.where(start == 1, pmax, R)).max(),
         "рампа вниз": (pprev - p - np.where(stop == 1, pmax, R)).max(),
         "пересчёт цели (отн.)": abs(cost - obj) / max(1, abs(cost))}
    return {k: (float(max(0, a)), bool(a <= tol)) for k, a in v.items()}, float(cost)
