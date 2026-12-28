import numpy as np

def build(d, bigM=None):
    G, T = len(d["gens"]), d["T"]; n = 3 * G * T
    U = lambda g, t: g * T + t
    V = lambda g, t: G * T + g * T + t
    P = lambda g, t: 2 * G * T + g * T + t
    c, lb, ub, integ = np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n)
    A, lo, hi = [], [], []
    def row(terms, l, h):
        a = np.zeros(n)
        for j, k in terms: a[j] += k
        A.append(a); lo.append(l); hi.append(h)
    for g, x in enumerate(d["gens"]):
        for t in range(T):
            c[U(g,t)], c[V(g,t)], c[P(g,t)] = x["fix"], x["start"], x["var"]
            ub[P(g,t)] = x["pmax"]; integ[U(g,t)] = 1
            M = x["pmax"] if bigM is None else bigM
            row([(P(g,t), 1), (U(g,t), -M)], -np.inf, 0)
            row([(P(g,t), 1), (U(g,t), -x["pmin"])], 0, np.inf)
            prev_u = [(U(g,t-1), 1)] if t else []; k = 0 if t else x["u0"]
            row([(V(g,t), 1), (U(g,t), -1)] + prev_u, -k, np.inf)
            prev_p = [(P(g,t-1), -1)] if t else []; p0 = 0 if t else x["p0"]
            R = max(x["ramp"], x["pmin"])
            row([(P(g,t), 1), (V(g,t), -(x["pmax"] - R))] + prev_p, -np.inf, R + p0)
            row([(P(g,t), -1)] + ([(P(g,t-1), 1)] if t else []) + [(U(g,t), R - x["pmax"])],
                -np.inf, x["pmax"] - p0)
    for t in range(T):
        row([(P(g,t), 1) for g in range(G)], d["demand"][t], d["demand"][t])
        row([(U(g,t), x["pmax"]) for g, x in enumerate(d["gens"])],
            (1 + d["reserve"]) * d["demand"][t], np.inf)
    return dict(c=c, A=np.array(A), lo=np.array(lo), hi=np.array(hi), lb=lb, ub=ub), integ

def unpack(d, x):
    G, T = len(d["gens"]), d["T"]
    return [x[k*G*T:(k+1)*G*T].reshape(G, T) for k in range(3)]
