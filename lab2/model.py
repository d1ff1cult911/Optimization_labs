import numpy as np

def build(d):
    N, A = d["ports"], d["arcs"]
    M = np.zeros((len(N), len(A)))
    for k, a in enumerate(A):
        M[N.index(a["src"]), k] += 1; M[N.index(a["dst"]), k] -= 1
    b = np.array(d["balance"], float)
    return dict(c=np.array([a["cost"] for a in A], float), A=M, lo=np.full(len(N), -np.inf), hi=b,
                lb=np.zeros(len(A)), ub=np.array([a["cap"] for a in A], float))
