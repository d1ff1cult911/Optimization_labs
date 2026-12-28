import numpy as np

def build(d):
    price, defect = np.array(d["price"]), np.array(d["defect"])
    I, J = price.shape
    D, C = np.array(d["demand"], float), np.array(d["capacity"], float)
    A, lo, hi, names = [], [], [], []
    def row(M, l, u, name):
        A.append(M.ravel()); lo.append(l); hi.append(u); names.append(name)
    for j in range(J):
        M = np.zeros((I, J)); M[:, j] = 1
        row(M, D[j], np.inf, f"спрос: {d['products'][j]}")
    for i in range(I):
        M = np.zeros((I, J)); M[i] = 1
        row(M, -np.inf, C[i], f"мощность: {d['suppliers'][i]}")
    for j in range(J):
        M = np.zeros((I, J)); M[:, j] = defect[:, j] - d["max_defect"][j]
        row(M, -np.inf, 0.0, f"качество: {d['products'][j]}")
    ub = np.tile(d["max_share"] * D, I)
    return dict(c=price.ravel(), A=np.array(A), lo=np.array(lo), hi=np.array(hi),
                lb=np.zeros(I * J), ub=ub, names=names)
