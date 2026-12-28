import numpy as np

def check(d, X, obj, tol=1e-7):
    price, defect = np.array(d["price"]), np.array(d["defect"])
    D = np.array(d["demand"], float)
    v = {
        "неотрицательность": max(0, -X.min()),
        "спрос": max(0, (D - X.sum(0)).max()),
        "мощность поставщиков": max(0, (X.sum(1) - d["capacity"]).max()),
        "доля поставщика": max(0, (X - d["max_share"] * D).max()),
        "качество": max(0, ((defect * X).sum(0) - np.array(d["max_defect"]) * X.sum(0)).max()),
        "пересчёт цели": abs((price * X).sum() - obj),
    }
    return {k: (float(val), bool(val <= tol)) for k, val in v.items()}
