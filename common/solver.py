import numpy as np
import highspy

def solve(c, A, lo, hi, lb, ub, integer=None, log=None, options=None):
    h = highspy.Highs()
    h.setOptionValue("log_to_console", False)
    if log:
        open(log, "w").close()
        h.setOptionValue("log_file", str(log))
    h.setOptionValue("random_seed", 0)
    for k, v in (options or {}).items():
        h.setOptionValue(k, v)
    n = len(c)
    inf = highspy.kHighsInf
    clip = lambda a: np.clip(np.asarray(a, float), -inf, inf)
    h.addVars(n, clip(lb), clip(ub))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(c, float))
    for row, l, u in zip(np.asarray(A, float), clip(lo), clip(hi)):
        nz = np.flatnonzero(row).astype(np.int32)
        h.addRow(l, u, len(nz), nz, row[nz])
    if integer is not None:
        for j in np.flatnonzero(integer):
            h.changeColIntegrality(int(j), highspy.HighsVarType.kInteger)
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    sol, info = h.getSolution(), h.getInfo()
    ok = status == "Optimal" or (integer is not None and info.primal_solution_status == 2)
    return dict(status=status, ok=ok, h=h,
                x=np.array(sol.col_value) if ok else None,
                obj=info.objective_function_value if ok else None,
                y=np.array(sol.row_dual) if ok and integer is None else None,
                d=np.array(sol.col_dual) if ok and integer is None else None,
                gap=info.mip_gap if integer is not None else 0.0,
                nodes=info.mip_node_count if integer is not None else 0,
                time=h.getRunTime(), iters=info.simplex_iteration_count)
