import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent / "common"))
from solver import solve

rows = ["M,presolve,status,u,p,cost"]
for pre in ("choose", "off"):
    for M in (400, 1e4, 1e6, 1e9, 1e12):
        r = solve([90000, 1500], [[-M, 1], [0, 1]], [-np.inf, 400], [0, 400], [0, 0], [1, 1000],
                  integer=[1, 0], options={"presolve": pre})
        rows.append(f"{M:g},{pre},{r['status']}," + (f"{r['x'][0]:.3g},{r['x'][1]:g},{r['obj']:.1f}" if r["ok"] else ",,"))
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "bigM_leak.csv").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
