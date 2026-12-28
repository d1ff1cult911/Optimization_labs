import json, numpy as np
from pathlib import Path

def generate(seed=10210):
    rng = np.random.default_rng(seed)
    S = [f"П{i}" for i in range(1, 6)]
    P = ["Коробка", "Стрейч-плёнка", "Пакет", "Паллетный вкладыш"]
    demand = rng.integers(80, 161, 4)
    base = np.array([42.0, 30.0, 8.0, 55.0])
    price = np.round(base * rng.uniform(0.85, 1.15, (5, 4)), 2)
    z = (price - price.mean(0)) / price.std(0)
    defect = np.round(np.clip(2.0 - 0.7 * z + rng.normal(0, .25, (5, 4)), .3, 4), 2)
    max_defect = np.round(defect.mean(0), 2)
    cap = np.round(demand.sum() * rng.uniform(0.24, 0.34, 5)).astype(int)
    return dict(seed=seed, suppliers=S, products=P, demand=demand.tolist(),
                capacity=cap.tolist(), price=price.tolist(), defect=defect.tolist(),
                max_defect=max_defect.tolist(), max_share=0.6)

if __name__ == "__main__":
    Path(__file__).with_name("data.json").write_text(
        json.dumps(generate(), ensure_ascii=False, indent=1), encoding="utf-8")
