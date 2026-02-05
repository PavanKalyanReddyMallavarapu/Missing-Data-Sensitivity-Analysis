from pathlib import Path
import numpy as np, pandas as pd

np.random.seed(9)
n=6000
age = np.clip(np.random.normal(56, 15, n), 18, 90)
ckd = (np.random.rand(n) < 0.10 + 0.10*(age>65)).astype(int)
lab = np.random.normal(90 - 10*ckd, 15, n)

# MAR missingness: older/ckd more missing
p_miss = 0.08 + 0.10*(age>65) + 0.08*ckd
mask = np.random.rand(n) < p_miss
lab[mask] = np.nan

y = (np.random.rand(n) < (0.12 + 0.07*ckd + 0.01*(age-50))).astype(int)

df = pd.DataFrame({"age":age, "ckd":ckd, "lab":lab, "outcome":y})
out = Path(__file__).parents[1]/"data/raw"; out.mkdir(parents=True, exist_ok=True)
df.to_csv(out/"missing.csv", index=False)
print("✅ wrote data/raw/missing.csv")
