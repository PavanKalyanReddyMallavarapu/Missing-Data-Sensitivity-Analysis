from pathlib import Path
import pandas as pd, numpy as np
import statsmodels.api as sm

df = pd.read_csv(Path(__file__).parents[1]/"data/raw/missing.csv")
out_tables = Path(__file__).parents[1]/"outputs/tables"
out_tables.mkdir(parents=True, exist_ok=True)

# Strategy A: complete-case
cc = df.dropna()
X = sm.add_constant(cc[["age","ckd","lab"]])
m_cc = sm.Logit(cc["outcome"], X).fit(disp=False, maxiter=200)

# Strategy B: simple multiple imputation via bootstrap + conditional normal (demo)
M=20
coefs=[]
for i in range(M):
    dfi = df.copy()
    # impute lab with group-wise mean + noise
    mu = dfi.groupby("ckd")["lab"].transform(lambda x: x.mean())
    sigma = dfi["lab"].std(ddof=0)
    miss = dfi["lab"].isna()
    dfi.loc[miss, "lab"] = mu[miss] + np.random.normal(0, 0.15*sigma, miss.sum())
    Xi = sm.add_constant(dfi[["age","ckd","lab"]])
    mi = sm.Logit(dfi["outcome"], Xi).fit(disp=False, maxiter=200)
    coefs.append(mi.params)

coef_df = pd.DataFrame(coefs)
pooled = coef_df.mean().to_frame("pooled_coef").reset_index().rename(columns={"index":"term"})

# Save summaries
m_cc.summary2().tables[1].to_csv(out_tables/"complete_case_logit.csv")
pooled.to_csv(out_tables/"imputed_pooled_coefs.csv", index=False)

(Path(__file__).parents[1]/"report/summary.md").write_text(
    f"# Missing Data Sensitivity\n\nComplete-case N={len(cc):,} (of {len(df):,}).\n"
)
print("✅ imputation + sensitivity outputs written")
