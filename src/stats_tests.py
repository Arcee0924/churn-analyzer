import numpy as np
import pandas as pd
from scipy import stats

def chi_square_test(df, col, target="Churn"):
    table = pd.crosstab(df[col], df[target])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"feature": col, "test": "chi-square", "p_value": p, "effect_size": cramers_v}

def t_test(df, col, target="Churn"):
    churned = df.loc[df[target] == 1, col]
    retained = df.loc[df[target] == 0, col]
    t, p = stats.ttest_ind(churned, retained, equal_var=False)
    pooled_sd = np.sqrt((churned.var() + retained.var()) / 2)
    cohens_d = (churned.mean() - retained.mean()) / pooled_sd
    return {"feature": col, "test": "t-test", "p_value": p, "effect_size": abs(cohens_d)}

def run_all_tests(df, target="Churn"):
    results = []
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in df.select_dtypes("object").columns] + ["SeniorCitizen"]
    for col in categorical:
        if col in df.columns:
            results.append(chi_square_test(df, col, target))
    for col in numeric:
        if col in df.columns:
            results.append(t_test(df, col, target))
    out = pd.DataFrame(results)
    out["significant"] = out["p_value"] < 0.05
    return out.sort_values("effect_size", ascending=False).reset_index(drop=True)
