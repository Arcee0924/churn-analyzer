import pandas as pd
import shap

def _orig_col(name, cols):
    s = name.split("__", 1)[1]
    matches = [c for c in cols if s == c or s.startswith(c + "_")]
    return max(matches, key=len)

def explain_customer(pipe, row_df, top_n=5):
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    Xt = pre.transform(row_df)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    names = pre.get_feature_names_out()

    sv = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]

    contrib = pd.Series(sv[0], index=names)
    grouped = contrib.groupby(lambda n: _orig_col(n, row_df.columns)).sum()
    top = grouped.reindex(grouped.abs().sort_values(ascending=False).index).head(top_n)

    return pd.DataFrame({
        "factor": top.index,
        "customer_value": [row_df.iloc[0][c] for c in top.index],
        "impact": top.round(3).values,
        "effect": ["raises risk" if v > 0 else "lowers risk" for v in top.values],
    })
