import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score

SEG_NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
SEG_CAT = ["Contract", "InternetService"]

SEGMENT_NAMES = {
    0: "Budget phone-only loyalists",
    1: "At-risk fiber newcomers",
    2: "Loyal premium fiber",
    3: "Mid-value DSL month-to-month",
}


def build_segmenter(k):
    pre = ColumnTransformer([
        ("num", StandardScaler(), SEG_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), SEG_CAT),
    ])
    return Pipeline([("pre", pre),
                     ("km", KMeans(n_clusters=k, n_init=10, random_state=42))])

def choose_k(df, k_range=range(2, 9)):
    rows = []
    for k in k_range:
        seg = build_segmenter(k).fit(df)
        Xt = seg.named_steps["pre"].transform(df)
        labels = seg.named_steps["km"].labels_
        rows.append({"k": k,
                     "inertia": seg.named_steps["km"].inertia_,
                     "silhouette": silhouette_score(Xt, labels, sample_size=2000, random_state=42)})
    return pd.DataFrame(rows)

def profile_segments(df, labels):
    d = df.copy()
    d["segment"] = labels
    agg = {"tenure": "mean", "MonthlyCharges": "mean"}
    if "Churn" in d.columns:
        agg["Churn"] = "mean"
    out = d.groupby("segment").agg(agg).round(2)
    out.insert(0, "customers", d.groupby("segment").size())
    return out
