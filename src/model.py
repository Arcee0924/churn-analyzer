import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

def build_pipeline(df, model, target="Churn"):
    X = df.drop(columns=target)
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre), ("model", model)])

def save_model(pipe, path="models/churn_model.joblib"):
    joblib.dump(pipe, path)

def load_model(path="models/churn_model.joblib"):
    return joblib.load(path)
