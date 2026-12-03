# https://github.com/giorgostzamouranis/Machine_Learning_proj_1
"""Next-day rain prediction from daily Australian weather observations.

Loads the train/validation CSV, engineers intra-day change features, and
compares seven scikit-learn classifiers on a stratified hold-out set.
F1 is the primary metric because the positive class (rain) is the minority.
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "train-val.csv"
TARGET = "RainTomorrow"
SEED = 42
CATEGORICAL = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm"]
RAW_DAILY = ["MinTemp", "MaxTemp", "Humidity9am", "Humidity3pm",
             "Pressure9am", "Pressure3pm", "Cloud9am", "Cloud3pm"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add seasonality and 9am->3pm change features; cast categoricals.

    The raw morning/afternoon readings are replaced by their differences
    to reduce collinearity between paired measurements.
    """
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out["Month"] = out["Date"].dt.month
    out["TempDiff"] = out["MaxTemp"] - out["MinTemp"]
    for var in ("Humidity", "Pressure", "Cloud"):
        out[f"{var}Diff"] = out[f"{var}3pm"] - out[f"{var}9am"]
    out[CATEGORICAL] = out[CATEGORICAL].astype("category")
    return out.drop(columns=["ID", "Date", *RAW_DAILY])


def build_preprocessor(numeric: list[str]) -> ColumnTransformer:
    """Mean-impute and standardise numeric columns; mode-impute and one-hot
    encode categorical columns. Dense output is required by GaussianNB."""
    num = Pipeline([("impute", SimpleImputer(strategy="mean")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, CATEGORICAL)])


def evaluate_models(models: dict, prep: ColumnTransformer,
                    X_tr, y_tr, X_val, y_val) -> pd.DataFrame:
    """Fit each model in a pipeline with the preprocessor and score it on the
    validation split. Preprocessing is fitted on training data only."""
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)]).fit(X_tr, y_tr)
        y_pred = pipe.predict(X_val)
        rows.append({"model": name, "F1": f1_score(y_val, y_pred),
                     "accuracy": accuracy_score(y_val, y_pred)})
    return pd.DataFrame(rows).set_index("model").sort_values("F1", ascending=False).round(4)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]} "
          f"({df.shape[1] - 2} features + ID + target)")
    print("Dtypes:", df.dtypes.astype(str).value_counts().to_dict())
    print(f"{TARGET} balance:", df[TARGET].value_counts().to_dict())
    missing = df.isnull().mean().mul(100).round(1).sort_values(ascending=False)
    print("Missing values, top 6 (% of rows):", missing.head(6).to_dict())

    data = engineer_features(df)
    print("\nAfter feature engineering:", data.shape,
          "| dtypes:", data.dtypes.astype(str).value_counts().to_dict())
    X, y = data.drop(columns=TARGET), data[TARGET]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED)
    prep = build_preprocessor(X.select_dtypes("number").columns.tolist())

    models = {
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "MLP": MLPClassifier(max_iter=2000, random_state=SEED),
        "SVC": SVC(random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED),
    }
    scores = evaluate_models(models, prep, X_tr, y_tr, X_val, y_val)
    print("\nValidation scores (30% stratified hold-out):\n" + scores.to_string())
    print(f"Majority-class baseline accuracy: {1 - y_val.mean():.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
    data.boxplot(column="HumidityDiff", by=TARGET, ax=ax1, grid=False)
    fig.suptitle("")
    ax1.set(title="Humidity change (3pm - 9am) by next-day rain",
            xlabel=f"{TARGET} (0 = no, 1 = yes)", ylabel="Humidity change (percentage points)")
    ax2.barh(scores.index[::-1], scores["F1"][::-1], color="steelblue")
    for i, f1 in enumerate(scores["F1"][::-1]):
        ax2.text(f1 + 0.01, i, f"{f1:.3f}", va="center", fontsize=9)
    ax2.set(title="Validation F1 by classifier", xlim=(0, 1), xlabel="F1")
    fig.tight_layout()
    fig.savefig("rain_results.png", dpi=200)


if __name__ == "__main__":
    main()
