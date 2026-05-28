"""
xgboost_housing.py
------------------
XGBoost demo for housing price prediction using a Kaggle-style dataset.
If train.csv from the Kaggle House Prices competition is present in ./data/,
it is loaded; otherwise a synthetic dataset with similar features is generated.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb


SEED = 42
DATA_PATH = os.path.join("data", "train.csv")


# ---------------------------------------------------------------------------
# 1. Load or generate data
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        print(f"Loading data from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        return df.sample(n=min(10000, len(df)), random_state=SEED).reset_index(drop=True)

    print("Kaggle train.csv not found — generating synthetic dataset.")
    rng = np.random.default_rng(SEED)
    n = 2000
    df = pd.DataFrame({
        "OverallQual":    rng.integers(1, 11, n),
        "GrLivArea":      rng.integers(500, 4000, n),
        "GarageCars":     rng.integers(0, 4, n),
        "TotalBsmtSF":    rng.integers(0, 3000, n),
        "1stFlrSF":       rng.integers(300, 3000, n),
        "FullBath":       rng.integers(0, 4, n),
        "TotRmsAbvGrd":   rng.integers(2, 12, n),
        "YearBuilt":      rng.integers(1900, 2023, n),
        "YearRemodAdd":   rng.integers(1950, 2023, n),
        "LotArea":        rng.integers(1500, 20000, n),
        "Neighborhood":   rng.choice(["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst"], n),
        "BldgType":       rng.choice(["1Fam", "2fmCon", "Duplex", "TwnhsE"], n),
    })
    # Simulate price with noise
    df["price"] = (
        df["OverallQual"] * 15000
        + df["GrLivArea"] * 55
        + df["GarageCars"] * 8000
        + df["TotalBsmtSF"] * 20
        + rng.normal(0, 15000, n)
    ).clip(50000, 800000)
    return df


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame):
    target_col = "price"
    y = np.log1p(df[target_col])  # log-transform target

    # Drop id-like and target columns
    drop_cols = [c for c in ["Id", "price"] if c in df.columns]
    X = df.drop(columns=drop_cols)

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    # Encode categoricals
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[cat_cols] = enc.fit_transform(X[cat_cols].astype(str))

    # Impute numeric
    imp = SimpleImputer(strategy="median")
    X[num_cols] = imp.fit_transform(X[num_cols])

    return X, y


# ---------------------------------------------------------------------------
# 3. Train & Evaluate
# ---------------------------------------------------------------------------

def train_and_evaluate(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        early_stopping_rounds=20,
        eval_metric="rmse",
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test)

    # Reverse log transform for interpretable metrics
    rmse = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(y_pred)))
    mae  = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))
    r2   = r2_score(y_test, y_pred)

    print("\n=== XGBoost Results ===")
    print(f"  RMSE : ${rmse:,.0f}")
    print(f"  MAE  : ${mae:,.0f}")
    print(f"  R²   : {r2:.4f}")

    return model, X_test, y_test, y_pred


# ---------------------------------------------------------------------------
# 4. Plots
# ---------------------------------------------------------------------------

def plot_results(model, X_test, y_test, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Feature importance
    feat_imp = pd.Series(model.feature_importances_, index=X_test.columns)
    feat_imp.nlargest(15).sort_values().plot(kind="barh", ax=axes[0], color="steelblue")
    axes[0].set_title("Top 15 Feature Importances")
    axes[0].set_xlabel("Importance Score")

    # Actual vs Predicted
    actual = np.expm1(y_test)
    predicted = np.expm1(y_pred)
    axes[1].scatter(actual, predicted, alpha=0.4, s=15, color="steelblue")
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    axes[1].plot(lims, lims, "r--", linewidth=1)
    axes[1].set_xlabel("Actual Sale Price ($)")
    axes[1].set_ylabel("Predicted Sale Price ($)")
    axes[1].set_title("Actual vs Predicted — XGBoost")

    plt.tight_layout()
    plt.savefig("xgboost_results.png", dpi=150)
    print("  Saved plot → xgboost_results.png")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    df = load_data()
    print(f"Dataset shape: {df.shape}")

    X, y = preprocess(df)
    model, X_test, y_test, y_pred = train_and_evaluate(X, y)
    plot_results(model, X_test, y_test, y_pred)
