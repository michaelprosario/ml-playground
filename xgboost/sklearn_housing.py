"""
sklearn_housing.py
------------------
scikit-learn demo for housing price prediction using the California Housing dataset.
Compares LinearRegression, RandomForestRegressor, and GradientBoostingRegressor
inside a consistent Pipeline with StandardScaler preprocessing.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SEED = 42


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

def load_data():
    print("Loading California Housing dataset from scikit-learn ...")
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target  # median house value in $100k units
    print(f"  Features : {X.shape[1]}  |  Samples : {X.shape[0]}")
    return X, y, housing.feature_names


# ---------------------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------------------

def eda(X: pd.DataFrame, y: pd.Series, feature_names):
    print("\n=== Basic Statistics ===")
    df = X.copy()
    df["MedHouseVal"] = y
    print(df.describe().round(2).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Correlation heatmap
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes[0], linewidths=0.5, annot_kws={"size": 7})
    axes[0].set_title("Feature Correlation Heatmap")

    # Target distribution
    axes[1].hist(y, bins=50, color="steelblue", edgecolor="white")
    axes[1].set_xlabel("Median House Value ($100k)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Target Distribution")

    plt.tight_layout()
    plt.savefig("sklearn_eda.png", dpi=150)
    print("  Saved EDA plot → sklearn_eda.png")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Build pipelines
# ---------------------------------------------------------------------------

def build_pipelines() -> dict:
    return {
        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression()),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  GradientBoostingRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED
            )),
        ]),
    }


# ---------------------------------------------------------------------------
# 4. Train, cross-validate, and evaluate
# ---------------------------------------------------------------------------

def evaluate_models(pipelines: dict, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    results = []
    fitted = {}

    for name, pipe in pipelines.items():
        print(f"\nTraining {name} ...")
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        y_pred = pipe.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        r2   = r2_score(y_test, y_pred)

        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5,
                                scoring="r2", n_jobs=-1).mean()

        results.append({
            "Model": name,
            "RMSE ($100k)": round(rmse, 4),
            "MAE ($100k)":  round(mae, 4),
            "R² (test)":    round(r2, 4),
            "R² (5-fold CV)": round(cv_r2, 4),
        })
        print(f"  RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}  CV-R²={cv_r2:.4f}")

    return pd.DataFrame(results).set_index("Model"), fitted


# ---------------------------------------------------------------------------
# 5. Plot actual vs predicted for best model
# ---------------------------------------------------------------------------

def plot_best_model(fitted: dict, results_df: pd.DataFrame, X_test, y_test):
    best_name = results_df["R² (test)"].idxmax()
    best_pipe = fitted[best_name]
    y_pred = best_pipe.predict(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Actual vs Predicted scatter
    axes[0].scatter(y_test, y_pred, alpha=0.3, s=10, color="steelblue")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1)
    axes[0].set_xlabel("Actual Median House Value ($100k)")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title(f"Actual vs Predicted — {best_name}")

    # Residuals
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=60, color="coral", edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Residual Distribution — {best_name}")

    plt.tight_layout()
    plt.savefig("sklearn_results.png", dpi=150)
    print(f"\n  Best model: {best_name}  |  Saved plot → sklearn_results.png")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    X, y, feature_names = load_data()

    eda(X, y, feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    pipelines = build_pipelines()
    results_df, fitted = evaluate_models(pipelines, X_train, X_test, y_train, y_test)

    print("\n=== Model Comparison ===")
    print(results_df.to_string())

    plot_best_model(fitted, results_df, X_test, y_test)
