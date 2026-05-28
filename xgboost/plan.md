# ML Playground — Housing Price Prediction Plan

## Objective
Build two demo programs that predict housing prices:
1. **XGBoost demo** using a sample of the Kaggle Housing Prices dataset
2. **scikit-learn demo** using the classic housing dataset (California or Boston)

---

## Project Structure

```
ml-playground/
├── plan.md
├── requirements.txt
├── data/
│   └── (downloaded or generated sample data)
├── xgboost_housing.py       # XGBoost demo with Kaggle-style data
└── sklearn_housing.py       # scikit-learn demo
```

---

## Phase 1 — Environment Setup

- Install dependencies: `xgboost`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`
- Create `requirements.txt`

---

## Phase 2 — XGBoost Housing Prices Demo (`xgboost_housing.py`)

**Goal:** Use XGBoost to predict housing sale prices on a sample of the Kaggle "House Prices" dataset.

### Steps
1. Load / generate a representative sample of the Kaggle housing dataset
   - If the Kaggle CSV is not available, generate a synthetic dataset with similar features
2. Exploratory Data Analysis (EDA)
   - Check shape, dtypes, missing values
3. Preprocessing
   - Impute missing values
   - Encode categorical features (LabelEncoder / OrdinalEncoder)
   - Select numeric + encoded features
4. Train / test split (80/20)
5. Train `XGBRegressor`
   - Tune key hyperparameters: `n_estimators`, `max_depth`, `learning_rate`
6. Evaluate
   - RMSE, MAE, R² score
7. Feature importance plot

---

## Phase 3 — scikit-learn Housing Prediction Demo (`sklearn_housing.py`)

**Goal:** Demonstrate a clean sklearn pipeline to predict housing prices.

### Steps
1. Load the **California Housing dataset** from `sklearn.datasets`
2. EDA — basic stats and correlation heatmap
3. Preprocessing via `sklearn.pipeline.Pipeline`
   - `StandardScaler` for numerical features
4. Train / test split (80/20)
5. Train and compare three models
   - `LinearRegression` (baseline)
   - `RandomForestRegressor`
   - `GradientBoostingRegressor`
6. Evaluate all models — RMSE, MAE, R²
7. Plot actual vs. predicted for best model

---

## Phase 4 — Documentation & Cleanup

- Add docstrings and inline comments to both scripts
- Update `README.md` with instructions to run each demo
- Record results and observations

---

## Success Criteria

| Demo | Metric | Target |
|------|--------|--------|
| XGBoost | R² on test set | ≥ 0.85 |
| scikit-learn (best model) | R² on test set | ≥ 0.80 |

---

## Dependencies (`requirements.txt`)

```
xgboost>=2.0
scikit-learn>=1.4
pandas>=2.0
numpy>=1.26
matplotlib>=3.8
seaborn>=0.13
```
