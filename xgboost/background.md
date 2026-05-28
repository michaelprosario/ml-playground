# Predicting House Prices with XGBoost: A Beginner's Guide

> **Target audience:** You've heard of scikit-learn, maybe trained a linear regression or decision tree, and you're ready to level up to one of the most powerful algorithms in practical machine learning — XGBoost.

---

## What Are We Building?

This program predicts **house sale prices** using a set of features like square footage, overall quality, number of garage spaces, and more. It uses a real Kaggle dataset (the classic *House Prices* competition) or, if that file isn't available, it generates a realistic synthetic dataset automatically.

By the end of reading this post you'll understand:
1. How the data is loaded and prepared
2. What XGBoost is and why it's different from a simple decision tree
3. How the model is trained and evaluated
4. How to interpret the results

---

## Step 1 — Loading the Data

```python
def load_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        return df.sample(n=min(5000, len(df)), random_state=SEED)
    ...
```

The program first checks whether the Kaggle `train.csv` file exists in a `data/` folder. If it does, it loads up to 5,000 rows (enough to train quickly without needing a GPU). If it doesn't exist, it builds a synthetic dataset with the same kinds of columns — things like `OverallQual`, `GrLivArea` (above-ground living area in square feet), and `GarageCars`.

Setting `random_state=SEED` (where `SEED = 42`) means every run picks the same random rows, so your results are **reproducible**.

---

## Step 2 — Preprocessing: Getting Data Ready for the Model

Raw data is messy. This step has three jobs:

### 2a. Log-Transform the Target

```python
y = np.log1p(df["price"])
```

House prices range from $50,000 to $800,000+. That wide range can confuse models. Taking the **logarithm** squishes the scale so the model doesn't over-focus on expensive outlier houses. `log1p` means "log(1 + value)", which safely handles zero.

> **Scikit-learn analogy:** This is similar to using `StandardScaler` on your features — we're just doing it manually on the target column.

### 2b. Encode Categorical Columns

```python
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X[cat_cols] = enc.fit_transform(X[cat_cols].astype(str))
```

Machine learning models only understand numbers. Columns like `Neighborhood` ("NAmes", "CollgCr", etc.) need to be converted to integers. `OrdinalEncoder` from scikit-learn does exactly that — it assigns each unique string a number (0, 1, 2, ...).

The `handle_unknown="use_encoded_value"` part means: if the model ever sees a neighborhood it hasn't seen before, assign it `-1` instead of crashing.

### 2c. Impute Missing Values

```python
imp = SimpleImputer(strategy="median")
X[num_cols] = imp.fit_transform(X[num_cols])
```

Real datasets have missing values (a cell left blank in the spreadsheet). `SimpleImputer` fills them in with the **median** of that column — a robust choice that isn't skewed by extreme values the way a mean would be.

---

## Step 3 — Splitting the Data

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
```

This is a scikit-learn classic. We hold back **20% of the data** as a test set that the model never sees during training. This gives us an honest picture of how the model performs on new, unseen houses.

---

## Step 4 — Training with XGBoost

### What is XGBoost?

If a decision tree is like one expert giving a single opinion, XGBoost is like a **panel of 500 experts** where each new expert focuses specifically on correcting the mistakes made by all previous experts. This technique is called **gradient boosting**.

```
Round 1:  Simple tree makes a rough prediction
Round 2:  New tree learns from Round 1's errors
Round 3:  New tree learns from Round 1+2's errors
  ...
Round 500: Final prediction = sum of all 500 trees
```

Each tree is deliberately kept shallow (`max_depth=5`) so no single tree overfits.

### Key Hyperparameters Explained

```python
model = xgb.XGBRegressor(
    n_estimators=500,       # number of trees to build
    max_depth=5,            # how deep each tree can grow
    learning_rate=0.05,     # how much each tree contributes (smaller = more conservative)
    subsample=0.8,          # each tree only sees 80% of training rows (reduces overfitting)
    colsample_bytree=0.8,   # each tree only sees 80% of features (reduces overfitting)
    early_stopping_rounds=20,  # stop if no improvement for 20 rounds
)
```

| Parameter | Scikit-learn Equivalent | What It Does |
|---|---|---|
| `n_estimators` | Same in `RandomForestRegressor` | Number of trees |
| `max_depth` | Same in `DecisionTreeRegressor` | Limits tree complexity |
| `learning_rate` | `learning_rate` in `GradientBoostingRegressor` | Shrinks each tree's contribution |
| `early_stopping_rounds` | No direct equivalent | Stops training early if the model stops improving — saves time and prevents overfitting |

### Early Stopping

```python
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
)
```

By passing the test set as `eval_set`, XGBoost monitors test error *during* training. If performance doesn't improve for 20 consecutive rounds, training stops automatically. This is a powerful built-in safeguard against overfitting.

---

## Step 5 — Evaluating the Model

```python
rmse = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(y_pred)))
mae  = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))
r2   = r2_score(y_test, y_pred)
```

Notice `np.expm1()` — that's the **inverse of log1p**. We reverse the log transform before measuring error so the metrics are in real dollars, not log-dollars.

| Metric | What It Means | Good Value |
|---|---|---|
| **RMSE** (Root Mean Squared Error) | Average error in dollars, penalizing large mistakes more heavily | Lower is better |
| **MAE** (Mean Absolute Error) | Average absolute error in dollars | Lower is better |
| **R²** (R-squared) | Fraction of price variation explained by the model (1.0 = perfect) | Closer to 1.0 is better |

A well-tuned XGBoost model on this dataset typically achieves an **R² above 0.85**, meaning the model explains more than 85% of the variation in house prices.

---

## Step 6 — Visualizing Results

The program produces two plots saved to `xgboost_results.png`:

### Feature Importance Bar Chart
Shows which features the model relied on most. `OverallQual` (overall quality rating) and `GrLivArea` (living area square footage) usually dominate — they're the strongest predictors of price.

### Actual vs. Predicted Scatter Plot
Each dot is one house in the test set. The red dashed line is the "perfect prediction" line. Points close to this line mean the model's predictions are accurate. A tight cluster around the diagonal confirms the model is working well.

---

## Putting It All Together

Here's the big picture of the entire pipeline:

```
Raw CSV
  └─► load_data()         — load or generate housing data
        └─► preprocess()  — encode categories, impute missing values, log-transform prices
              └─► train_test_split()  — 80% train / 20% test
                    └─► XGBRegressor.fit()  — train 500 boosted trees
                          └─► evaluate  — RMSE, MAE, R²
                                └─► plot_results()  — feature importance + actual vs predicted
```

---

## Why XGBoost Instead of scikit-learn's `GradientBoostingRegressor`?

Scikit-learn has its own gradient boosting implementation. XGBoost offers several advantages:

- **Speed:** XGBoost uses parallelism and cache-aware computing — it's often 10x faster
- **Early stopping:** Built-in, easy to configure
- **Regularization:** `subsample` and `colsample_bytree` are easy knobs to tune overfitting
- **Competitions:** XGBoost (and its cousin LightGBM) has won more Kaggle competitions than any other algorithm

That said, the scikit-learn API is nearly identical — both use `.fit()`, `.predict()`, and the same preprocessing tools. Everything you know from scikit-learn transfers directly.

---

## Try It Yourself

1. Clone the repo and navigate to the `xgboost/` folder
2. Install dependencies: `pip install -r requirements.txt`
3. Run the script: `python xgboost_housing.py`
4. Inspect the output metrics and the saved `xgboost_results.png`

Then experiment:
- Change `n_estimators` to 100 — does R² drop?
- Change `max_depth` to 10 — does training overfit?
- Add `learning_rate=0.3` — does training become unstable?

Hands-on experimentation is the fastest way to build intuition for these hyperparameters.

---

## Summary

| Concept | What You Learned |
|---|---|
| Log-transform | Stabilizes wide-range targets like prices |
| `OrdinalEncoder` | Converts text categories to integers |
| `SimpleImputer` | Fills in missing values with median |
| `train_test_split` | Honest evaluation on unseen data |
| Gradient Boosting | Many shallow trees, each fixing the last one's errors |
| Early stopping | Prevents overfitting, saves training time |
| RMSE / MAE / R² | Three complementary ways to measure regression quality |

XGBoost might look intimidating at first, but as you can see, the sklearn-style API keeps it approachable. Master the preprocessing pipeline and the key hyperparameters, and you'll have one of the most effective tools in data science at your fingertips.
