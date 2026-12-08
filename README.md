# Retail Demand Forecasting & Sales Prediction System

A machine learning system that predicts **next-day sales for each Rossmann store**, using sales history up to the previous day plus information known in advance (promotions, holidays and store characteristics). It supports inventory, staffing and promotion planning.

## Dataset
[Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) (Kaggle). Target: `Sales`.

| File | Rows | Description |
|---|---|---|
| `data/raw/train.csv` | 1,017,209 | Daily sales, 2013-01-01 to 2015-07-31 |
| `data/raw/store.csv` | 1,115 | Store characteristics |
| `data/raw/test.csv` | 41,088 | Kaggle test period (no sales values) |

## Workflow
EDA → Cleaning → Feature Engineering → Preprocessing → Modeling → Evaluation → Prediction

Data is split chronologically: training up to 2014-10-22, validation up to 2015-03-12, and testing up to 2015-07-31.

## Tech Stack
Python, pandas, NumPy, SciPy, Matplotlib, Seaborn, scikit-learn, MLflow, joblib, Jupyter

## Getting Started
Run all commands from the project root.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install scikit-learn==1.8.0  # version used to save the models

python src/data_processing.py      # cleaning and time-based split
python src/feature_engineering.py  # feature creation
python src/preprocessing.py        # preprocessing pipelines
python src/linear_model.py         # linear / ridge regression
python src/polynomial_model.py     # polynomial regression (about 3 GB RAM)
python src/ensemble_models.py      # random forest and gradient boosting
python src/evaluate.py             # model comparison and selection
python src/predict.py              # predictions
```

To view experiments:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

> The Random Forest model file and processed feature files are not stored in the repository because of their size. Run the steps above in order to generate them.

## Results

| Model | Validation RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Baseline (store × weekday mean) | 1,868 | 1,702 | 1,265 | 0.703 |
| Linear Regression (Ridge) | 1,293 | 1,052 | 711 | 0.887 |
| Polynomial Regression (degree 3) | 1,148 | 898 | 607 | 0.917 |
| **Random Forest** | **978** | **862** | **581** | **0.924** |

The best model is selected by validation RMSE. Metrics cover open days with sales; closed days are predicted as zero.

## Project Structure
```
data/        raw and processed data
notebooks/   analysis and experiments
src/         pipeline source code
models/      saved models and metadata
reports/     reports, figures and results
```

## Team Contributions

| Member | Role | Responsibilities |
|---|---|---|
| 1 | Data Collection & EDA | Data understanding, quality checks, time series, promotion and holiday analysis, visualizations |
| 2 | Cleaning & Preprocessing | Missing values, encoding, scaling, time-based split |
| 3 | Feature Engineering | Date, store, lag and rolling features, leakage prevention |
| 4 | Linear & Polynomial Regression | Regression models, tuning, MLflow tracking |
| 5 | Ensemble Models | Random Forest, gradient boosting, hyperparameter experiments |
| 6 | Evaluation & Integration | Model comparison, residual analysis, reporting, prediction script |

## Limitations
- Forecasts one day ahead only.
- Errors are higher on public holidays and on the days before them.
- Random Forest is trained on a 200,000-row sample.
