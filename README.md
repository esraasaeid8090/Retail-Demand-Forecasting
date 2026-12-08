# Retail Demand Forecasting & Sales Prediction System
Supervised Regression: توقع مبيعات محلات Rossmann.

> **أول مرة تفتح المشروع؟** ابدأ بـ [START_HERE.md](START_HERE.md): فيه التسطيب، وتشغيل الـ ML flow من الـ terminal، وجولة في MLflow من المتصفح.

## Member 1 – Data Collection & EDA ✅
- `notebooks/01_EDA.ipynb` (متنفّذ بالنتائج)
- `data_description.md`
- `reports/eda_report.md` + `reports/figures/` (18 رسم)
- `data/raw/` (train / store / test)

## تشغيل
```
pip install -r requirements.txt
jupyter notebook notebooks/01_EDA.ipynb
```
## للشخص اللي بعدي (Cleaning)
ابدأ من `data/raw/`، واقرأ `reports/eda_report.md` (قسم التوصيات). احفظ الناتج في `data/processed/`. استبعد `Customers`.


## Member 2 – Cleaning & Preprocessing ✅
- `notebooks/preprocessing.ipynb` | `src/data_processing.py` | `src/preprocessing.py`
- `models/preprocessor_linear.joblib`, `models/preprocessor_tree.joblib` (Pipelines جاهزة)
- `reports/preprocessing_report.md`

## Member 3 – Feature Engineering ✅
- `src/feature_engineering.py` (الـ pipeline) | `notebooks/03_Feature_Engineering.ipynb`
- `reports/feature_documentation.md` (شرح كل Feature + قرارات Leakage)
- الناتج: `data/processed/features_{train,val,test}.csv` (نفس تواريخ الـ splits)

تشغيل (من root المشروع):
```
python src/feature_engineering.py
```
## للأعضاء 4/5/6
- اقرأوا `reports/feature_documentation.md` الأول.
- درّبوا على `Open == 1` و `Sales > 0`، وقيّموا على نفس صفوف `features_val.csv` / `features_test.csv`.
- الـ Features فيها NaN متعمّدة (انظر التوثيق): استخدموا imputer أو HistGradientBoosting.

## ترتيب التشغيل من الصفر (من root المشروع)
```
pip install -r requirements.txt
python src/data_processing.py       # cleaning + time split   (Member 2)
python src/feature_engineering.py   # lags / rolling / ...    (Member 3)
python src/preprocessing.py         # fit & save pipelines    (Member 2)
```
## استخدام الداتا في الموديلات (Member 4/5)
```python
from src.preprocessing import get_data, build_preprocessor
Xtr, ytr, Xva, yva, Xte, yte = get_data("linear")   # أو "tree"
pre = build_preprocessor("linear")                    # fit على Train بس
```

## Member 4 – Linear & Polynomial Regression ✅
- `notebooks/04_Linear_Regression.ipynb` | `notebooks/05_Polynomial_Regression.ipynb` (متنفّذين بالنتائج)
- `src/linear_model.py` | `src/polynomial_model.py` | `src/model_utils.py` (metrics + MLflow + حفظ — مشترك للأعضاء 5/6)
- `models/linear_model.joblib`, `models/polynomial_model.joblib` (+ `_meta.json`: الإعدادات والمقاييس)
- `reports/model_results.md` (Model Results) + `reports/results/*.csv` + `reports/figures/models/`

| Model (Validation-selected) | Val RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Baseline (متوسط المحل × يوم الأسبوع) | 1,868 | 1,702 | 1,265 | 0.703 |
| Linear – Ridge α=1000, log-log | 1,293 | 1,052 | 711 | 0.887 |
| **Polynomial – degree 3, Ridge α=10,000** | **1,148** | **898** | **607** | **0.917** |

تشغيل (من root المشروع، بعد `src/feature_engineering.py`):
```
python src/linear_model.py        # ~2 دقيقة
python src/polynomial_model.py    # ~3 دقايق، محتاج ~3 GB RAM
python mlflow_ui.py               # عرض كل التجارب
```
استخدام الموديل المحفوظ:
```python
import joblib
from src.preprocessing import get_data
_, _, _, _, Xte, yte = get_data("linear")
model = joblib.load("models/polynomial_model.joblib")   # Pipeline كاملة: raw features -> Sales
pred = model.predict(Xte)                                # الأيام المقفولة (Open == 0) = 0
```

## للأعضاء 5/6 (MLflow والمقارنة)
- استخدموا `src/model_utils.py`: `load_splits()` و `evaluate()` (نفس المقاييس) و `log_run()` (نفس MLflow store والـ experiment `Retail-Demand-Forecasting`).
- ضيفوا أحسن موديل عندكم لجدول المقارنة: `mu.update_comparison({"model": "...", "config": "...", "member": 5, **val/test metrics})` → `reports/results/model_comparison.csv`.
- الموديلات الخطية بتقلل التوقع بحوالي 3% على Val/Test (المبيعات بتزيد مع الوقت والـ history features متأخرة شوية) — خدوا بالكم منها في الـ tree models.


## Member 5 – Ensemble Models & Gradient Boosting
- `src/ensemble_models.py`: Random Forest + HistGradientBoosting training, validation-based selection, MLflow logging, model saving, and shared comparison update.
- `notebooks/06_Ensemble_Models.ipynb`: step-by-step experiment notebook.
- Outputs: `models/ensemble_model.joblib`, `models/ensemble_model_meta.json`, `reports/results/ensemble_results.csv`.
- Adds the best Member 5 result to `reports/results/model_comparison.csv`.

**Implementation notes**
- Uses the same `get_data("tree")` time-based train/validation/test rows used by the other team members.
- Random Forest uses a reproducible 200,000-row sample for practical training time; HistGradientBoosting uses the full training split.
- HistGradientBoosting is the Gradient Boosting implementation selected here because it scales better on this large dataset and supports missing numeric values.
- Best model is selected using Validation RMSE only. Test metrics are reported, never used to tune/select.
- Every experiment is logged to the shared MLflow experiment `Retail-Demand-Forecasting`.

Run from the project root:
```bash
python src/ensemble_models.py
python mlflow_ui.py
```


## Member 6 – Evaluation, Visualization & Integration
- `src/evaluate.py` | `src/predict.py` | `notebooks/07_Model_Evaluation.ipynb` | `reports/evaluation_report.md`
- Figures: `reports/figures/evaluation/` | Tables: `reports/results/evaluation_summary.csv`, `reports/results/residuals_{val,test}_by_*.csv`
- `evaluate.py` بيحمّل كل الموديلات الموجودة في `models/` (linear / polynomial / ensemble)، بيقيّمها على **نفس الصفوف**، بيختار الأفضل على **Validation RMSE** بس، وبيحفظه في `models/best_model_meta.json` (بيشاور على ملف الموديل الفائز). مبيكرّرش كود الـ metrics (بيستخدم `src/model_utils.py`).

```
python src/evaluate.py                                  # مقارنة + Residual analysis + رسومات + best_model.joblib
python src/predict.py                                   # توقعات features_test.csv -> reports/results/predictions.csv
python src/predict.py --input data/processed/features_val.csv --output my_preds.csv
python mlflow_ui.py                                     # كل التجارب
```

## ترتيب التشغيل الكامل (من root المشروع)
```
pip install -r requirements.txt
python src/data_processing.py       # Member 2
python src/feature_engineering.py   # Member 3
python src/preprocessing.py         # Member 2
python src/linear_model.py          # Member 4
python src/polynomial_model.py      # Member 4
python src/ensemble_models.py       # Member 5  (لازم يتشغّل قبل evaluate عشان يظهر في المقارنة)
python src/evaluate.py              # Member 6
python src/predict.py               # Member 6
```

أو كله بأمر واحد (نفس الخطوات، متتبَّعة في MLflow — شوف القسم الجاي):
```
python run_pipeline.py
```

## MLflow – Tracking, Model Registry, Projects

كل حاجة في المشروع بتتسجّل في store واحد: `mlflow.db` (sqlite) والـ artifacts في `mlruns/`، experiment اسمه `Retail-Demand-Forecasting`.

### تشغيل الـ pipeline كله
```
python run_pipeline.py                          # كل الخطوات
python run_pipeline.py --steps linear,evaluate  # خطوات معينة بس
python run_pipeline.py --from ensemble          # من خطوة معينة للآخر
```
الخطوات بالترتيب: `data → features → preprocess → linear → polynomial → ensemble → evaluate → predict`.
كل خطوة بتشتغل في process لوحدها (عشان الذاكرة تتفضّى بين الموديلات التقيلة).

### عرض النتائج
```
python mlflow_ui.py              # بيفتح http://127.0.0.1:5000 في المتصفح  (--port 5001 لو 5000 مشغول)
```
بيفتح على جدول الـ runs على طول (وضع **Model training**). لو فتحت MLflow بنفسك ولقيته على وضع **GenAI** (Traces / No data)، دوس **Model training** فوق على الشمال. بيشغّل `mlflow ui` على `mlflow.db` بـ worker واحد (الافتراضي 4 workers وكل واحد بياخد ~750 MB)، وبيشتغل من أي فولدر وعلى أي جهاز (شوف القسم الجاي).

### إرسال المشروع لأي حد
```
python make_share_zip.py         # -> dist/Retail-Demand-Forecasting.zip
```
ابعت ملف الـ zip ده لأي حد (Drive / WhatsApp / Telegram …). جواه الكود والنوت بوكس والتقارير والداتا الخام والمتنضفة، والـ MLflow store كامل: كل الـ runs والرسومات والـ registered models (والـ champion). الملفات الكبيرة اللي الـ pipeline بيعملها تاني (`features_train.csv`, `features_val.csv`, `models/ensemble_model.joblib`) مش جواه، زي الـ zip الأصلي بتاع الفريق. `python make_share_zip.py --full` بيحطهم كمان (حجم أكبر بكتير).

اللي هيستلمه يعمل كده (Python 3.11 أو أحدث):
```
pip install -r requirements.txt
python mlflow_ui.py                                                     # يشوف كل التجارب والموديلات
python src/predict.py --model-uri models:/RetailDemandForecaster@champion   # يجرّب الـ champion على features_test.csv
python run_pipeline.py                                                  # (اختياري) يعيد كل حاجة من الأول
```
- MLflow بيحفظ مسارات كاملة (`D:/.../mlruns/...`) جوه `mlflow.db`. أول ما أي script من المشروع يشتغل في فولدر جديد (`mlflow_ui.py`, `run_pipeline.py`, `src/*.py`) بيغيّر المسارات دي للفولدر الجديد لوحده (`relocate_mlflow_store()` في `src/model_utils.py`)، فالـ artifacts والموديلات بتفتح عادي على أي جهاز. لو هتستخدم أوامر `mlflow` مباشرة (`mlflow models serve` / `mlflow run`) على جهاز جديد، شغّل `python mlflow_ui.py` مرة الأول.
- `requirements.txt` مثبّت `scikit-learn==1.8.0` و `mlflow==3.16.1` و `skops==0.16.0`: دي الـ versions اللي الموديلات والـ store اتعملوا بيها، ونسخة تانية ممكن متعرفش تفتحهم.

### إيه اللي بيتسجّل
| المكان في MLflow | المحتوى |
|---|---|
| Run أب `pipeline_<date>` | الخطوات اللي اتشغّلت، مدة كل خطوة (`step_seconds/*`)، مين الـ champion. كل الـ runs التانية nested تحته |
| Run لكل تجربة (linear / ridge / poly / RF / HGB …) | params (alpha, degree, n_estimators …)، metrics لـ train/val/test (MAE, MSE, RMSE, R², RMSPE)، الـ datasets (features_train/val/test)، tags: `member`, `model_family`, `stage` |
| أحسن run في كل عيلة (tag `best_model=true`) | الموديل نفسه (sklearn Pipeline كاملة + `src/`)، signature و input example، رسومات `diagnostics/` (predicted vs actual + residuals على Validation)، جدول النتائج CSV |
| Run `evaluation_model_comparison` (Member 6) | مقارنة كل الموديلات على نفس الصفوف (`<model>/val_RMSE` …)، الرسومات، جداول الـ residuals |
| Run `batch_inference` | الموديل اللي اتستخدم (version)، ملف الـ input، metrics، و `predictions.csv` |

### Model Registry
- أحسن موديل في كل عيلة بيتسجّل كـ version في الـ registered model **`RetailDemandForecaster`**، بـ alias باسم العيلة: `@linear`, `@polynomial`, `@ensemble`.
- `src/evaluate.py` بيختار الأحسن على **Validation RMSE بس** وبيحط عليه alias **`@champion`**.
- استخدام الـ champion:
```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/RetailDemandForecaster@champion")
pred = model.predict(X)     # X = أعمدة FEATURES_TREE أو FEATURES_LINEAR (شوف tag feature_set على الـ version)
```
```
python src/predict.py --model-uri models:/RetailDemandForecaster@champion
```

### Serving (REST API)
```
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
mlflow models serve -m "models:/RetailDemandForecaster@champion" --env-manager local -p 5001
```
وبعدين `POST http://127.0.0.1:5001/invocations` بـ JSON `{"dataframe_split": {"columns": [...], "data": [[...]]}}` (فيه مثال جاهز `serving_input_example.json` جوه artifacts الموديل).

### MLflow Project
ملف `MLproject` بيعرّف كل خطوة كـ entry point:
```
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
mlflow run . --env-manager local --experiment-name Retail-Demand-Forecasting                     # الـ pipeline كله
mlflow run . -e evaluate --env-manager local --experiment-name Retail-Demand-Forecasting         # خطوة واحدة
mlflow run . -e predict -P model_uri=models:/RetailDemandForecaster/1 --env-manager local --experiment-name Retail-Demand-Forecasting
```

### ملاحظات
- لو عايزين store مشترك للفريق: شغّلوا `mlflow server` وحطّوا `MLFLOW_TRACKING_URI` على عنوانه، والكود هيستخدمه بدل `mlflow.db`.
- الـ store القديم (اللي كانت مسارات الـ artifacts بتاعته على جهاز تاني) متشال في `mlflow_legacy_backup/`.
- لو المسار فيه حروف عربي وشغّلتوا scripts لوحدها من PowerShell، استخدموا `python -X utf8 ...` (الـ `run_pipeline.py` بيظبط ده لوحده).
- الذاكرة: OpenBLAS بيحجز buffer لكل thread (و numpy و scipy كل واحد معاه نسخة) ≈ 1.1 GB لكل process على جهاز 16 core، وده كان بيخلّي الـ polynomial (degree 3) يقع بـ `MemoryError` على لابتوب 16 GB. `run_pipeline.py` بيحط `OPENBLAS_NUM_THREADS=4` (نفس النتايج، ~0.35 GB بس). لو شغّلتوا `src/polynomial_model.py` لوحده على جهاز ذاكرته قليلة: `$env:OPENBLAS_NUM_THREADS = "4"` الأول.
