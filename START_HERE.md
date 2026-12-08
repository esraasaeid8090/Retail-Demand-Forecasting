# ابدأ من هنا – إزاي تشغّل المشروع وتتفرج على الـ ML flow

المشروع ده بيتوقع مبيعات محلات **Rossmann** لليوم الجاي. جربنا 4 أنواع موديلات (Baseline، Linear، Polynomial، Ensemble)، وكل تجربة اتسجلت في **MLflow**: الإعدادات، والنتايج، والرسومات، والموديلات نفسها. الملف ده بيشرحلك خطوة بخطوة تشغّله إزاي وتفهم اللي هتشوفه.

---

## 1) المطلوب على جهازك

- **Python 3.11 أو 3.12** (الأفضل 3.12). اتأكد إنه متسطب: `python --version`
- مساحة فاضية حوالي 2 GB.
- لو هتعيد تشغيل الـ pipeline كله: RAM فاضية حوالي 4 GB.

---

## 2) التجهيز (مرة واحدة بس)

**أ. فك الـ zip** في أي مكان تحبه.

**ب. افتح Terminal جوه فولدر المشروع:** افتح فولدر `Retail-Demand-Forecasting` في الـ File Explorer، اضغط على شريط العنوان اللي فوق، اكتب `powershell` واضغط Enter. هيفتحلك terminal في المكان الصح.
أو من أي terminal:
```
cd "المسار\Retail-Demand-Forecasting"
```

**ج. سطّب المكتبات** (بياخد كام دقيقة أول مرة):
```
pip install -r requirements.txt
```
> المكتبات متثبتة على versions معينة (`scikit-learn==1.8.0` و `mlflow==3.16.1`)، لأن دي اللي الموديلات اتحفظت بيها. لو عندك مشاريع تانية ومش عايز تغيّر نسخها، اعمل بيئة منفصلة الأول:
> `python -m venv .venv` وبعدين `.\.venv\Scripts\Activate.ps1`، وبعدها سطّب.

**د. (لو مسار الفولدر فيه حروف عربي)** اكتب ده مرة في كل terminal جديد:
```
$env:PYTHONUTF8 = "1"
```

---

## 3) افتح MLflow في المتصفح

```
python mlflow_ui.py
```
- بعد ثواني المتصفح هيفتح لوحده على `http://127.0.0.1:5000`، على جدول التجارب على طول.
- **سيب الـ terminal مفتوح** طول ما إنت شغال على MLflow. ولما تخلص اضغط `Ctrl+C` فيه.
- أول مرة هتشوف سطر زي `[mlflow] project folder moved: updated 68 stored paths`. ده طبيعي: البرنامج بيظبط المسارات على جهازك لوحده.
- لو ظهرلك إن البورت 5000 مستخدم: `python mlflow_ui.py --port 5001`

---

## 4) جولة في MLflow (من المتصفح)

### أول حاجة: لازم تكون على وضع **Model training**
فوق على الشمال فيه زرارين: **GenAI** و **Model training**. لازم يكون **Model training** هو المختار. لو لقيت الصفحة مكتوب فيها Traces و "No data"، يبقى إنت على GenAI: دوس **Model training**.

### القايمة اللي على الشمال
- **Runs**: كل التجارب اللي اتعملت (ده أهم مكان).
- **Models**: الموديلات اللي اتسجلت من التجربة دي.
- **Model registry**: سجل الموديلات الرسمي، وفيه مين الـ champion.

### صفحة Runs (جدول التجارب)
- كل سطر اسمه **run** = تشغيلة واحدة لتجربة (موديل بإعدادات معينة).
- هتلاقي run اسمه `pipeline_2026-12-08_0850`. ده التشغيلة الكاملة للمشروع، وكل التجارب **تحته**. اضغط علامة **+** اللي جنبه (أو زرار **Expand rows**) عشان تظهر الـ 48 تجربة:
  - `baseline_store_dow_mean`: موديل بسيط للمقارنة (متوسط المحل في نفس يوم الأسبوع).
  - `linear_*` و `ridge_loglog_a*`: موديلات Linear و Ridge (10 تجارب).
  - `poly_d1/d2/d3_*`: Polynomial بدرجات وقيم alpha مختلفة (32 تجربة).
  - `random_forest_*` و `hist_gradient_boosting_*`: موديلات الـ Ensemble.
  - `evaluation_model_comparison`: المقارنة النهائية بين أحسن موديل في كل نوع.
  - `batch_inference`: التوقعات اللي اتعملت بالموديل الفائز.
- **Columns**: تضيف أعمدة للجدول، زي `val_RMSE` و `test_RMSE` و `val_R2`.
- **Sort**: ترتب بيها، مثلًا حسب `val_RMSE` من الصغير للكبير، عشان تشوف الأحسن فوق.
- **مربع البحث** بيفلتر التجارب. أمثلة:
  ```
  tags.model_family = "polynomial"
  metrics.val_RMSE < 1000
  tags.best_model = "true"
  ```
- **المقارنة:** علّم على كذا run من المربعات اللي على الشمال ودوس **Compare**. هتشوف الإعدادات والنتايج جنب بعض، ورسومات بتقارن بينهم.
- أيقونة **الرسم البياني** اللي فوق الجدول بتعرض النتايج كرسومات بدل جدول.
- ⚠️ لما تعلّم على runs هيظهر زرار **Delete**. متدوسش عليه.

### لما تفتح run معين (اضغط على اسمه)
- **Overview**: معلومات التشغيلة، و **Parameters** (الإعدادات: alpha، degree، n_estimators …)، و **Metrics** (النتايج على train / val / test)، والـ datasets اللي اتدرب عليها، والـ tags (`member` = رقم العضو في الفريق، `model_family` = نوع الموديل).
- **Model metrics**: رسومات للنتايج.
- **Artifacts**: الملفات اللي اتحفظت مع التجربة:
  - في أحسن تجربة من كل نوع: الموديل نفسه، و `diagnostics/` فيها رسمة الـ predicted vs actual ورسمة الـ residuals.
  - في `evaluation_model_comparison`: رسومات المقارنة (`figures/`) وجدول النتايج النهائي.
  - في `batch_inference`: ملف التوقعات `predictions.csv`.

### Model registry
- افتح **Model registry**، وبعدين **RetailDemandForecaster**.
- فيه 3 versions، كل واحد هو أحسن موديل من نوعه:
  - **v1** = Linear (alias `@linear`)
  - **v2** = Polynomial (alias `@polynomial`)
  - **v3** = Random Forest (alias `@ensemble` و **`@champion`**)
- **`@champion`** = الموديل اللي كسب، واتختار أوتوماتيك على أساس أقل **val_RMSE** (Validation بس، الـ Test بيتعرض بس ومش بيتختار على أساسه).
- لو فتحت أي version هتلاقي نتايجه في الـ tags، ولينك للـ run اللي اتدرب فيه.

### النتايج باختصار
**RMSE** = متوسط حجم الغلط في توقع مبيعات المحل في اليوم (كل ما يقل يبقى أحسن). **R²** = الموديل فاهم قد إيه من التغيّر في المبيعات (كل ما يقرب من 1 يبقى أحسن).

| الموديل | Validation RMSE | Test RMSE | Test R² |
|---|---|---|---|
| Baseline | 1868 | 1702 | 0.703 |
| Linear (Ridge) | 1293 | 1052 | 0.887 |
| Polynomial (degree 3) | 1148 | 898 | 0.917 |
| **Random Forest (champion)** | **978** | **862** | **0.924** |

---

## 5) تشغيل الـ ML flow من الـ Terminal

لو MLflow مفتوح، افتح terminal **تاني** في فولدر المشروع (وكرر خطوة 2-د لو المسار فيه عربي).

**جرّب الموديل الفائز** (بيتوقع على `data/processed/features_test.csv`):
```
python src/predict.py --model-uri models:/RetailDemandForecaster@champion
```
التوقعات بتتحفظ في `reports/results/predictions.csv`، وبتظهر في MLflow كـ run جديد اسمه `batch_inference`.
تقدر تجرب version معين بدل الـ champion: `--model-uri models:/RetailDemandForecaster/1`

**اعمل الـ pipeline كله من الأول** (حوالي 8 دقايق):
```
python run_pipeline.py
```
الخطوات بالترتيب، وكل خطوة شغل عضو في الفريق:

| الخطوة | بتعمل إيه |
|---|---|
| `data` | تنضيف الداتا وتقسيمها حسب الوقت (train / validation / test) |
| `features` | عمل الـ features (lags، rolling، تواريخ …) |
| `preprocess` | تجهيز الـ preprocessing pipelines |
| `linear` | تجارب Linear و Ridge |
| `polynomial` | تجارب Polynomial |
| `ensemble` | Random Forest و HistGradientBoosting |
| `evaluate` | مقارنة الكل واختيار الـ champion |
| `predict` | توقعات بالـ champion |

- كل تشغيلة بتطلع في MLflow كـ run أب جديد (`pipeline_<التاريخ>`) وكل التجارب تحته، ومعاها مدة كل خطوة (`step_seconds/...`).
- خطوات معينة بس: `python run_pipeline.py --steps linear,evaluate`
- من خطوة معينة للآخر: `python run_pipeline.py --from ensemble`
- ملاحظة: الـ zip مفيهوش الملفات الكبيرة اللي الـ pipeline بيعملها تاني (`features_train.csv` و `features_val.csv` وموديل الـ Random Forest في `models/`). عشان كده، لو عايز تشغّل خطوات زي `evaluate` لوحدها، شغّل الـ pipeline كله مرة الأول.

**(متقدم) شغّل الموديل كـ API:**
```
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
mlflow models serve -m "models:/RetailDemandForecaster@champion" --env-manager local -p 5001
```
وبعدين ابعت `POST` لـ `http://127.0.0.1:5001/invocations`. فيه مثال جاهز للـ input في ملف `serving_input_example.json` جوه artifacts الموديل.

---

## 6) لو حاجة مشتغلتش

| المشكلة | الحل |
|---|---|
| `can't open file ... mlflow_ui.py` | إنت مش جوه فولدر المشروع: اعمل `cd` للفولدر الأول |
| `No module named mlflow` | `pip install -r requirements.txt` |
| الصفحة فيها Traces و "No data" | دوس **Model training** فوق على الشمال |
| البورت 5000 مستخدم | `python mlflow_ui.py --port 5001` |
| `UnicodeEncodeError` | `$env:PYTHONUTF8 = "1"` وبعدين شغّل الأمر تاني |
| `MemoryError` وإنت بتشغّل الـ pipeline | اقفل البرامج التقيلة وجرب تاني |
| مشكلة في تحميل الموديل أو `InconsistentVersionWarning` | نسخة scikit-learn مختلفة: `pip install -r requirements.txt` |

تفاصيل أكتر عن كل جزء في المشروع موجودة في `README.md`.
