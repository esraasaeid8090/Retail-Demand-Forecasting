# Data Description – Rossmann Store Sales

**المصدر:** Kaggle – Rossmann Store Sales (نسخة train/store/test).
**Target:** `Sales` (مبيعات المحل في اليوم) — Regression Problem.

## الملفات
| File | Rows | Cols | الوصف |
|---|---|---|---|
| `data/raw/train.csv` | 1,017,209 | 9 | مبيعات يومية تاريخية (2013-01-01 → 2015-07-31) |
| `data/raw/store.csv` | 1,115 | 10 | خصائص المحلات |
| `data/raw/test.csv` | 41,088 | 8 | 6 أسابيع للتنبؤ (2015-08-01 → 2015-09-17) بدون Sales |

> ملحوظة: `test.csv` مفيهوش المبيعات الحقيقية، فالتقييم بيتم بتقسيم زمني من `train.csv`.

## الأعمدة
| Column | Type | الوصف | ملاحظات |
|---|---|---|---|
| Store | int | رقم المحل | 1115 محل |
| DayOfWeek | int | 1=Mon … 7=Sun | |
| Date | datetime | التاريخ | |
| **Sales** | int | **المبيعات (Target)** | 0 لما المحل مقفول |
| Customers | int | عدد العملاء | ⚠️ **Leakage** – مش موجود في test |
| Open | 0/1 | المحل مفتوح؟ | 17% من الأيام مقفولة |
| Promo | 0/1 | عرض ترويجي في اليوم | |
| StateHoliday | str | 0 / a (رسمية) / b (Easter) / c (Christmas) | |
| SchoolHoliday | 0/1 | إجازة مدرسية | |
| StoreType | str | a / b / c / d | |
| Assortment | str | a (basic) / b (extra) / c (extended) | |
| CompetitionDistance | float | المسافة لأقرب منافس (متر) | 3 Missing |
| CompetitionOpenSinceMonth/Year | float | تاريخ فتح المنافس | ~32% Missing |
| Promo2 | 0/1 | المحل مشترك في عرض مستمر | |
| Promo2SinceWeek/Year | float | بداية Promo2 | Missing لما Promo2=0 |
| PromoInterval | str | شهور تجديد Promo2 | Missing لما Promo2=0 |

## Target & Features
- **Target:** `Sales`
- **Features مقترحة:** Store, DayOfWeek, Promo, StateHoliday, SchoolHoliday, StoreType, Assortment, CompetitionDistance, Competition open date, Promo2 info + Date features (Year/Month/Day/WeekOfYear) + Lags + Rolling stats.
- **مستبعد:** `Customers` (Leakage)، و`Open` يُستخدم للفلترة (Open=0 ⇒ Sales=0).

## جودة البيانات (من الـ EDA)
- `train.csv`: بدون Missing وبدون Duplicates (Store+Date).
- 54 صف `Open=1` و `Sales=0` ← مشبوهة، تتراجع في Cleaning.
- `store.csv` Missing: CompetitionDistance (3)، CompetitionOpenSince* (354)، Promo2Since*/PromoInterval (544 – طبيعي لأن Promo2=0).
- `test.csv`: 11 قيمة `Open` ناقصة.
