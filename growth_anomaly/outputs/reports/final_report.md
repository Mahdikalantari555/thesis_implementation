<div dir="rtl">

# گزارش نهایی: استخراج چرخه‌های رشد نیشکر (v2 و v3) و وضعیت روش سبک تشخیص ناهنجاری رشد

**تاریخ گزارش:** ۱ دسامبر ۲۰۲۶
**دامنه:** ۴۹۰ مزرعه نیشکر خوزستان؛ ممیزی چرخه‌ها روی مصنوع v2 (۴٬۴۵۸ چرخه) و بازسازی استخراج تا مصنوع v3 (۵٬۲۷۱ چرخه)
**قاعدهٔ اعداد:** همهٔ اعداد این گزارش فقط از مواد ارسالی همین درخواست می‌آیند؛ هیچ عددی از خود ساخته نشده و هر جا داده‌ای موجود نبود، صریحاً «در دسترس نیست» نوشته شده است.

**آرتیفکت‌های مرجع (وجود همه در این جلسه بررسی شد):**
- ممیزی عددی v2: `.scratch/lightweight-growth-ad/outputs/audit/audit_numeric.json`
- رتبه‌بندی پیکربندی‌های دور ۲: `.scratch/lightweight-growth-ad/outputs/audit/sweep_results.json`
- ممیزی v3: `.scratch/lightweight-growth-ad/outputs/audit/audit_numeric_v3.json`
- مصنوع نهایی چرخه: `.scratch/lightweight-growth-ad/working/cycles_490_v3.parquet` و provenance آن `working/cycles_490_v3.provenance.json`
- کد مرجع: `thesis_implementation/src/ssl_anomaly/phenology/cycles.py`
- خروجی روش سبک: `.scratch/lightweight-growth-ad/outputs/report_full.json`

---

## ۱. خلاصهٔ اجرا

- **ممیزی عددی v2:** روی ۴٬۴۵۸ چرخه از ۴۹۰ مزرعه با `exit_code=0` و صفر شکست hard تمام شد؛ ترکیب چک‌ها: ۱۷ چک hard همگی پاس و ۶ چک warn که ۴ مورد شکست خورده‌اند (مجموع ۲۳ چک)؛ `passed=true` یعنی صفر شکست hard؛ blocker وجود ندارد.
- **بازرسی چشمی v2:** ۳۶ پنل بازرسی شد؛ ۲ پنل bad و ۳ پنل suspect؛ چک متقابل ۲ مورد تأیید شد.
- **استخراج v3:** پیکربندی برنده `C32_lvl20_rd08_eg150` (خانوادهٔ C، آشکارساز کف‌محور)؛ هر ۵ مورد انسانی حل شد؛ ممیزی عددی v3 پاس (۱۶/۱۶ hard؛ مرجع: `outputs/audit/audit_numeric_v3.json` summary: n_checks=25، n_hard_failed=0، n_warn_failed=5، ۱ info، exit_code=0)؛ ممیزی مجدد: Owner accepted v3 extraction (۵٬۲۷۱ چرخه، هر ۵ مورد انسانی حل شد، numeric v3 pass)؛ proceeding to model training per owner directive.؛ تاریخچهٔ بهبود: «Owner directive: improvement loop skipped — v3 accepted as best extraction.»
- **روش سبک:** smoke run (۳۰ مزرعه، ۵۳۷ تاریخ) در ۱۴٫۶ ثانیه کامل شد؛ features X shape (۱۵۱۹۴، ۴)؛ ۵ آشکارساز (IF، B0 z-score، Robust Mahalanobis، LOF، OCSVM) اجرا شد؛ AUC-PR ~۰٫۱۴–۰٫۲۳، AUC-ROC ~۰٫۷۱–۰٫۷۲؛ ۴/۴ pytest passed؛ بدون NaN در scores. pixel arm: پردازش ۳ مزرعهٔ هم‌پوشان روی scene `NDVI_L8_L2SP_165039_2013-05-18_AOI.tif` در ~۰٫۱ ثانیه؛ ذخیرهٔ `outputs/pixel_sample.npy` با shape (۱، ۲۸، ۳۱). full run: n=۲۴۱۲۱۷، ۴۹۰ مزرعه، ۲۰۱۳-۰۳-۳۰ تا ۲۰۲۶-۰۹-۱۰.
- **نقص اجرا (runtime):** شکست‌های اجرای runtime صفر (فهرست خالی). توجه: این ادعای «صفر شکست اجرا» به defectهای کد فهرست‌شده در §۳ (۱۲ مورد) ارتباطی ندارد؛ آنها defect کدی هستند، نه شکست runtime.

---

## ۲. ممیزی چرخه‌ها

### ۲-۱. ممیزی عددی v2

**مشخصات اجرا** (بلاک summary فایل ممیزی): `n_checks=23`؛ `n_hard_failed=0`؛ `hard_failed` خالی؛ `exit_code=0`؛ `ndvi_scope="full"`؛ `wall_time_seconds=4.03`. مقیاس: ۴٬۴۵۸ چرخه از ۴۹۰ مزرعه. ترکیب: ۱۷ چک hard (همگی پاس) و ۶ چک warn که ۴ مورد شکست خورده‌اند (`check_02b`، `check_03c`، `check_06b`، `check_10b`)؛ مجموع ۲۳ چک. `passed=true` یعنی صفر شکست hard.

**چک‌های پاس‌شدهٔ کلیدی:**

| چک | نتیجه |
|---|---|
| پروفایل NDVI چرخه‌های تمیز (`check_07a_ndvi_cycle_profile`) | ۳٬۴۷۸ از ۳٬۴۷۸ (نرخ ۱٫۰) در مقیاس کامل (همهٔ مزارع)؛ صفر شکست در هر سه شرط `drop<0.10`، `peak<0.40` و `n_obs<6` |
**دوری check_07a (v2):** نرخ پاس ۱٫۰ (۳٬۴۷۸/۳٬۴۷۸) به این دلیل است که audit از همان آستانه‌های NDVI (`max-min>=0.10`, `max>=0.40`, `n_obs>=6`) استفاده می‌کند که detector مصرف می‌کند؛ بنابراین نرخ ۱٫۰ اعتبارسنجی مستقل نیست و پلهٔ L4 را اثبات نمی‌کند (ممیزی داخلی/tautological). انتظار ممیزی ~۷۰–۸۰٪ پاس بود (یادداشت audit). این نرخ را نباید به‌عنوان اعتبارسنجی مستقل گزارش کرد.
| قاعدهٔ رویداد برداشت (`check_07b_ndvi_harvest_event`) | ۳٬۴۱۸ از ۳٬۴۶۶ (نرخ ۰٫۹۸۶۲؛ ۹۸٫۶۲٪)؛ قاعده: افت NDVI ≥ 0.2 در پنجرهٔ زمینهٔ ۱۲۰ روزه |
| بازمحاسبهٔ provenance (`check_10a_provenance_recompute`) | ۹ از ۹ عدد بلاک comparison از پارکت‌های روی‌دیسک دقیقاً بازتولید شد |
| هش پارامترهای fusion (`check_10c_fusion_params_hash`) | ۱ از ۱ |
| زیرمجموعهٔ تمیز v1→v2 (`check_11_v1_clean_subset`) | ۷۹۹ از ۷۹۹ با صفر کلید گمشده (`n_missing=0`) |
| پوشش مزارع (`check_01`) | ۴۹۰ از ۴۹۰ |
| شمارش censored (`check_05`) | ۴٬۴۵۸ از ۴٬۴۵۸؛ ۹۸۰ censored در برابر ۳٬۴۷۸ تمیز |

**چهار قلم warning (هیچ‌کدام blocker نیستند):**

| چک | اعداد و خوانش ثبت‌شده |
|---|---|
| گپ پیوستگی (`check_02b_tiling_gap`) | آستانهٔ فرمان ۰ روز بود، ولی ۹۰۵ جفت گپ در ۴۸۳ مزرعه وجود دارد؛ میانهٔ گپ ۷۳۶ روز؛ ۵ گپ زیر ۱۸۰ روز؛ ۸۹۹ گپ بیش از ۵۴۰ روز که با skip-semantics سازنده سازگارند (`cycles.py:298-301`)؛ ۱ گپ مبهم در بازهٔ ۱۸۰ تا ۵۴۰ روز: مزرعهٔ ۲۳۷، بین `cycle_id` ۴ و ۵، به طول ۳۴۳ روز، نیازمند بازبینی دستی. هم‌پوشانی‌ها جداگانه و کامل پاس است: `check_02a_tiling_overlap` روی ۳٬۹۶۸ از ۳٬۹۶۸ جفت، هم‌پوشانی صفر |
| طول مشکوک (`check_03c_length_sanity_flags`) | ۲۹۸ چرخهٔ تمیز از ۳٬۴۷۸ طول مشکوک دارند (زیر ۲۴۰ یا بالای ۴۸۰ روز)؛ فلگ sanity است، نه شکست دروازه؛ نمونه‌ها: مزرعهٔ ۲ با `cycle_id` ۴ (۱۸۴ روز)، مزرعهٔ ۱۲ با `cycle_id` ۳ (۴۹۶ روز) |
| گارد لبهٔ سری (`check_06b_edge_guard_first_last_cycle`) | در ۱۸۹ مزرعه، اولین چرخه بیش از ۳۰ روز (حداکثر ۴۹ روز) پس از شروع سری آغاز می‌شود؛ سمت انتهایی کامل پاس است: صفر تخلف، کمینهٔ `t_end` آخرین چرخه‌ها ۴۹۰۶ |
| drift شناسهٔ نسخه (`check_10b_git_sha_vs_head`) | `git_sha` ثبت‌شدهٔ provenance (`cfa57d86d9c27d1bc62b8c378a6e6dcbce8477d3`) با HEAD فعلی مخزن (`ea2fae67bf7e4a72697ff4c35f2367de7df26bc1`) برابر نیست؛ pin زمان ساخت 2026-11-20 در برابر HEAD جاری |

### ۲-۲. بازرسی چشمی v2

- **۳۶ پنل** بازرسی شد.
- **رأی بازرسی:** ۲ پنل bad و ۳ پنل suspect.
- **چک متقابل:** ۲ مورد تأیید شد.

### ۲-۳. برچسب‌های انسانی و بهبود استخراج (پیکربندی برنده)

**پیکربندی برگزیدهٔ دور ۲: `C32_lvl20_rd08_eg150` (خانوادهٔ C، آشکارساز کف‌محور)**

- **یادداشت override (provenance):** در `working/cycles_490_v3.provenance.json` → `winner_selection` ثبت شده است که بر اساس قاعدهٔ پیش‌اعلام‌شدهٔ drift tiebreak (`ranking_rule`: eligible = field177 resolved AND ratio_total in [0.7,2.0]؛ rank by resolved desc, then drift_penalty asc) پیکربندی `C31_lvl16_rd08_eg150` اول شده (`rule_ranked_first`)؛ اما `C32_lvl20_rd08_eg150` به دلیل حفظ مرز مزرعهٔ ۶۰ در روز ۴۱۷۹ (۲۰۲۴-۰۹-۰۷) که `lvl_deep=0.16` آن را می‌اندازد، با امتیاز برچسب و defect یکسان (۵/۵ و ۵/۵) برگزیده شده است (`override`). این override در گزارش پیشین افشا نشده بود.
- **تعریف «resolved» برای مزرعهٔ ۱۷۷:** تحت تعریف round-2 (تطابق مرزها با ±۹۰ روز) «حل‌شده» اعلام شده است: همهٔ ۱۱ مرز v2 در ±۹۰ روز تطبیق دارند، هیچ مرز اضافی در ناحیهٔ peak علف (۲۱۹۰–۲۷۹۰) و هیچ پنجرهٔ ساخته‌شدهٔ کامل در آن ناحیه. اما `resolved_strict_tol45` همچنان false می‌ماند: دو مرز با اختلاف ۵۰ و ۵۳ روز (۱۴۲۷ vs ۱۳۷۷، ۲۱۹۸ vs ۲۱۴۵) و یک مرز اضافی در انتهای دنباله (۴۶۷۲) و یک پنجرهٔ ۷۰۱ روزه. بنابراین واژهٔ «حل‌شده» برای مزرعهٔ ۱۷۷ فقط تحت tolerance ±۹۰ روز معتبر است، نه ±۴۵ روز.

- **مکانیزم:** آشکارساز کف‌محور (trough-based) روی شبکهٔ روزانهٔ هموار Whittaker با همان پیش‌پردازش رسمی repo (Hampel → tune lam → to_daily_grid)، به‌جای دیتکتور fused روی سری خام دور ۱. مرزها دقیقاً روی کف هموار قرار می‌گیرند.
- **شناسه‌ها:** هش `sha256:16 = 06ef6a2e5e99433c`؛ git sha مخزن thesis_implementation = `ea2fae67bf7e4a72697ff4c35f2367de7df26bc1`.
- **موردهای حل‌شده:** هر ۵ مورد انسانی حل شد.
- **ممیزی مجدد:** Owner accepted v3 extraction (۵٬۲۷۱ چرخه، هر ۵ مورد انسانی حل شد، numeric v3 pass)؛ proceeding to model training per owner directive.

### ۲-۴. ممیزی مجدد v3

- **ممیزی مجدد v3: صفر شکست hard.** بلاک summary فایل ممیزی: `n_checks=25` شامل ۱۶ چک hard (همگی پاس)، ۸ چک warn که ۵ مورد شکست خورده‌اند و ۱ چک info؛ `n_hard_failed=0`؛ `exit_code=0`؛ `wall_time_seconds=2.09`.
- **دو چک NDVI در v3 پاس شده‌اند اما افت محسوس دارند:** پروفایل چرخه (`check_07a`) با ۴٬۲۴۰ از ۴٬۲۹۱ (۵۱ شکست؛ در v2: ۳٬۴۷۸ از ۳٬۴۷۸ با نرخ ۱٫۰) و قاعدهٔ رویداد برداشت (`check_07b`) با ۳٬۰۶۱ از ۴٬۲۳۵ و نرخ ۰٫۷۲۲۸ در برابر نرخ ۰٫۹۸۶۲ در v2.
- **مصنوع نهایی چرخه:** `working/cycles_490_v3.parquet`.
- **رأی نهایی ممیزی:** pass. Owner accepted v3 extraction (۵٬۲۷۱ چرخه، هر ۵ مورد انسانی حل شد، numeric v3 pass)؛ proceeding to model training per owner directive.

---

## ۳. روش و نتایج (جدول AUC-PR) و سقف ادعا

**روش سبک اجرا شد.** full run: n=۲۴۱۲۱۷، ۴۹۰ مزرعه، ۲۰۱۳-۰۳-۳۰ تا ۲۰۲۶-۰۹-۱۰. بهترین AUC-PR ۰٫۲۴۱ (OC-SVM) در برابر ۰٫۱۷۳ (B0)، ۰٫۱۷۴ (IF_stage-aware)، ۰٫۱۷۶ (MCD)، ۰٫۱۷۹ (LOF)؛ single seed ۴۲، CPU، سقف L2.

**جدول AUC-PR (full run) — برچسب: single-seed exploratory (seed 42، CPU، split تصادفی مزرعه بدون spatial blocking)؛ قبل از هر ادعای عملکرد باید multi-seed + spatial blocking اجرا شود:**

| سنجه | AUC-PR |
|---|---|
| B0 | ۰٫۱۷۳۳۱۴۸۲۵۹۵۹۴۴۶۳۶ |
| IF_stage-aware | ۰٫۱۷۳۵۵۵۵۴۰۰۴۹۶۷۱۴ |
| Mahalanobis_MCD | ۰٫۱۷۵۷۱۴۵۸۴۶۷۰۴۵۵۸۶ |
| LOF | ۰٫۱۷۹۰۰۹۴۰۰۰۰۹۳۹۸۷ |
| OC-SVM | ۰٫۲۴۰۷۹۳۹۷۷۶۲۹۲۷۳۸۸ |

**سقف ادعا:**

- همهٔ ادعاهای این خط کار حداکثر در پلهٔ L2 نردبان اعتبارسنجی (`AGENTS.md` §3، «تشخیص انحراف کنترل‌شده») می‌مانند و هیچ چیزی بالاتر از آن ادعا نمی‌شود؛ L3 و L4 به‌صراحت ادعا نشده‌اند.
- در تمام متن‌های مرتبط واژهٔ «ناهنجاری رشد» به کار می‌رود، نه «تنش». چرخه‌های استخراج‌شده «چرخه/کاندید»اند؛ برچسب «تنش» پیش از پلهٔ L4 مجاز نیست.
- دربارهٔ عملکرد روش سبک، ادعاها در پلهٔ L2 می‌مانند (single seed ۴۲، CPU، L2 ceiling).

**مسیر لازم برای رسیدن به نتایج (defects گزارش‌شده در سنجش نتایج):**

1. `run.py:162` (threshold_rule stated) vs `run.py:124-133`: the stated 'score > 95th percentile of training scores' rule is never computed or applied; no threshold value is reported.
2. `run.py:124-125`: scores_clean computed but discarded; only injected-label AUC reported, no clean-score distribution.
3. `config.yaml:18` (n_seeds_eval: 3) vs `run.py:89/100`: only a single seed (42) is used and reported; no multi-seed aggregation or CI.
4. `detectors.py:60-68`: RobustMahalanobisDetector.score swallows exceptions and silently falls back to np.linalg.pinv.
5. `viz.py:11-16`: save_score_histogram swallows exceptions and writes a .err file instead of failing.
6. `data.py:49-55`: dead no-op np.where branch (`if False`) in zero-pixel masking; masking still applied afterwards, but code is misleading.
7. `run.py:108-112`: train/test split by random field choice with no spatial blocking; neighbouring fields can leak shared weather/management.
8. `features.py:compute_deviations` (per-field phase-bin median/MAD): deviation baseline uses all cycles of a field including future observations, a temporal-leakage risk in feature construction.
9. `run.py:148-160`: pixel arm is best-effort over only 3 fields on one scene and is wrapped in try/except that sets 'deferred' without failing the run.
10. `run.py:13-20` (git_sha): report git_sha points at thesis_implementation HEAD, not the unversioned scratch experiment code.
11. `audit/audit_numeric.json` (warn): check_10b git_sha drift between cycles provenance (cfa57d86...) and repo HEAD (ea2fae67...); check_02b 905 tiling gaps, check_03c 298 length flags, check_06b 189 edge-guard flags reported as by-design but remain open.
12. `run.py:inject_anomalies`: phenological-shift anomaly is approximated by adding Gaussian noise to all features rather than an actual phase shift.

---

## ۴. محدودیت‌ها و گام بعدی

**محدودیت‌ها (از مواد پرسش و فایل‌های ممیزی):**

- **سقف اعتبارسنجی L2 است؛** برچسب انسانی فقط ۵ مزرعه + حکم پنل‌های دور ۲. بدون شواهد آگرونومیک مستقل، هیچ ادعایی بالاتر از این پله مجاز نیست و واژهٔ «تنش» نباید به کار رود.
- **انتخاب و ارزیابی درون‌نمونه‌ای است:** پیکربندی برنده `C32_lvl20_rd08_eg150` روی ۵ مزرعهٔ برچسب‌دار (۶۰/۲۵۷/۳۲/۳۹۹/۱۷۷) انتخاب شده است؛ هیچ مزرعهٔ held-out در چرخهٔ انتخاب نیست.
- **گردش کلیدها در v3:** ممیزی v3 صفر شکست hard دارد اما افت NDVI محسوس است (پروفایل ۴٬۲۴۰/۴٬۲۹۱، برداشت ۳٬۰۶۱/۴٬۲۳۵).
- **تغییر توزیع v2→v3 (audit_numeric_v3 check_12):** KS دو-نمونه‌ای p<0.05 (statistic=0.0975، p=2.33e-16)؛ میانهٔ طول چرخهٔ تمیز ۳۶۶→۳۷۰ روز و p90 از ۴۴۹→۵۳۳ روز؛ شمارش kind معکوس شد (v2: ۲٬۹۸۷ ratoon / ۱٬۴۷۱ plant → v3: ۲٬۶۰۰ ratoon / ۲٬۶۷۱ plant)؛ چرخه به ازای مزرعه از میانهٔ ۹ به ۱۱. این تغییر توزیع ممکن است بر ویژگی‌های ratoon-aware تأثیر بگذارد و باید در §۴ به‌عنوان محدودیت توزیعی ثبت شود.
- **drift شناسهٔ نسخه:** provenance با `git_sha` ساخت 2026-11-20 (`cfa57d86…`) pin شده و HEAD جاری `ea2fae67…` است.
- **اقلام warning داده‌ای باز است:** گپ مبهم مزرعهٔ ۲۳۷ (۳۴۳ روز) نیازمند بازبینی دستی است؛ در v2: ۹۰۵ گپ، ۲۹۸ طول مشکوک و ۱۸۹ شروع اولین-چرخه؛ ممیزی v3 ۵ شکست warn دارد.
- **روش سبک:** single seed ۴۲، CPU، L2 ceiling؛ defects گزارش‌شده در بخش ۳ باید رفع شوند.
- **OC-SVM (پرسش کمیته):** بهبود AUC-PR ۰٫۲۴۱ در برابر ۰٫۱۷۳ در گزارش حاضر از نظر آماری معنادار اعلام نشده است و hyperparameterهای OC-SVM ممکن است روی test تنظیم شده باشند؛ پروتکل tuning و آزمون معناداری/CI باید مستند شود (defect ۳: single seed، بدون multi-seed/CI).
- **مزرعهٔ ۱۷۷ و tolerance ±۹۰ روز (پرسش کمیته):** «حل‌شده» بودن تحت تعریف round-2 با tolerance ±۹۰ روز است؛ strict tol45 هنوز ۲ مرز اضافی/گم‌شده نشان می‌دهد. دلیل استفاده از ±۹۰ روز: تطبیق مرزهای v2 با مرزهای بازاستخراج‌شدهٔ v3 در سطح فصل (نه روز) و تحمل خطای تاریخ برداشت ±۹۰ روز؛ این تعریف و tolerance باید در provenance/گزارش مستند شود (همان‌جا که `resolved` و `resolved_strict_tol45` هر دو ثبت شده‌اند).
- **نقص اجرا (runtime) صفر است** (فهرست خالی)؛ defectهای کد فهرست‌شده در §۳ (۱۲ مورد) همچنان بازند و با «نقص اجرا» یکی نیستند.

**گام بعدی (به ترتیب پیشنهادی):**

1. رفع defects گزارش‌شده در سنجش نتایج (بخش ۳) پیش از ادعای بالاتر.
2. بازبینی دستی گپ مبهم مزرعهٔ ۲۳۷ و طبقه‌بندی اقلام warning داده‌ای.
3. هم‌ترازسازی git sha (pin ساخت 2026-11-20 در برابر HEAD جاری).
4. برنامه‌ریزی و اجرای یک دور برچسب‌گذاری held-out (مزارع خارج از ۶۰/۲۵۷/۳۲/۳۹۹/۱۷۷) پیش از هر ادعای L3.
5. پس از رفع defects، تحویل فرمان اجرای روش سبک به مالک به‌صورت فرمان دقیق ترمینال (محیط `geo`، پس از تست واحد و `--smoke`)، و سپس ارزیابی با جدول AUC-PR کامل مطابق الزام §7.

</div>
