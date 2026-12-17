# بناء داشبورد Shubha في Power BI (على داتا IEEE-CIS الحقيقية)

الوقت المتوقع: 30 دقيقة. كل الأرقام جاية من ملفات CSV اللي بيطلّعها كود المشروع، مفيش رقم بيتكتب باليد.

## 0) الملفات
- `data\*.csv` (9 جداول، بتتولّد بأمر المشروع، شوف تحت)
- `Shubha-theme.json` (الألوان والخطوط)
- `measures.dax` (القياسات)

توليد الجداول من المشروع (بعد التدريب النهائي):
```
python -m shubha.ai.real_dashboard --report models\gbm_ieee_v3_final.report.json --analysis data\processed\real_analysis.json --out data\processed\real_dashboard.json --csv-dir powerbi\data
```

## 1) استيراد البيانات
1. Power BI Desktop > Get data > Text/CSV، اختار الـ9 ملفات واحد واحد (أو Folder).
2. في Power Query اتأكد إن "Use First Row as Headers" متفعّل وإن الأعمدة الرقمية Decimal Number.
3. Close & Apply. سمّي الجداول بنفس أسماء الملفات (kpis, models, threshold_curve, ...).
4. مفيش علاقات (relationships) مطلوبة: كل جدول بيتعرض لوحده.

## 2) الثيم
View > Themes > Browse for themes > `Shubha-theme.json`. (الأزرق للسلسلة الأساسية، الأحمر للاحتيال فقط.)

## 3) القياسات
Modeling > New measure، وانسخ كل قياس من `measures.dax`.

## 4) الصفحات (4 صفحات، Canvas 16:9)

### صفحة 1: Overview
- 4 كروت (Card) فوق: `Transactions`، `Fraud Cases`، `Fraud Rate` (تنسيق %)، `Columns Over 50 Percent Missing`.
- Column chart: المحور `fraud_by_day[day]`، القيمة `Fraud Rate` (عمودي رفيع، لون أزرق).
- Bar chart: `fraud_by_group[value]` مفلتر بـ `group = ProductCD`، القيمة `Fraud Rate (group)`، ترتيب تنازلي، Data labels مفعّلة.
- Column chart: `fraud_by_hour[hour]` والقيمة `fraud_by_hour[fraud_rate]` (Average).
- عنوان الصفحة: استخدم `Fraud Rate Subtitle` في Card.

### صفحة 2: Segments
- Slicer: `fraud_by_group[group]` (Dropdown).
- Bar chart: `fraud_by_group[value]` بالقيمة `Fraud Rate (group)`، مع خط مرجعي ثابت = `Fraud Rate` (Analytics pane > Constant line أو Average line).
- Bar chart: `amount_bands` (المحور: `from`، القيمة: `fraud_rate`).
- جدول `amount_quantiles` (q، legit، fraud).

### صفحة 3: Model
- Slicer: `models[slice]` (Tile، اختار test).
- Clustered bar: `models[model]` والقيمة `PR-AUC`.
- Scatter chart: X = `threshold_curve[recall]`، Y = `threshold_curve[precision]`، Legend = `slice`، Details = `threshold`. (منحنى precision/recall.)
- Slicers (Single select): `threshold_curve[slice]` و `threshold_curve[threshold]`.
- 6 كروت للـ threshold المختار: `Alerts at Threshold`، `True Alarms`، `False Alarms`، `Missed Fraud`، `Precision at Threshold`، `Recall at Threshold`.
  (ده بديل صفحة What-if، ومتطلب FR10.)

### صفحة 4: Data quality
- Bar chart: `missing_columns[column]` والقيمة `missing_share` (تنسيق %، ترتيب تنازلي).
- Card: `Columns Over 50 Percent Missing`، و`Average Missing (top 15)`.
- Text box: "Missing value مش بس فجوة، هو جزء من الإشارة (الـGBM بيتعامل معاه كفئة)".

## 5) اللمسات الأخيرة
- شيل الشبكة الزايدة، ثبّت الأحجام بمحاذاة، وسمّي الصفحات.
- File > Save as `Shubha-IEEE-CIS.pbix` (الملف ده مش بيتعمل له commit: بيانات مشتقة من داتا Kaggle).
- في العرض: افتح Overview، اضغط على "Device = mobile" أو منتج C لتوضيح التفاعل (cross-filter).

## ملاحظات صدق للعرض
- الاختبار (test) اتحسب أكتر من مرة: مكتوب في التقرير.
- الداتا من معالج دفع واحد وفترة واحدة؛ مش وعد لبنك تاني.
