# دليل مشروع Hieroglyph OCR

## تعريف المشروع

**Hieroglyph OCR** نظام Computer Vision لاكتشاف الرموز الهيروغليفية المصرية والتعرف على أكواد Gardiner. يستقبل صورة أو مسحاً ضوئياً، يحدد مواقع الرموز، يقص كل رمز، يمرره إلى نموذج التعرف، ثم ينتج صورة مشروحة وبيانات JSON وحزمة ZIP.

المشروع يتعرف على مجموعة الرموز والأكواد التي تدعمها النماذج المنشورة. لا يقدم ترجمة لغوية للنص المصري القديم.

## مسار البيانات

```text
Input image
    ↓
YOLO detector
    ↓
Spatial ordering
    ↓
Crop and padding
    ↓
TrOCR recognizer
    ↓
Annotated image + JSON metadata + ZIP export
```

تنقسم الشيفرة إلى طبقات منفصلة:

- `config.py`: إعدادات المستودع والفئات والنماذج.
- `models.py`: تحميل النماذج عند الحاجة.
- `processing.py`: عمليات الصور القابلة للاختبار.
- `pipeline.py`: تنسيق الكشف والقص والتعرف والتصدير.
- `ui.py`: واجهة Gradio.
- `app.py`: نقطة تشغيل التطبيق.

الأوزان الكبيرة محفوظة في مستودع Hugging Face منفصل حتى يبقى مستودع GitHub صغيراً وقابلاً للإصدار.

## التجربة المباشرة

- [Live Demo على Hugging Face Spaces](https://huggingface.co/spaces/Bin-Amer/hieroglyph-ocr-demo)
- [Model Repository](https://huggingface.co/Bin-Amer/hieroglyph-ocr-models)

## التشغيل المحلي

```bash
git clone https://github.com/abdulwahabamernew-art/hieroglyph-ocr.git
cd hieroglyph-ocr
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate       # Windows
pip install -e ".[dev]"
python app.py
```

في أول تشغيل، يحاول التطبيق تحميل النماذج من Hugging Face. استخدم `HF_TOKEN` فقط عند الحاجة إلى مستودع خاص، ولا تضع الرمز داخل Git.

## النتائج المعلنة

| المكوّن | النتيجة المنشورة |
|---|---:|
| YOLO mAP@50 | 78.21% |
| TrOCR على الصناديق المطابقة | 92.12% |
| MobileNetV3 Top-3 | 92.64% |
| End-to-end على الفئات المعروفة | 64.70% |

تفاصيل التقسيم والمنهجية موجودة في [Model Card](https://huggingface.co/Bin-Amer/hieroglyph-ocr-models). تختلف جودة النتيجة مع الصور النادرة أو التي تختلف عن بيانات التدريب.

## مخرجات التطبيق

ينتج المسار عادةً:

- صورة أصلية مع مربعات ونتائج التعرف.
- قصاصات منفصلة لكل رمز.
- ملف JSON للنتائج والبيانات الوصفية.
- ملف ZIP لتسهيل المشاركة والمراجعة.

## الاختبارات والجودة

تشمل الاختبارات الحالية عمليات المعالجة الأساسية. شغّلها من جذر المستودع:

```bash
ruff check .
pytest -q
```

يتم فحص المشروع تلقائياً عبر GitHub Actions، كما توجد Workflow لمزامنة مكونات النماذج مع Hugging Face.

## القيود والاستخدام المسؤول

- التعرف محدود بالفئات والأكواد التي تدعمها النماذج.
- الصور ذات الإضاءة الضعيفة أو التداخل أو الرموز النادرة قد تنتج نتائج منخفضة الثقة.
- النتائج تحتاج مراجعة Egyptologist قبل استخدامها في بحث أو أرشفة علمية.
- ترخيص النماذج والبيانات والصور قد يختلف عن ترخيص الكود.

## الملفات المهمة

- [`README.md`](../README.md): التشغيل والوصف العام.
- [`architecture.md`](architecture.md): المعمارية البرمجية.
- [`CITATION.cff`](../CITATION.cff): بيانات الاقتباس.
- [`SECURITY.md`](../SECURITY.md): الإبلاغ عن المشكلات الأمنية.
- [`CONTRIBUTING.md`](../CONTRIBUTING.md): إرشادات المساهمة.

## الترخيص

كود المستودع منشور تحت ترخيص MIT. راجع شروط مستودع النماذج ومصادر البيانات قبل إعادة التوزيع.
