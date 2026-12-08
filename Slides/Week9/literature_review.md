# סקירת ספרות - מחקר קודם (Interim, שבוע 9)

דרישת הקורס: לפחות 3 מאמרים מדעיים עדכניים ומצוטטים, בטבלה: כותרת/שנה, משימה, שיטות, דאטה, תוצאות, קשר לפרויקט שלנו. לפי משוב המרצה בשבוע 5: מאמרים מהשנתיים-שלוש האחרונות (2023 ואילך).

> **על מספרי הציטוטים:** נלקחו מ-OpenAlex בתאריך 2026-12-04. Google Scholar חוסם גישה אוטומטית (CAPTCHA), ולכן המספרים **לא** מ-Scholar, ובדרך כלל נמוכים ממנו (בעיקר למאמרים שמופיעים שם גם כ-arXiv וגם ככנס). לפני הצגה: לפתוח כל קישור ב-Google Scholar ולעדכן את העמודה. תוצאות ומגבלות של #1, #2, #7, #8 נבדקו מול הטקסט המלא ב-arXiv (2026-12-08). #6 לא אומת. #9: רק התקציר (דרך OpenAlex). #10: נקרא חלקית מהטקסט המלא. הציטוטים של #9 ו-#10 מ-OpenAlex ב-2026-12-08.

## הטבלה

| # | כותרת / שנה / קישור | משימה | שיטות | דאטה | מדדים | תוצאות עיקריות | מגבלות | קשר לפרויקט שלנו | ציטוטים (OpenAlex) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection**, 2023. [arXiv:2303.05499](https://arxiv.org/abs/2303.05499) | זיהוי אובייקטים פתוח-אוצר-מילים: איתור לפי שם מחלקה או תיאור טקסטואלי | גלאי DINO (Transformer) משולב באימון מקדים "grounded" שמחבר טקסט ותמונה | COCO (zero-shot), ODinW, RefCOCO/+/g | AP | 52.5 AP ב-COCO ב-zero-shot (בלי אימון על COCO); שיא zero-shot ב-ODinW עם ממוצע 26.1 AP | לפי המחברים: לא עושה סגמנטציה, ולפעמים מוציא זיהויי שווא | משמש אצלנו כמסמן אוטומטי: מציע מלבנים לתמונות אמיתיות ומאמת מלבנים בתמונות סינתטיות (`Code/autolabel.py`), וגם כבסיס zero-shot להשוואה מול המודלים המכווננים | 2,506 |
| 2 | **DETRs Beat YOLOs on Real-time Object Detection (RT-DETR)**, CVPR 2024. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069) | זיהוי אובייקטים בזמן אמת | גלאי Transformer מקצה לקצה ללא NMS; המהירות ניתנת לכוונון לפי מספר שכבות ה-decoder בלי אימון מחדש | COCO; אימון מקדים אופציונלי על Objects365 | AP, FPS | RT-DETR-R50: 53.1% AP ב-108 FPS; R101: 54.3% AP ב-74 FPS (T4); עם Objects365: 55.3% / 56.2% AP; עוקף את YOLO בגדלים הדומים | לפי המחברים: חלש יותר בחפצים קטנים מגלאים חזקים אחרים | אחד משלושת הגלאים בתוכנית שלנו (עם YOLO ו-Faster R-CNN), והנציג של מודלי ה-Transformer | 8,548 |
| 6 | **Generative AI-driven data augmentation for enhanced construction hazard detection**, Lee et al., Automation in Construction 177, 2025. [DOI](https://doi.org/10.1016/j.autcon.2025.106317) | גילוי פתחים לא מוגנים (סכנת נפילה) באתרי בנייה | אוגמנטציה עם Stable Diffusion: פרומפטים מובנים ויצירה מונחית-תמונה, ואימון YOLOv8n על אמיתי + סינתטי | תמונות אמיתיות של פתחים באתרי בנייה, ועד 150 תמונות סינתטיות | mAP@50 | mAP@50 עלה מ-51.6% (אמיתי בלבד) ל-92.5% עם 150 תמונות סינתטיות (**לא אומת מול המאמר**) | **לא אומת:** המאמר לא נקרא | הכי קרוב לדומיין שלנו: בטיחות במבנים, "פתח בלי כיסוי" דומה ל-`vent_no_cover`, ואותה משפחת גלאים (YOLO). מראה שסינתטי מ-diffusion עוזר מאוד כשיש מעט תמונות אמיתיות | 32 |
| 7 | **Gen2Det: Generate to Detect**, Suri et al., 2023. [arXiv:2312.04566](https://arxiv.org/abs/2312.04566) | יצירת דאטה סינתטי לזיהוי אובייקטים וסגמנטציה | יצירת תמונות שלמות (scene-centric) עם grounded inpainting בתוך תיבות של תמונות אמיתיות; סינון ברמת התמונה (ציון אסתטי) וברמת המופע (גלאי שאומן על אמיתי מוחק תיבות שלא זוהו); מתכון אימון שמתחשב בפגמי היצירה | LVIS, COCO, ותתי-קבוצות קטנות של COCO (low-data) | Box AP, Mask AP | Mask R-CNN ב-LVIS: +2.13 Box AP ו-+1.84 Mask AP; COCO low-data: +2.27 Box AP בממוצע; COCO מלא: +1.18 Box AP עם CenterNet2 (בתקציר כתוב 0.45). ערבוב בלי סינון פוגע בביצועים | אין סעיף מגבלות. לפי המחברים: מעל פי 2 דאטה סינתטי הביצועים יורדים | הכי קרוב לשיטה א' שלנו: inpaint בתוך תיבה ואז אימות עם גלאי (אצלנו Grounding DINO ב-`Code/autolabel.py`). תומך בכך שהסינון הכרחי ושהתועלת גדולה דווקא כשיש מעט נתונים | 18 |
| 8 | **Auto-Labeling Data for Object Detection**, Griffin et al. (Voxel51), 2025. [arXiv:2506.02359](https://arxiv.org/abs/2506.02359) | אימון גלאים בלי תוויות אנושיות: תיוג אוטומטי עם מודלי Vision-Language | תוויות מ-YOLO-World, YOLOE ו-Grounding DINO-T משמשות כ-ground truth לאימון YOLO11 (n עד x) ו-RT-DETR; בדיקת ספי confidence שונים | PASCAL VOC, COCO, LVIS, BDD | mAP50, F1 | VOC עם YOLO11n: mAP50 0.715 עם תוויות אוטומטיות (של YOLO-World) מול 0.756 עם תוויות אנושיות; עלות התיוג בכל ארבעת הדאטהסטים: $1.18 מול כ-$124K בשירות תיוג | אין סעיף מגבלות. לפי המחברים: חפצים קטנים או מוסתרים נשארים בלי סימון, והתוצאה רגישה להגדרות | מודד ישירות כמה מאבדים כשמחליפים תיוג ידני בתיוג zero-shot, וזה קרוב למה שאנחנו עושים עם Grounding DINO; גם משתמש ב-RT-DETR ו-YOLO כמו אצלנו | 3 |
| 9 | **Data Augmentation for Object Detection via Controllable Diffusion Models**, Fang et al., WACV 2024. [DOI](https://doi.org/10.1109/wacv57701.2024.00129) | הגדלת דאטה לזיהוי אובייקטים כשיש מעט תמונות | יצירה עם diffusion נשלט וסינון אחרי היצירה | COCO (5/10/30 תמונות למחלקה), PASCAL VOC | mAP | לפי התקציר: שיפור mAP של 18.0% / 15.6% / 15.9% ב-COCO עם 5/10/30 תמונות, ו-2.9% ב-VOC המלא | **לא נקרא:** רק התקציר | אותו רעיון כמו שלנו: יצירה, סינון, ומעט תמונות אמיתיות | 170 |
| 10 | **Domain shift-robust object detection with GenAI image editing**, Stein et al. (TNO), 2026. [arXiv:2609.02299](https://arxiv.org/abs/2609.02299) | זיהוי כלי רכב צבאיים מוסווים (15 מחלקות), כשבאימון אין הסוואה | עריכת תמונות עם Qwen Image Edit ו-FLUX, מול הסתרה בפסים שחורים (בלי AI) ומול אמיתי בלבד; גלאי MM Grounding DINO; 3 הרצות לכל מצב | 360 תמונות אמיתיות לאימון, 303 תמונות אמיתיות מוסוות לבדיקה | mAP@50-95 | אמיתי בלבד 56.8, פסים שחורים 62.6, עריכת Qwen 69.9 (עם 25% סינתטי). היחס 25% היה הטוב ביותר מבין 0%-100% | לפי הטקסט: תמונות הבדיקה המוסוות הן בעיקר מקרוב ומגובה הקרקע, ולא נמצאו תמונות לחלק מהמחלקות. סעיף המגבלות לא נקרא | הניסוי הכי דומה לשלנו: אמיתי בלבד מול שינוי בלי AI מול עריכה עם AI, ובדיקה על אמיתי | 0 |

## מה לקחנו מהמאמרים

| מאמר | מה למדנו | איך זה משפיע על הפרויקט | מצב |
|---|---|---|---|
| #7 Gen2Det | inpainting בתוך תיבה עם סינון של גלאי משפר זיהוי, ובלי סינון זה פוגע | שיטה א מציירת בתוך מלבן, ו-Grounding DINO מסנן תמונות שהאובייקט בהן לא נראה | יש קוד, עוד לא נוצרו תמונות |
| #1 Grounding DINO | אפשר לזהות לפי שם בלי אימון, אבל יש זיהויי שווא | משמש לסימון ולסינון, ולא כאמת בלי בדיקה. וגם כבסיס להשוואה בלי כיוונון | יש קוד לסימון, ההשוואה עוד לא נמדדה |
| #2 RT-DETR | גלאי Transformer חזק, אבל חלש יותר בחפצים קטנים | משווים אותו ל-YOLO ול-Faster R-CNN, ובודקים בנפרד חפצים קטנים בניתוח הטעויות | עוד לא |
| #8 Auto-Labeling | תיוג אוטומטי קרוב לתיוג ידני אבל פחות טוב, ומפספס חפצים קטנים או מוסתרים | את הסימונים של התמונות האמיתיות בודקים ומתקנים ידנית | בוצע |
| #9 Fang et al. | לפי התקציר: יצירה עם diffusion וסינון משפרים זיהוי, בעיקר כשיש מעט תמונות | תומך בשאלת המחקר ובשלב הסינון | להשלים אחרי קריאה |
| #10 TNO | עריכה עם AI ניצחה שינוי בלי AI; 25% סינתטי היה הטוב ביותר; כל מצב הורץ 3 פעמים | מצבים 1, 3 ו-5 שלנו דומים לניסוי שלהם. לשקול כמה הרצות לכל מצב, ולבדוק כמה סינתטי להוסיף | עוד לא הוחלט |
| #6 Lee et al. | **לא אומת** (המאמר לא נקרא) | להשלים אחרי קריאה | - |

## המלצה לשקף

**#2 RT-DETR (גלאי ה-Transformer שלנו), #1 Grounding DINO (סימון אוטומטי), #9 Fang et al. (הרעיון שלנו, ומצוטט), #10 TNO (הניסוי הכי דומה).** את #9 מציגים רק אחרי שמישהו קרא את המאמר; עד אז במקומו #7 Gen2Det. #6 רק אחרי קריאה ואימות. #8 מתאים כאזכור בשורה אחת.

## טקסט לשקפים

### Slide 1: Related Work

| Paper | Task, data | Main result | Limitation |
|---|---|---|---|
| RT-DETR (2024) | Real-time detection, COCO | 53.1 AP at 108 FPS | Weaker on small objects |
| Grounding DINO (2023) | Detection from text, COCO | 52.5 AP without training on COCO | False positives |
| Fang et al. (2024) | Diffusion data for few-shot detection, COCO | +18.0% mAP with 5 images per class | (fill after reading) |
| TNO (2026) | AI image editing, 360 real vehicle photos | mAP 56.8 real only, 62.6 no AI, 69.9 AI | Mostly close-up test photos |

### Slide 2: What we learned, what we do

| We learned | We do |
|---|---|
| Transformer detectors struggle with small objects | Compare RT-DETR with YOLO and Faster R-CNN, check small objects |
| Text-based detectors make mistakes | Use Grounding DINO to label and filter, and verify it |
| Generated images help when real data is scarce | Generate images and filter bad ones |
| AI editing can beat simple augmentation | Compare real only, classical augmentation and AI |

**We found no paper that tests this on shelter equipment and look-alikes.**

**בעל פה:** "המאמרים הראו שתמונות AI יכולות לעזור כשיש מעט תמונות אמיתיות, ואנחנו בודקים אם זה נכון גם במקלטים."

**לפני הצגה:** שקף 2 הוא התוכנית (עוד לא נוצרו תמונות ו-RT-DETR לא רץ), ושורת Fang נשענת על התקציר בלבד.

## הערות והסתייגויות

- הוצאו בגלל שנת הפרסום (המספרים בטבלה נשמרו כמו שהיו): #3 Is synthetic data ready for image recognition (2022, וגם עוסק בסיווג), #4 DALL-E for Detection (2022), #5 Nath et al., ציוד מגן באתרי בנייה (2020, YOLOv3).
- לפני הצגה: לעדכן את עמודת הציטוטים מ-Google Scholar. ל-#7 ול-#8 יש מעט ציטוטים (18 ו-3 לפי OpenAlex).
- #6: אתר Elsevier חוסם גישה אוטומטית, ולכן המשימה, השיטה, הדאטה והתוצאות לא אומתו.
- #7 ו-#8 הם preprints ב-arXiv (לא נמצא פרסום בכנס).
- הכנס של #1 לא אומת, ולכן מופיעה רק שנת arXiv. RT-DETR (CVPR 2024) אומת דרך OpenAlex.
- אפשר לאזכר בשורה את מאמר בדיקת מטפי הכיבוי (ETASR 2024, 19 ציטוטים): YOLOv5/v7/v8 ו-RT-DETR על 7,633 תמונות, 87.2% mAP@0.5 עם YOLOv8n.
- ב-#10 היחס הטוב היה 25% סינתטי. ה-PRD מניח 1,000 תמונות סינתטיות לכל שיטה (עוד לא אושר), ולכן כדאי להחליט על הכמות לפני היצירה.
- לא נמצא מאמר שעושה בדיוק את מה שאנחנו עושים: ציוד מיגון במקלט, כולל אובייקטים דומים שקל להתבלבל ביניהם (look-alikes).
