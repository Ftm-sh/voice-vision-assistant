
# gesture_controller — کنترل دستی و صوتی با تشخیص هویت گوینده

## ساختار پکیج

```
gesture_controller/
│
├── gesture_controller/          ← پکیج اصلی
│   ├── __main__.py              ← نقطه ورود (python -m gesture_controller)
│   │
│   ├── core/
│   │   ├── config.py            ← تمام ثابت‌ها و تنظیمات
│   │   ├── state.py             ← AppState مشترک بین ماژول‌ها
│   │   └── executor.py          ← CommandExecutor (dispatch دستورات)
│   │
│   ├── voice/
│   │   ├── commands.py          ← دیکشنری دستورات + تطبیق فازی FA/EN
│   │   ├── speaker_id.py        ← ثبت‌نام و تأیید هویت گوینده (MFCC)
│   │   ├── listener.py          ← VoiceListener با دروازه هویت
│   │   └── tts.py               ← SpeechWorker (TTS در thread جدا)
│   │
│   ├── hand/
│   │   ├── tracker.py           ← HandTracker (MediaPipe قدیم و جدید)
│   │   └── gestures.py          ← GestureController + hand_metrics
│   │
│   └── utils/
│       ├── volume.py            ← کنترل صدای ویندوز (pycaw)
│       └── hud.py               ← رسم اطلاعات روی فریم
│
└── scripts/
    └── enroll.py                ← ثبت‌نام مستقل پروفایل گوینده
```

---

## نصب

```bash
pip install -e .
```

یا نصب وابستگی‌ها به صورت دستی:

```bash
pip install opencv-python mediapipe numpy pyautogui pyttsx3 SpeechRecognition Pillow pycaw comtypes sounddevice librosa scikit-learn
```

---

## اجرا

### حالت ساده (بدون فیلتر گوینده)
```bash
python -m gesture_controller --lang fa --no-speaker-lock
```

### اجرا با ثبت‌نام اولیه (پیش‌فرض)
```bash
python -m gesture_controller --lang fa
```
برنامه ابتدا از شما می‌خواهد تمام عبارات را بگویید تا پروفایل صدایتان ثبت شود.

### اجرا با پروفایل ذخیره‌شده
```bash
# اول ثبت‌نام
python scripts/enroll.py --name teacher --count 5

# بعد اجرا
python -m gesture_controller --lang fa --speaker-profile teacher
```

### تنظیم حساسیت فیلتر گوینده
```bash
# سخت‌گیرانه‌تر (محیط خیلی شلوغ)
python -m gesture_controller --speaker-profile teacher --speaker-threshold 0.80

# آسان‌گیرانه‌تر (اگر خودتان هم رد می‌شوید)
python -m gesture_controller --speaker-profile teacher --speaker-threshold 0.60
```

---

## چگونگی کار فیلتر گوینده

```
میکروفون
    │
    ▼
┌─────────────────────────────┐
│  ضبط قطعه صوتی              │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  استخراج MFCC embedding     │  ← ویژگی‌های منحصربه‌فرد دستگاه صوتی
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  شباهت کسینوسی با پروفایل  │
│  ثبت‌شده گوینده              │
└──────────────┬──────────────┘
               │
        ┌──────┴──────┐
        │             │
    score ≥ 0.70   score < 0.70
        │             │
        ▼             ▼
  Google STT      نادیده گرفته
  تشخیص گفتار        می‌شود
        │
        ▼
   تطبیق دستور
```

---

## ژست‌های دستی

| ژست | عملکرد |
|-----|--------|
| 👍 شست بالا | سوئیچ به حالت صوتی |
| 👎 شست پایین | سوئیچ به حالت دستی |
| ☝️ پینچ | کنترل صدا |
| ☝️ اشاره (با M) | حرکت ماوس |
| ✌️ دو انگشت | اسکرین‌شات |
| 🖐 پنج انگشت | پلی/پاز |
| 🤙 شاکا | سکوت |
| ✊ مشت ۲ ثانیه | خروج |
| سوایپ ← → | اسلاید قبل/بعد |
| سوایپ ↑ ↓ | اسکرول |

## دستورات صوتی

**فارسی:** بعدی، قبلی، صدا بیشتر، صدا کمتر، عکس، پلی، سکوت، ماوس، خروج...

**انگلیسی:** next, back, louder, quieter, screenshot, play, mute, mouse, exit...

---

## کلیدهای میان‌بر

| کلید | عملکرد |
|------|--------|
| `H` | حالت دستی |
| `V` | حالت صوتی |
| `M` | فعال/غیرفعال ماوس |
| `S` | اسکرین‌شات |
| `L` | فعال/غیرفعال فیلتر گوینده |
| `ESC` | خروج |

---

## تنظیمات در `core/config.py`

