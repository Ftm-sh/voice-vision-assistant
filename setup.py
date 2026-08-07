from setuptools import setup, find_packages

setup(
    name="gesture_controller",
    version="2.0.0",
    description="کنترل دستی و صوتی با تشخیص هویت گوینده",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "opencv-python>=4.8",
        "mediapipe>=0.10",
        "numpy>=1.24",
        "pyautogui>=0.9",
        "pyttsx3>=2.90",
        "SpeechRecognition>=3.10",
        "Pillow>=10.0",
        "pycaw>=20181226",
        "comtypes>=1.2",
        "sounddevice>=0.4",
        "librosa>=0.10",
        "scikit-learn>=1.3",
    ],
    entry_points={
        "console_scripts": [
            "gesture-controller=gesture_controller.__main__:main",
        ],
    },
)
