import sys
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

print("=" * 55)
print(" Construction Safety Monitor - Environment Check")
print("=" * 55)

failed = False


def check(label, function):
    global failed
    try:
        function()
        print(f"[OK] {label}")
    except Exception as e:
        print(f"[FAIL] {label}: {e}")
        failed = True


# 1. Python version
def check_python():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"Python 3.12 required, found {sys.version_info.major}.{sys.version_info.minor}"
        )


print(f"\n[Python] {sys.version.split()[0]}")
check("Python 3.12", check_python)


# 2. Qt DLL loading
def check_qt():
    from PySide6 import QtCore, QtWidgets, QtGui
    import shiboken6

    print(f"     PySide6: {QtCore.__version__} / shiboken6: {shiboken6.__version__}")


print("\n[Qt]")
check("PySide6 DLL loading", check_qt)


# 3. Required libraries & NumPy version
def check_numpy():
    import numpy as np

    print(f"     NumPy: {np.__version__}")
    if int(np.__version__.split(".")[0]) >= 2:
        raise RuntimeError("NumPy must be below 2.0 (e.g., numpy<2)")


print("\n[Libraries]")
check("NumPy compatibility (<2.0)", check_numpy)

packages = [
    ("OpenCV", "cv2"),
    ("Ultralytics", "ultralytics"),
]

for name, module in packages:
    check(name, lambda m=module: importlib.import_module(m))


# 4. Project files
print("\n[Project Files]")

required_files = [
    "main.py",
    "ui/main_window.py",
    "stream/stream.py",
    "models/helmet_v2-3.pt",
    "models/helmet_v3i.pt",
    "models/helmet_yolo26_pt.pt",
    "models/helmet_safety.pt",
]

for filename in required_files:
    path = ROOT / filename
    if path.is_file():
        print(f"[OK] {filename}")
    else:
        print(f"[FAIL] Missing: {filename}")
        failed = True


# 5. Final result
print("\n" + "=" * 55)

if failed:
    print("[FAILED] Environment check failed.")
    sys.exit(1)

print("[SUCCESS] All environment checks passed.")
print("=" * 55)