"""Testy bez kamer i modelu:  python3 -m unittest discover -s tests -t .

Gdy brak OpenCV/NumPy (np. zwykły komputer deweloperski), podstawiane są atrapy – te testy
nie przetwarzają obrazu."""

import importlib.util
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
for _name in ("cv2", "numpy"):
    if importlib.util.find_spec(_name) is None:
        sys.modules[_name] = mock.MagicMock(name=_name)
