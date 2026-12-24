import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from szukaj_cpu.gallery import Gallery


def row(i):
    return {"kamera": "wjazd", "poczatek": f"2026-12-24 10:{i // 60 % 60:02d}:{i % 60:02d}",
            "koniec": "2026-12-24 11:00:00", "obiekty": "person", "miniatura": "m.jpg", "klip": "", "pelna": ""}


class GalleryTest(unittest.TestCase):
    def test_zapis_z_kilku_watkow(self):
        """Pętla główna (add) i wątek klipów (render) piszą te same pliki tymczasowe."""
        with tempfile.TemporaryDirectory() as td:
            g = Gallery(NS(galeria=Path(td), port=0, http_user="", http_password="", odswiezanie=0, retencja=5))
            errors = []

            def run(fn):
                for i in range(150):
                    try:
                        fn(i)
                    except Exception as e:
                        errors.append(repr(e))

            threads = [threading.Thread(target=run, args=(fn,))
                       for fn in (lambda i: g.add(row(i)), lambda i: g.render(), lambda i: g.render())]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(g.csv.read_text(encoding="utf-8").splitlines()), 151)
            self.assertIn("(150)", (g.dir / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
