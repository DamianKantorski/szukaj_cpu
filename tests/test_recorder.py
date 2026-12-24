import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from szukaj_cpu import recorder
from szukaj_cpu.recorder import Recorder


def fake_ffmpeg(cmd, **_):
    """Zamiast przepisywania MP4: kopia pliku wejściowego."""
    shutil.copyfile(cmd[cmd.index("-i") + 1], cmd[-1])
    return NS(returncode=0, stderr="")


class RecorderTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        p = mock.patch.object(recorder.subprocess, "run", fake_ffmpeg)
        p.start()
        self.addCleanup(p.stop)

    def cam(self, record=True, staging=True, name="wjazd"):
        d = self.dir / name
        (d / ".nagrywanie" if staging else d).mkdir(parents=True)
        return NS(name=name, record=record, record_dir=d, staging=d / ".nagrywanie", rec_proc=None)

    def rec(self, *cams, rec=True):
        return Recorder(NS(ffmpeg="ffmpeg", rec=rec, rec_days=14, rec_free=0), list(cams))

    @staticmethod
    def write(p, char, age=60):
        p.write_bytes(char * 100_000)
        t = time.time() - age
        os.utime(p, (t, t))

    # ── zmiana czasu na zimowy: ta sama godzina w nazwie dwa razy ──
    def test_powtorzona_nazwa_nie_zastepuje_nagrania(self):
        cam = self.cam()
        r = self.rec(cam)
        for char in (b"a", b"b"):
            self.write(cam.staging / "2027-10-31T02-15-00.mp4", char)
            r.finalize(cam)
        self.assertEqual({p.name: p.read_bytes()[:1] for p in cam.record_dir.glob("*.mp4")},
                         {"2027-10-31T02-15-00.mp4": b"a", "2027-10-31T02-15-01.mp4": b"b"})

    def test_domyka_starszy_plik_mimo_pozniejszej_nazwy(self):
        cam = self.cam()
        cam.rec_proc = NS(poll=lambda: None)
        self.write(cam.staging / "2027-10-31T02-45-00.mp4", b"a", age=60)     # czas letni, zamknięty
        self.write(cam.staging / "2027-10-31T02-00-00.mp4", b"b", age=10)     # czas zimowy, w trakcie zapisu
        self.rec(cam).finalize(cam)
        self.assertEqual([p.name for p in cam.record_dir.glob("*.mp4")], ["2027-10-31T02-45-00.mp4"])
        self.assertEqual([p.name for p in cam.staging.glob("*.mp4")], ["2027-10-31T02-00-00.mp4"])

    # ── retencja ──
    def old_file_left(self, cam, **kw):
        old, new = cam.record_dir / "2020-01-01T00-00-00.mp4", cam.record_dir / "2999-01-01T00-00-00.mp4"
        self.write(old, b"a")
        self.write(new, b"b")
        self.rec(cam, **kw).retention()
        self.assertTrue(new.exists())
        return old.exists()

    def test_retencja_kamery_nagrywanej(self):
        self.assertFalse(self.old_file_left(self.cam()))

    def test_retencja_po_wylaczeniu_nagrywania_kamery(self):
        self.assertFalse(self.old_file_left(self.cam(record=False)))

    def test_nie_rusza_katalogu_nagrywanego_tylko_przez_shinobi(self):
        self.assertTrue(self.old_file_left(self.cam(record=False, staging=False)))

    def test_nie_usuwa_przy_wylaczonej_sekcji_recording(self):
        self.assertTrue(self.old_file_left(self.cam(record=False), rec=False))


if __name__ == "__main__":
    unittest.main()
