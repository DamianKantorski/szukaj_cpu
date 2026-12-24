import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from szukaj_cpu import events

DETS = [(0, 0, 10, 10, 0.9, "person")]


class EventsTest(unittest.TestCase):
    def setUp(self):
        self.cfg = NS(gap=10.0, min_hits=1, sh_repeat=-1, ntfy="", hk_obj=None, clips=False, full=False)
        self.cam = NS(name="wjazd", event=None, zone=None, crop=None)
        self.gallery = mock.Mock()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.gallery.dir = Path(td.name)
        for target in ("draw", "cv2"):
            p = mock.patch.object(events, target)
            p.start()
            self.addCleanup(p.stop)

    def frame(self, t):
        """Kolejność jak w pętli głównej: najpierw zamknięcie starego zdarzenia, potem analiza."""
        events.close_expired(self.cfg, self.cam, t, self.gallery, None)
        events.on_detections(self.cfg, self.cam, t, None, DETS)

    def test_wykrycie_tuz_po_event_gap_nie_gubi_zdarzenia(self):
        self.frame(1000.0)
        self.frame(1010.2)
        self.assertEqual(self.gallery.add.call_count, 1)
        self.assertEqual(self.cam.event["start"], 1010.2)

    def test_wykrycie_w_event_gap_przedluza_zdarzenie(self):
        self.frame(1000.0)
        self.frame(1009.0)
        self.gallery.add.assert_not_called()
        self.assertEqual((self.cam.event["start"], self.cam.event["hits"]), (1000.0, 2))

    def test_blad_zapisu_nie_przerywa_petli(self):
        self.gallery.add.side_effect = OSError("brak miejsca")
        self.frame(1000.0)
        with self.assertLogs("szukaj_cpu", "ERROR"):
            self.frame(1010.2)
        self.assertEqual(self.cam.event["start"], 1010.2)


if __name__ == "__main__":
    unittest.main()
