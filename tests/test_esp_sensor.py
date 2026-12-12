"""test_esp_sensor.py - Unit & Headless Integration Tests for ESP32-C3 + GY-9960 Bridge."""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_ROOT_DIR, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import esp_sensor  # noqa: E402
from esp_sensor import ESPGestureBridge, find_esp_port, parse_esp_line  # noqa: E402


class TestParseEspLine(unittest.TestCase):
    """Unit tests for deterministic ESP32-C3 serial token parsing."""

    def test_valid_evt_and_status_tokens(self) -> None:
        self.assertEqual(parse_esp_line("EVT:SWIPE_RIGHT\n"), ("EVT", "SWIPE_RIGHT"))
        self.assertEqual(parse_esp_line("  EVT:SWIPE_UP\r\n"), ("EVT", "SWIPE_UP"))
        self.assertEqual(parse_esp_line("EVT:WAVE"), ("EVT", "WAVE"))
        self.assertEqual(parse_esp_line("STATUS:READY\n"), ("STATUS", "READY"))
        self.assertEqual(parse_esp_line("STATUS:PONG\r\n"), ("STATUS", "PONG"))

    def test_ignores_debug_empty_and_malformed_lines(self) -> None:
        self.assertIsNone(parse_esp_line(""))
        self.assertIsNone(parse_esp_line("   \r\n"))
        self.assertIsNone(parse_esp_line("[DBG] U=10 D=12 L=8 R=9 | ud=-9 lr=-5"))
        self.assertIsNone(parse_esp_line("Scanning I2C (SDA=GPIO6, SCL=GPIO7)..."))
        self.assertIsNone(parse_esp_line("EVT:"))
        self.assertIsNone(parse_esp_line("STATUS:   "))
        self.assertIsNone(parse_esp_line("OTHER:FOO"))

    def test_find_esp_port_overrides(self) -> None:
        self.assertEqual(find_esp_port("/dev/ttyACM9"), "/dev/ttyACM9")
        old_env = os.environ.get("OR_ESP_PORT")
        try:
            os.environ["OR_ESP_PORT"] = "/dev/ttyUSB4"
            self.assertEqual(find_esp_port(), "/dev/ttyUSB4")
        finally:
            if old_env is None:
                os.environ.pop("OR_ESP_PORT", None)
            else:
                os.environ["OR_ESP_PORT"] = old_env


class TestESPGestureBridge(unittest.TestCase):
    """Unit tests for ESPGestureBridge serial lifecycle, PING, queue cap, and reconnect."""

    def test_bounded_queue_drops_oldest(self) -> None:
        bridge = ESPGestureBridge(enabled=False)
        for i in range(70):
            bridge._enqueue_event(("EVT", f"E{i}"))
        events = bridge.poll_events()
        self.assertEqual(len(events), 64)
        self.assertEqual(events[0], ("EVT", "E6"))
        self.assertEqual(events[-1], ("EVT", "E69"))

    def test_mocked_serial_ping_read_reconnect_and_stop(self) -> None:
        class FakeSerial:
            attempts = 0

            def __init__(self, port: str, baudrate: int, timeout: float = 0.1, write_timeout: float = 0.2) -> None:
                FakeSerial.attempts += 1
                self.attempt = FakeSerial.attempts
                self.written: list[bytes] = []
                self._lines = [
                    b"STATUS:READY\n",
                    b"[DBG] noise\n",
                    b"EVT:SWIPE_RIGHT\n",
                    b"EVT:WAVE\n",
                ]
                self.sent_ping = threading.Event()

            def __enter__(self) -> FakeSerial:
                if self.attempt == 1:
                    raise OSError("transient busy")
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            def write(self, data: bytes) -> int:
                self.written.append(data)
                if data == b"PING\n":
                    self.sent_ping.set()
                return len(data)

            def readline(self) -> bytes:
                if self._lines:
                    return self._lines.pop(0)
                time.sleep(0.01)
                return b""

        fake_serial_mod = mock.MagicMock()
        fake_serial_mod.Serial.side_effect = FakeSerial

        with mock.patch.object(esp_sensor, "serial", fake_serial_mod):
            bridge = ESPGestureBridge(port="/dev/ttyACM0", enabled=True)
            try:
                deadline = time.monotonic() + 2.5
                collected: list[tuple[str, str]] = []
                while time.monotonic() < deadline and len(collected) < 3:
                    collected.extend(bridge.poll_events())
                    time.sleep(0.02)
                self.assertEqual(
                    collected,
                    [("STATUS", "READY"), ("EVT", "SWIPE_RIGHT"), ("EVT", "WAVE")],
                )
                self.assertEqual(bridge.connected_port, "/dev/ttyACM0")
                self.assertGreaterEqual(FakeSerial.attempts, 2)
            finally:
                bridge.stop()
                self.assertIsNone(bridge.connected_port)


class TestESPGestureDispatchV2(unittest.TestCase):
    """Headless ORSterileAssistV2Window integration tests for ESP32-C3 gesture events."""

    def setUp(self) -> None:
        from PySide6.QtWidgets import QApplication
        from or_sterile_assist_v2 import ORSterileAssistV2Window

        self.app = QApplication.instance() or QApplication(sys.argv)
        self.win = ORSterileAssistV2Window(headless=True)

    def tearDown(self) -> None:
        self.win.shutdown()
        self.win.close()

    def test_slice_navigation_swipes(self) -> None:
        start = self.win.current_slice
        self.win._handle_esp_gesture("SWIPE_RIGHT")
        self.assertEqual(self.win.current_slice, start + 1)
        self.win._handle_esp_gesture("SWIPE_LEFT")
        self.assertEqual(self.win.current_slice, start)

    def test_window_cycle_and_bookmark(self) -> None:
        self.assertEqual(self.win.current_window, "Brain")
        self.win._handle_esp_gesture("SWIPE_UP")
        self.assertEqual(self.win.current_window, "Bone")
        self.win._handle_esp_gesture("SWIPE_UP")
        self.assertEqual(self.win.current_window, "Subdural")

        # Advance to an unbookmarked slice (default slice 101 starts bookmarked)
        self.win._handle_esp_gesture("SWIPE_RIGHT")
        s = self.win.current_slice
        self.assertNotIn(s, self.win.bookmarks)
        self.win._handle_esp_gesture("SWIPE_DOWN")
        self.assertIn(s, self.win.bookmarks)
        self.assertIn("BOOKMARKED", self.win.vision_panel.gesture_mode_lbl.text())
        self.win._handle_esp_gesture("SWIPE_DOWN")
        self.assertNotIn(s, self.win.bookmarks)
        self.assertIn("UNBOOKMARKED", self.win.vision_panel.gesture_mode_lbl.text())

    def test_lock_guard_and_wave_unlock(self) -> None:
        self.win.toggle_gesture_lock()
        self.assertTrue(self.win.gesture_locked)
        s = self.win.current_slice
        w = self.win.current_window
        bm_before = set(self.win.bookmarks)

        self.win._handle_esp_gesture("SWIPE_RIGHT")
        self.win._handle_esp_gesture("SWIPE_LEFT")
        self.win._handle_esp_gesture("SWIPE_UP")
        self.win._handle_esp_gesture("SWIPE_DOWN")
        self.assertEqual(self.win.current_slice, s)
        self.assertEqual(self.win.current_window, w)
        self.assertEqual(self.win.bookmarks, bm_before)

        self.win._handle_esp_gesture("WAVE")
        self.assertFalse(self.win.gesture_locked)
        self.win._handle_esp_gesture("SWIPE_RIGHT")
        self.assertEqual(self.win.current_slice, s + 1)

    def test_face_lock_blocks_swipes_and_wave_does_not_unlock(self) -> None:
        self.win._last_face_locked = True
        s = self.win.current_slice
        self.win._handle_esp_gesture("SWIPE_RIGHT")
        self.assertEqual(self.win.current_slice, s)

        self.win._handle_esp_gesture("WAVE")
        self.assertTrue(self.win._last_face_locked)
        self.assertFalse(self.win.gesture_locked)
        self.assertIn("FACE-LOCKED", self.win.vision_panel.gesture_mode_lbl.text())

    def test_poll_loop_updates_badge_and_dispatches(self) -> None:
        start = self.win.current_slice
        self.win.esp_bridge._enqueue_event(("EVT", "SWIPE_RIGHT"))
        with mock.patch.object(type(self.win.esp_bridge), "connected_port", new_callable=mock.PropertyMock, return_value="/dev/ttyACM0"):
            self.win._esp_poll_loop()
        self.assertEqual(self.win.current_slice, start + 1)
        self.assertEqual(self.win.vision_panel.esp_pill.text(), "[ESP: ttyACM0]")

    def test_wave_silences_active_alarm_before_toggling_lock(self) -> None:
        self.win.vitals["alarm_severity"] = "high"
        self.win.alarm_silenced_until = 0.0
        self.assertFalse(self.win.gesture_locked)

        self.win._handle_esp_gesture("WAVE")
        self.assertGreater(self.win.alarm_silenced_until, time.monotonic())
        self.assertFalse(self.win.gesture_locked)

        # Subsequent WAVE while alarm is already muted toggles gesture lock
        self.win._handle_esp_gesture("WAVE")
        self.assertTrue(self.win.gesture_locked)


if __name__ == "__main__":
    unittest.main()
