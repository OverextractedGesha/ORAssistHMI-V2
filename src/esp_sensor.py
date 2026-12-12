"""esp_sensor.py - Non-blocking USB CDC Serial bridge for ESP32-C3 + GY-9960 (APDS-9960).

Parses deterministic single-line `EVT:*` and `STATUS:*` tokens in a daemon thread
and queues them for Qt QTimer polling without blocking the UI thread.
"""
from __future__ import annotations

import os
import queue
import threading

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover - handled gracefully when pyserial is absent
    serial = None  # type: ignore[assignment]
    list_ports = None  # type: ignore[assignment]

ESPRESSIF_VID = 0x303A


def parse_esp_line(line: str) -> tuple[str, str] | None:
    """Parse a single serial line into (kind, value) for EVT/STATUS tokens, or None."""
    if not line:
        return None
    text = line.strip()
    if not text or ":" not in text:
        return None
    kind, value = text.split(":", 1)
    kind = kind.strip()
    value = value.strip()
    if kind in ("EVT", "STATUS") and value:
        return (kind, value)
    return None


def find_esp_port(preferred_port: str | None = None) -> str | None:
    """Locate the ESP32-C3 USB CDC serial port by override, Espressif VID, or ttyACM*."""
    if preferred_port and preferred_port.strip():
        return preferred_port.strip()

    env_port = os.environ.get("OR_ESP_PORT", "").strip()
    if env_port:
        return env_port

    if list_ports is None:
        return None

    ports = list(list_ports.comports())
    for port in ports:
        if getattr(port, "vid", None) == ESPRESSIF_VID:
            return port.device

    for port in ports:
        device = getattr(port, "device", "") or ""
        if device.startswith("/dev/ttyACM"):
            return device

    return None


class ESPGestureBridge:
    """Background serial reader with auto-reconnect and thread-safe event queue."""

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = 115200,
        enabled: bool = True,
    ) -> None:
        self.preferred_port = port
        self.baudrate = int(baudrate)
        self.enabled = bool(enabled)

        self._events: queue.Queue[tuple[str, str]] = queue.Queue(maxsize=64)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._connected_port: str | None = None
        self._thread: threading.Thread | None = None

        if self.enabled:
            self.start()

    @property
    def connected_port(self) -> str | None:
        """Return the currently connected serial device path, or None if offline."""
        with self._lock:
            return self._connected_port

    def _set_connected_port(self, port: str | None) -> None:
        with self._lock:
            self._connected_port = port

    def start(self) -> None:
        """Start the background serial reader daemon thread if enabled."""
        if not self.enabled or serial is None:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._reader_loop,
                name="ESPGestureBridge",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Signal the reader thread to stop and wait briefly for clean exit."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
            self._connected_port = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)

    def _enqueue_event(self, event: tuple[str, str]) -> None:
        """Push an event into the bounded queue, dropping the oldest entry if full."""
        try:
            self._events.put_nowait(event)
        except queue.Full:
            try:
                self._events.get_nowait()
            except queue.Empty:
                pass
            try:
                self._events.put_nowait(event)
            except queue.Full:
                pass

    def poll_events(self) -> list[tuple[str, str]]:
        """Drain and return all queued (kind, value) events without blocking."""
        events: list[tuple[str, str]] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                break
        return events

    def _reader_loop(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            target_port = find_esp_port(self.preferred_port)
            if not target_port:
                self._set_connected_port(None)
                self._stop_event.wait(backoff)
                backoff = min(3.0, backoff * 1.5)
                continue

            try:
                with serial.Serial(target_port, self.baudrate, timeout=0.1, write_timeout=0.2) as ser:
                    self._set_connected_port(target_port)
                    backoff = 0.5
                    try:
                        ser.write(b"PING\n")
                    except OSError:
                        pass

                    while not self._stop_event.is_set():
                        raw = ser.readline()
                        if not raw:
                            continue
                        line = raw.decode("utf-8", errors="ignore")
                        parsed = parse_esp_line(line)
                        if parsed is not None:
                            self._enqueue_event(parsed)
            except Exception:
                self._set_connected_port(None)
                self._stop_event.wait(backoff)
                backoff = min(3.0, backoff * 1.5)
