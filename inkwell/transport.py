"""BLE transport for a live pen.

Thin by design. It finds the device, subscribes to the notify characteristic,
timestamps each notification as close to arrival as the stack allows, and hands
the bytes to the pipeline. Everything that makes sense of those bytes lives
elsewhere, so this module can be swapped for a different radio without touching
the decoder.

``bleak`` is an optional dependency; importing this module without it raises,
and the CLI turns that into an install hint rather than a traceback. There is no
mock pen here -- :class:`inkwell.synth.SyntheticPen` is the offline substitute,
and it produces the same frames a real pen would, so nothing about this module
needs to be faked to test the rest.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import Iterator

try:
    from bleak import BleakClient, BleakScanner
except ImportError as exc:  # pragma: no cover - exercised only without bleak
    raise ImportError("the BLE transport needs bleak: pip install 'inkwell[ble]'") from exc

#: 128-bit UUIDs for the pen's GATT service and its notify characteristic.
#: Vendor-assigned; these are the ones this firmware advertises.
SERVICE_UUID = "6e58c8a0-7f21-4e2a-9b16-2c9d5a1f0b30"
NOTIFY_UUID = "6e58c8a1-7f21-4e2a-9b16-2c9d5a1f0b30"

#: Advertised name prefix, for discovery when no address is given.
DEVICE_NAME_PREFIX = "Inkwell"

SCAN_TIMEOUT_S = 8.0

#: Bounds the handoff queue between the BLE thread and the reader. At 200 Hz in
#: 16-sample frames that is over a second of buffer; if the consumer falls that
#: far behind, dropping the oldest frame is better than growing without bound.
_QUEUE_DEPTH = 256


class TransportError(RuntimeError):
    pass


class BleTransport:
    """Owns the BLE connection and yields ``(payload, arrival)`` tuples.

    bleak is asyncio; the pipeline is a plain loop. Rather than colour the whole
    driver async for one radio, the event loop runs on its own thread and frames
    cross to the consumer through a bounded queue. The queue timestamp is taken
    in the notification callback, which is the earliest point in this process
    that the frame exists.
    """

    def __init__(self, address: str | None = None) -> None:
        self.address = address
        self._queue: queue.Queue = queue.Queue(maxsize=_QUEUE_DEPTH)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._overflows = 0

    async def _resolve_address(self) -> str:
        if self.address:
            return self.address

        device = await BleakScanner.find_device_by_filter(
            lambda d, _adv: bool(d.name and d.name.startswith(DEVICE_NAME_PREFIX)),
            timeout=SCAN_TIMEOUT_S,
        )
        if device is None:
            raise TransportError(
                f"no device advertising as {DEVICE_NAME_PREFIX!r} found in {SCAN_TIMEOUT_S:.0f}s"
            )
        return device.address

    def _on_notify(self, _sender, data: bytearray) -> None:
        arrival = time.monotonic()
        try:
            self._queue.put_nowait((bytes(data), arrival))
        except queue.Full:
            # Consumer is behind. Drop the oldest so the freshest survives --
            # stale ink is worse than missing ink.
            self._overflows += 1
            try:
                self._queue.get_nowait()
                self._queue.put_nowait((bytes(data), arrival))
            except (queue.Empty, queue.Full):
                pass

    async def _run(self) -> None:
        address = await self._resolve_address()
        async with BleakClient(address) as client:
            await client.start_notify(NOTIFY_UUID, self._on_notify)
            try:
                while not self._stop.is_set():
                    await asyncio.sleep(0.05)
            finally:
                try:
                    await client.stop_notify(NOTIFY_UUID)
                except Exception:  # pragma: no cover - teardown best effort
                    pass

    def _thread_main(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run())
        except Exception as exc:  # pragma: no cover - surfaced via sentinel
            self._queue.put((None, exc))
        finally:
            self._loop.close()

    def stream(self) -> Iterator[tuple[bytes, float]]:
        """Connect and yield frames until stopped or the link drops."""
        self._thread = threading.Thread(target=self._thread_main, daemon=True)
        self._thread.start()

        try:
            while True:
                payload, arrival = self._queue.get()
                if payload is None:
                    # Sentinel: the BLE thread raised.
                    raise TransportError(str(arrival))
                yield payload, arrival
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def overflows(self) -> int:
        """How many frames were dropped because the consumer fell behind."""
        return self._overflows
