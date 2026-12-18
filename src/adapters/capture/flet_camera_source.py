# Author: David Li, SISHK

"""Camera source backed by Flet's ``flet-camera`` extension.

OpenCV cannot open an Android camera, so the phone uses the platform camera
plugin instead. The plugin is a Flet control: the UI mounts it, and this class
turns its JPEG stream into the same :class:`~adapters.capture.base.Frame`
objects the OpenCV source produces. Detection, hazards and the assistant do
not know which source is in use.
"""

from __future__ import annotations

import asyncio
import threading
import time

import cv2
import numpy as np

from .base import Frame

try:
    import flet_camera as fc
except Exception as exc:  # pragma: no cover - optional/mobile extension
    fc = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""

DEFAULT_MAX_FPS = 12.5
DEFAULT_PREVIEW_WIDTH = 640
JPEG_QUALITY = 72


class FletCameraSource:
    """Phone/tablet camera through ``flet_camera.Camera``.

    The control must be mounted in the page before ``Assistant.start`` calls
    :meth:`start`; ``VisionAssistApp`` constructs it when the page is Android
    or iOS.
    """

    name = "phone camera"

    def __init__(
        self,
        page,
        camera=None,
        max_fps: float = DEFAULT_MAX_FPS,
        preview_width: int = DEFAULT_PREVIEW_WIDTH,
    ) -> None:
        self.page = page
        self.camera = camera
        self.max_fps = max(1.0, float(max_fps))
        self.preview_width = max(64, int(preview_width))
        self._frame: Frame | None = None
        self._error: str | None = None if fc is not None else _IMPORT_ERROR
        self._task: asyncio.Task | None = None
        self._stop_async_task: asyncio.Task | None = None
        self._stop = threading.Event()
        self._interval = 1.0 / self.max_fps
        self._last_emit = 0.0
        self._fps = 0.0

    @property
    def error(self) -> str | None:
        return self._error

    def latest(self) -> Frame | None:
        return self._frame

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if fc is None:
            self._error = "flet-camera is not installed on this platform."
            return
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = self.page.run_task(self._start_async)

    def stop(self) -> None:
        self._stop.set()
        task = self._task
        if task is not None and not task.done():
            task.cancel()
        if self.camera is None:
            return
        try:
            self._stop_async_task = self.page.run_task(self._stop_async)
        except Exception:  # pragma: no cover - page already closed
            pass

    async def _start_async(self) -> None:
        assert fc is not None
        try:
            # The Camera control is mounted by the same page update that starts
            # the assistant; give the client one frame to attach it.
            await asyncio.sleep(0.15)
            if self.camera is None:
                self.camera = fc.Camera()
            cameras = await self.camera.get_available_cameras()
            if not cameras:
                raise RuntimeError("no camera was reported by the device")
            back = next(
                (
                    item
                    for item in cameras
                    if item.lens_direction is fc.CameraLensDirection.BACK
                ),
                cameras[0],
            )
            await self.camera.initialize(
                back,
                fc.ResolutionPreset.MEDIUM,
                enable_audio=False,
                fps=max(1, int(round(self.max_fps))),
                image_format_group=fc.ImageFormatGroup.JPEG,
            )
            self.camera.on_stream_image = self._on_image
            await self.camera.start_image_stream()
            self._error = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - device-specific
            self._error = f"phone camera unavailable: {exc}"

    async def _stop_async(self) -> None:
        if self.camera is None:
            return
        try:
            await self.camera.stop_image_stream()
        except Exception:  # pragma: no cover - already stopped
            pass
        finally:
            self.camera.on_stream_image = None

    # ------------------------------------------------------------------- frames

    def _on_image(self, event) -> None:
        if self._stop.is_set():
            return
        now = time.monotonic()
        if now - self._last_emit < self._interval:
            return
        data = bytes(getattr(event, "bytes", b"") or b"")
        if not data:
            return
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return
        height, width = image.shape[:2]
        if width > self.preview_width:
            scale = self.preview_width / float(width)
            image = cv2.resize(
                image,
                (self.preview_width, max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            ok, buffer = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            if not ok:
                return
            jpeg = buffer.tobytes()
        else:
            jpeg = data
        elapsed = now - self._last_emit
        if self._last_emit and elapsed > 0:
            instant = 1.0 / elapsed
            self._fps = instant if not self._fps else self._fps * 0.8 + instant * 0.2
        self._last_emit = now
        self._frame = Frame(
            jpeg=jpeg,
            width=image.shape[1],
            height=image.shape[0],
            timestamp=now,
            fps=self._fps,
            image=image,
        )
