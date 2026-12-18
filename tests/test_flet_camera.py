# Author: David Li, SISHK

"""FletCameraSource: turn flet-camera JPEG events into Frame objects."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("flet_camera")

from adapters.capture.flet_camera_source import FletCameraSource  # noqa: E402
from flet_camera import (  # noqa: E402
    CameraDescription,
    CameraLensDirection,
    CameraLensType,
)


class FakeCamera:
    def __init__(self):
        self.on_stream_image = None
        self.initialized = None
        self.started = False
        self.stopped = False

    async def get_available_cameras(self):
        return [
            CameraDescription(
                name="back",
                lens_direction=CameraLensDirection.BACK,
                sensor_orientation=90,
                lens_type=CameraLensType.WIDE,
            )
        ]

    async def initialize(self, description, resolution_preset, **kwargs):
        self.initialized = (description, resolution_preset, kwargs)

    async def start_image_stream(self):
        self.started = True

    async def stop_image_stream(self):
        self.stopped = True


class FakePage:
    def __init__(self):
        self.tasks = []

    def run_task(self, handler, *args, **kwargs):
        task = asyncio.ensure_future(handler(*args, **kwargs))
        self.tasks.append(task)
        return task


@pytest.mark.asyncio
async def test_flet_camera_source_initializes_and_decodes_a_frame():
    page = FakePage()
    camera = FakeCamera()
    source = FletCameraSource(page, camera=camera, max_fps=100)
    source.start()
    await asyncio.wait_for(page.tasks[0], timeout=1.0)

    assert camera.started is True
    assert camera.initialized is not None
    description, preset, kwargs = camera.initialized
    assert description.lens_direction is CameraLensDirection.BACK
    assert kwargs["enable_audio"] is False

    image = np.zeros((48, 64, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    source._on_image(
        SimpleNamespace(bytes=buffer.tobytes(), width=64, height=48)
    )

    frame = source.latest()
    assert frame is not None
    assert frame.width == 64
    assert frame.height == 48
    assert frame.image is not None
    assert frame.image.shape[:2] == (48, 64)
    assert frame.jpeg.startswith(b"\xff\xd8")

    source.stop()
    if len(page.tasks) > 1:
        await asyncio.wait_for(page.tasks[1], timeout=1.0)
    assert camera.stopped is True
