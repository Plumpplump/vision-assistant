# Author: David Li, SISHK

"""Import-level smoke tests: no Flutter harness, no camera, no audio device."""

from pathlib import Path


def test_app_packages_import():
    import adapters.detection
    import adapters.models
    import adapters.speech
    import app.assistant
    import domain


def test_ui_module_imports():
    import ui.audio
    import ui.app


def test_main_entrypoint_is_wired():
    import main

    assert callable(main.main)


def test_bundled_paths_resolve():
    from adapters.paths import assets_dir, model_path

    assert assets_dir().name == "assets"
    assert model_path("yolo26n", "yolo26n.onnx").name == "yolo26n.onnx"


def test_models_are_gitignored_but_documented():
    root = Path(__file__).resolve().parent.parent
    ignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert "src/assets/models/*" in ignore
    assert (root / "src" / "assets" / "models" / "README.md").is_file()


def test_shake_detector_is_only_created_on_supported_platforms():
    import flet as ft

    from ui.app import VisionAssistApp

    class Desktop:
        web = False
        platform = ft.PagePlatform.MACOS

    class Android:
        web = False
        platform = ft.PagePlatform.ANDROID

    class Web:
        web = True
        platform = ft.PagePlatform.MACOS

    class Unknown:
        web = False
        platform = None

    assert VisionAssistApp._shake_supported(Desktop()) is False
    assert VisionAssistApp._shake_supported(Unknown()) is False
    assert VisionAssistApp._shake_supported(Android()) is True
    assert VisionAssistApp._shake_supported(Web()) is True


def test_flet_camera_is_only_used_on_mobile():
    import flet as ft

    from ui.app import VisionAssistApp

    class Desktop:
        web = False
        platform = ft.PagePlatform.MACOS

    class Android:
        web = False
        platform = ft.PagePlatform.ANDROID

    class Web:
        web = True
        platform = ft.PagePlatform.ANDROID

    assert VisionAssistApp._use_flet_camera(Android()) is True
    assert VisionAssistApp._use_flet_camera(Desktop()) is False
    assert VisionAssistApp._use_flet_camera(Web()) is False


def test_mount_on_macos_does_not_construct_shake_detector():
    import inspect
    from types import SimpleNamespace

    import flet as ft

    from ui.app import VisionAssistApp

    class Page:
        web = False
        platform = ft.PagePlatform.MACOS

        def __init__(self):
            self.services = []
            self.on_disconnect = None

        def update(self):
            return None

        def run_task(self, handler, *args):
            result = handler(*args)
            if inspect.iscoroutine(result):
                result.close()

    app = object.__new__(VisionAssistApp)
    app.page = Page()
    app.assistant = SimpleNamespace(start=lambda: None)
    app._closed = False
    app.mount()
    assert app.shake is None
    assert app.page.services == []
