# Author: David Li, SISHK

"""Entrypoint. Run with ``flet run`` (desktop) or ``flet run --web``."""

from __future__ import annotations

import os

import flet as ft

from ui import main as ui_main

# Flet 1.1 defaults to Impeller on desktop. Flutter's Impeller/Metal path can
# crash the client on macOS 27, which shows up as the window disappearing and
# a reconnect/loading screen. `flet run` reads ``tool.flet.macos.impeller`` from
# pyproject.toml; this also covers ``python src/main.py``, which launches the
# client itself. Set it before ``ft.run`` so the child client inherits it.
os.environ.setdefault("FLET_NO_IMPELLER", "true")


def main(page: ft.Page) -> None:
    ui_main(page)


if __name__ == "__main__":
    ft.run(main)
