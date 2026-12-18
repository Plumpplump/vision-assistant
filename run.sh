#!/usr/bin/env bash
# Launch the desktop app with the stable Skia renderer.
#
# Flet 1.1 renders desktop apps with Impeller by default. Flutter's
# Impeller/Metal path can crash the Flet desktop client on macOS 27, which
# looks like the GUI disappearing and the client showing its reconnect/loading
# screen. `pyproject.toml` disables Impeller for macOS builds; this wrapper also
# covers `flet run src/main.py`, where the Flet 1.1.4 CLI does not read the
# repository's pyproject.toml.
set -euo pipefail
cd "$(dirname "$0")"
export FLET_NO_IMPELLER=true
exec flet run "$@"
