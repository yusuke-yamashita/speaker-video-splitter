"""Entrypoint for `python -m speaker_video_splitter`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
