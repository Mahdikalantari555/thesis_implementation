"""Uvicorn entry point: python backend/run.py [--host] [--port]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.api import create_app          # noqa: E402
from app.config import load_settings    # noqa: E402
from app.logging_conf import setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="CropStress Agent backend")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings.log_level)
    host = args.host or settings.host
    port = args.port or settings.port

    import uvicorn

    if args.reload:
        uvicorn.run(
            "app.api:create_app",
            factory=True,
            host=host,
            port=port,
            log_level=settings.log_level.lower(),
            reload=True,
        )
    else:
        app = create_app(settings)
        uvicorn.run(app, host=host, port=port, log_level=settings.log_level.lower(), reload=False)


if __name__ == "__main__":
    main()
