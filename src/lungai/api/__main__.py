"""Serve the API and, once built, the web app.

Usage::

    python -m lungai.api
    python -m lungai.api --port 9000
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the LungAI API and web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--reload", action="store_true", help="Restart when Python files change.")
    args = parser.parse_args()
    uvicorn.run("lungai.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
