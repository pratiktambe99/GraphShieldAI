"""Uvicorn entry point.

Run from the repository root:

    uvicorn app.backend.main:app --host 127.0.0.1 --port 8000

or directly:

    python -m app.backend.main

The scoring service loads during application startup (lifespan), not at
import time, so tooling can import this module without side effects.
"""

from app.backend.app import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
