"""GraphShield AI backend: FastAPI serving layer (Phase 8).

Public surface:

* :func:`create_app` — application factory (see :mod:`app.backend.app`).
* :class:`BackendSettings` — environment-driven configuration.
"""

from app.backend.app import create_app
from app.backend.config import BackendSettings

__all__ = ["BackendSettings", "create_app"]
