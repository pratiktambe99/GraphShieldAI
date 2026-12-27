"""Phase 8 inference: serving-time scoring through the training pipeline.

Public surface:

* :class:`ScoringService` — load-once service scoring every split's
  transactions through the Phase 6 bundle path and dispatching evidence /
  neighbourhood requests to the Phase 7 investigation layer.
* :class:`ScoredTransaction` — the serving-time result record.
"""

from graphshield.inference.service import ScoredTransaction, ScoringService

__all__ = ["ScoredTransaction", "ScoringService"]
