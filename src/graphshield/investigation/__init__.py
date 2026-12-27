"""Phase 7 investigation layer: grounded evidence, neighbourhoods, alerts.

Public surface:

* :class:`InvestigationContext` — point-in-time fact base for a snapshot.
* :func:`extract_evidence` — rule-based, fact-derived evidence items.
* :func:`retrieve_neighbourhood` — bounded BFS neighbourhood of a transaction.
* :func:`shared_device_partners` / :func:`transfer_chain` — ranked paths.
* :class:`AlertRecord` / :func:`make_alert` / :class:`ReviewStore` — the alert
  record schema and review-status workflow.

Design rule (brief §370-384): model output and supporting evidence are kept
separate. Evidence is extracted from actual graph/data facts with provenance
and timestamps; nothing is fabricated by an LLM.
"""

from graphshield.investigation.alerts import (
    REVIEW_STATUSES,
    RISK_CATEGORIES,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    STATUS_CLEARED,
    STATUS_CONFIRMED_FRAUD,
    STATUS_IN_REVIEW,
    STATUS_NEW,
    AlertRecord,
    ReviewStore,
    make_alert,
    risk_category,
)
from graphshield.investigation.context import InvestigationContext
from graphshield.investigation.evidence import EvidenceItem, extract_evidence, make_evidence_id
from graphshield.investigation.neighbourhood import NeighbourRecord, retrieve_neighbourhood
from graphshield.investigation.paths import PathRecord, shared_device_partners, transfer_chain

__all__ = [
    "RISK_CATEGORIES",
    "RISK_HIGH",
    "RISK_LOW",
    "RISK_MEDIUM",
    "REVIEW_STATUSES",
    "STATUS_CLEARED",
    "STATUS_CONFIRMED_FRAUD",
    "STATUS_IN_REVIEW",
    "STATUS_NEW",
    "AlertRecord",
    "EvidenceItem",
    "InvestigationContext",
    "NeighbourRecord",
    "PathRecord",
    "ReviewStore",
    "extract_evidence",
    "make_alert",
    "make_evidence_id",
    "retrieve_neighbourhood",
    "risk_category",
    "shared_device_partners",
    "transfer_chain",
]
