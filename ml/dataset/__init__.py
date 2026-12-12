"""License-gated dataset ingestion, golden set, leakage-free splits, and CLI (P2-10, P2-12)."""

from ml.dataset.features import extract_features_offline
from ml.dataset.golden import generate_golden_meshes, verify_frozen_golden_set
from ml.dataset.ingest import (
    CandidateItem,
    ExcludedRecord,
    IngestedRecord,
    IngestSummary,
    ingest_dataset,
)
from ml.dataset.licenses import (
    APPROVED_COMMERCIAL_LICENSES,
    LicenseLedgerEntry,
    load_license_ledger,
    verify_item_license,
)
from ml.dataset.splits import (
    LeakageReport,
    SplitName,
    build_leakage_free_splits,
    check_split_leakage,
)

__all__ = [
    "APPROVED_COMMERCIAL_LICENSES",
    "CandidateItem",
    "ExcludedRecord",
    "IngestSummary",
    "IngestedRecord",
    "LeakageReport",
    "LicenseLedgerEntry",
    "SplitName",
    "build_leakage_free_splits",
    "check_split_leakage",
    "extract_features_offline",
    "generate_golden_meshes",
    "ingest_dataset",
    "load_license_ledger",
    "verify_frozen_golden_set",
    "verify_item_license",
]
