"""Non-destructive mesh repair ops and triangle-budget QEM decimation (P2-07, P2-09)."""

from meshcore.repair.decimate import (
    DecimateResult,
    compute_symmetric_hausdorff,
    decimate_to_budget,
)
from meshcore.repair.ops import (
    REPAIR_OPERATIONS,
    RepairChangeEntry,
    RepairOpName,
    RepairResult,
    drop_degenerate,
    drop_loose_parts,
    fill_small_holes,
    fix_winding,
    merge_duplicates,
    repair_mesh,
    split_non_manifold,
    stitch_t_junctions,
)

__all__ = [
    "REPAIR_OPERATIONS",
    "DecimateResult",
    "RepairChangeEntry",
    "RepairOpName",
    "RepairResult",
    "compute_symmetric_hausdorff",
    "decimate_to_budget",
    "drop_degenerate",
    "drop_loose_parts",
    "fill_small_holes",
    "fix_winding",
    "merge_duplicates",
    "repair_mesh",
    "split_non_manifold",
    "stitch_t_junctions",
]
