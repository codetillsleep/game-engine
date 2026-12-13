"""Rig validation rubric checks returning structured pass/fail codes (P3-05, P3-18)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from rigcore.schema import Rig, SparseSkinWeights
from rigcore.templates.humanoid import get_template

SeverityType = Literal["error", "warn"]

VALIDATOR_CODES: tuple[str, ...] = (
    "SINGLE_ROOT",
    "ACYCLIC_HIERARCHY",
    "LR_SYMMETRY",
    "BONE_LENGTH_BOUNDS",
    "JOINTS_INSIDE_VOLUME",
    "WEIGHTS_NORMALIZED",
    "NO_UNWEIGHTED_VERTS",
    "EXPORT_INFLUENCE_CAP",
    "ISLAND_COVERAGE",
)


@dataclass(frozen=True)
class ValidationCheck:
    """Result for one machine-checked rig validator rule."""

    code: str
    passed: bool
    severity: SeverityType
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RigValidationReport:
    """Aggregate pass/fail rig validation report across all enabled checks."""

    passed: bool
    checks: list[ValidationCheck]

    @property
    def failed_codes(self) -> list[str]:
        return [c.code for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failed_codes": self.failed_codes,
            "checks": [
                {
                    "code": c.code,
                    "passed": c.passed,
                    "severity": c.severity,
                    "message": c.message,
                    "details": c.details,
                }
                for c in self.checks
            ],
        }


def _check_single_root(rig: Rig) -> ValidationCheck:
    roots = [b.name for b in rig.bones if b.parent is None]
    ok = len(roots) == 1 and roots[0] == "hips"
    return ValidationCheck(
        code="SINGLE_ROOT",
        passed=ok,
        severity="error",
        message=(
            "Single root 'hips' verified."
            if ok
            else f"Expected single root 'hips', found {roots}."
        ),
        details={"roots": roots},
    )


def _check_acyclic(rig: Rig) -> ValidationCheck:
    parent_by_name = {b.name: b.parent for b in rig.bones}
    max_steps = len(rig.bones) + 1
    cycles: list[str] = []
    for bone in rig.bones:
        curr: str | None = bone.name
        steps = 0
        while curr is not None:
            steps += 1
            if steps > max_steps:
                cycles.append(bone.name)
                break
            curr = parent_by_name.get(curr)
    ok = len(cycles) == 0
    return ValidationCheck(
        code="ACYCLIC_HIERARCHY",
        passed=ok,
        severity="error",
        message=(
            "Hierarchy is strictly acyclic."
            if ok
            else f"Cycle detected involving bone(s): {cycles[:4]}."
        ),
        details={"cycle_bones": cycles},
    )


def _check_lr_symmetry(rig: Rig) -> ValidationCheck:
    by_name = {b.name: b for b in rig.bones}
    tmpl = get_template(rig.template)
    cx = by_name["hips"].head[0] if "hips" in by_name else 0.0
    char_h = 1.0
    if "head" in by_name and "hips" in by_name:
        char_h = max(math.dist(by_name["hips"].head, by_name["head"].tail), 0.25)

    issues: list[str] = []
    for left_name, right_name in tmpl.mirror_pairs():
        bl = by_name.get(left_name)
        br = by_name.get(right_name)
        if bl is None or br is None:
            continue
        lx = bl.head[0] - cx
        rx = br.head[0] - cx
        if abs(lx) > 0.02 * char_h and abs(rx) > 0.02 * char_h and lx * rx > 0.0:
            issues.append(f"{left_name}/{right_name}: same X side of hips")
        if abs(bl.head[1] - br.head[1]) > 0.22 * char_h:
            issues.append(f"{left_name}/{right_name}: Y asymmetry")
        len_l = math.dist(bl.head, bl.tail)
        len_r = math.dist(br.head, br.tail)
        if max(len_l, len_r) / max(min(len_l, len_r), 1e-6) > 1.75:
            issues.append(f"{left_name}/{right_name}: length mismatch")

    ok = len(issues) == 0
    return ValidationCheck(
        code="LR_SYMMETRY",
        passed=ok,
        severity="error",
        message=(
            "Bilateral L/R mirror symmetry verified."
            if ok
            else f"Symmetry check failed: {'; '.join(issues[:4])}."
        ),
        details={"issues": issues},
    )


def _check_bone_lengths(
    rig: Rig,
    vertices: NDArray[np.float32] | NDArray[np.float64] | None = None,
) -> ValidationCheck:
    heads = np.asarray([b.head for b in rig.bones], dtype=np.float64)
    tails = np.asarray([b.tail for b in rig.bones], dtype=np.float64)
    all_pts = np.vstack([heads, tails])
    rig_span = float(max(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)), 0.1))
    if vertices is not None and vertices.shape[0] > 0:
        v64 = np.asarray(vertices, dtype=np.float64)
        ref_span = float(max(np.linalg.norm(v64.max(axis=0) - v64.min(axis=0)), 0.1))
    else:
        ref_span = rig_span

    bad: list[str] = []
    for bone in rig.bones:
        blen = math.dist(bone.head, bone.tail)
        max_frac = 0.70 * ref_span
        min_bound = 1e-4 if bone.name.startswith(("eye_", "toe_")) else max(1e-4, 0.002 * ref_span)
        if blen < min_bound or blen > max_frac:
            bad.append(f"{bone.name} ({blen:.4f}m)")
    ok = len(bad) == 0
    return ValidationCheck(
        code="BONE_LENGTH_BOUNDS",
        passed=ok,
        severity="error",
        message=(
            "All bone lengths within valid bounds."
            if ok
            else f"Out-of-bounds bone length(s): {', '.join(bad[:5])}."
        ),
        details={"bad_bones": bad},
    )


def _check_joints_inside_volume(
    rig: Rig,
    vertices: NDArray[np.float32] | NDArray[np.float64],
    *,
    faces: NDArray[np.int32] | NDArray[np.int64] | None = None,
) -> ValidationCheck:
    verts64 = np.asarray(vertices, dtype=np.float64)
    vmin = np.min(verts64, axis=0)
    vmax = np.max(verts64, axis=0)
    diag = float(max(np.linalg.norm(vmax - vmin), 1e-3))
    pad = diag * 0.03
    lo = vmin - pad
    hi = vmax + pad

    sample_pts = verts64
    if faces is not None and faces.ndim == 2 and faces.shape[0] > 0:
        faces32 = np.asarray(faces, dtype=np.int32)
        tri_centers = np.mean(verts64[faces32], axis=1)
        sample_pts = np.vstack([verts64, tri_centers])

    limb_prefixes = ("upper_arm_", "lower_arm_", "hand_", "upper_leg_", "lower_leg_", "foot_")
    outside: list[str] = []
    for bone in rig.bones:
        h = np.asarray(bone.head, dtype=np.float64)
        if bool(np.any(h < lo) or np.any(h > hi)):
            outside.append(f"{bone.name} (outside AABB)")
            continue
        dists_sq = np.sum((sample_pts - h[None, :]) ** 2, axis=1)
        nearest_dist = float(np.sqrt(np.min(dists_sq)))
        is_limb = faces is not None and bone.name.startswith(limb_prefixes)
        max_dist = diag * (0.20 if is_limb else 0.28)
        if nearest_dist > max_dist:
            outside.append(f"{bone.name} (dist={nearest_dist:.3f}m)")

    ok = len(outside) == 0
    return ValidationCheck(
        code="JOINTS_INSIDE_VOLUME",
        passed=ok,
        severity="error",
        message=(
            "All joints lie inside mesh volume."
            if ok
            else f"Joint(s) outside mesh volume: {', '.join(outside[:5])}."
        ),
        details={"outside_joints": outside},
    )


def _check_weights_and_islands(
    rig: Rig,
    skin_weights: SparseSkinWeights,
    faces: NDArray[np.int32] | NDArray[np.int64] | None,
    *,
    export_mode: bool,
) -> list[ValidationCheck]:
    n_verts = skin_weights.num_vertices
    w64 = skin_weights.weights.astype(np.float64)
    row_sums = np.sum(w64, axis=1)

    unweighted_mask = row_sums <= 1e-6
    unweighted_count = int(np.sum(unweighted_mask))
    max_norm_err = float(np.max(np.abs(row_sums - 1.0))) if n_verts > 0 else 0.0
    tol = 1e-4 if export_mode else 1e-3

    norm_ok = bool(np.all(np.isfinite(w64)) and np.all(w64 >= -1e-7) and max_norm_err <= tol)
    norm_check = ValidationCheck(
        code="WEIGHTS_NORMALIZED",
        passed=norm_ok,
        severity="error",
        message=(
            "Per-vertex skin weights sum to 1.0 within tolerance."
            if norm_ok
            else f"Skin weight normalization failed (max error {max_norm_err:.5f} > {tol})."
        ),
        details={"max_norm_error": max_norm_err, "tolerance": tol},
    )

    unw_ok = unweighted_count == 0
    unw_check = ValidationCheck(
        code="NO_UNWEIGHTED_VERTS",
        passed=unw_ok,
        severity="error",
        message=(
            "Zero unweighted vertices."
            if unw_ok
            else f"Found {unweighted_count} unweighted vertex/vertices."
        ),
        details={"unweighted_vertices": unweighted_count},
    )

    # Export influence cap check (<= 4 active influences, weights >= 0.01 when export_mode=True)
    active_per_vert = np.sum(w64 > 1e-8, axis=1)
    max_active = int(np.max(active_per_vert)) if n_verts > 0 else 0
    tiny_nonzero = int(np.sum((w64 > 1e-8) & (w64 < 0.01 - 1e-6)))
    if export_mode:
        cap_ok = max_active <= 4 and tiny_nonzero == 0
        cap_msg = (
            "Export influence cap (<=4 influences, >=0.01) satisfied."
            if cap_ok
            else (
                f"Export constraint violated (max_active={max_active}, "
                f"tiny_weights={tiny_nonzero})."
            )
        )
    else:
        exported = skin_weights.prepare_export_weights(max_influences=4, prune_threshold=0.01)
        exp_sums = np.sum(exported.weights.astype(np.float64), axis=1)
        exp_err = float(np.max(np.abs(exp_sums - 1.0))) if n_verts > 0 else 0.0
        cap_ok = exported.max_influences <= 4 and exp_err <= 1e-4
        cap_msg = (
            "Weights export cleanly under <=4 influence cap."
            if cap_ok
            else f"Export weight reduction failed (max_err={exp_err:.5f})."
        )

    cap_check = ValidationCheck(
        code="EXPORT_INFLUENCE_CAP",
        passed=cap_ok,
        severity="error",
        message=cap_msg,
        details={"max_active_influences": max_active, "tiny_nonzero": tiny_nonzero},
    )

    # Island coverage check
    island_ok = True
    uncovered_islands = 0
    total_islands = 1
    if faces is not None and faces.ndim == 2 and faces.shape[0] > 0:
        faces32 = np.asarray(faces, dtype=np.int32)
        parent = list(range(n_verts))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a_raw, b_raw, c_raw in faces32:
            a, b, c = int(a_raw), int(b_raw), int(c_raw)
            if 0 <= a < n_verts and 0 <= b < n_verts and 0 <= c < n_verts:
                ra, rb, rc = _find(a), _find(b), _find(c)
                if ra != rb:
                    parent[rb] = ra
                    ra = _find(a)
                if ra != rc:
                    parent[rc] = ra

        island_unweighted: dict[int, int] = {}
        islands: set[int] = set()
        for vi in range(n_verts):
            r = _find(vi)
            islands.add(r)
            if bool(unweighted_mask[vi]):
                island_unweighted[r] = island_unweighted.get(r, 0) + 1
        total_islands = len(islands)
        uncovered_islands = len(island_unweighted)
        island_ok = uncovered_islands == 0
    else:
        island_ok = unw_ok

    island_check = ValidationCheck(
        code="ISLAND_COVERAGE",
        passed=island_ok,
        severity="error",
        message=(
            f"All {total_islands} mesh island(s) have complete skin coverage."
            if island_ok
            else f"{uncovered_islands}/{total_islands} mesh island(s) contain unweighted vertices."
        ),
        details={"total_islands": total_islands, "uncovered_islands": uncovered_islands},
    )

    return [norm_check, unw_check, cap_check, island_check]


def validate_rig(
    rig: Rig,
    *,
    skin_weights: SparseSkinWeights | None = None,
    vertices: NDArray[np.float32] | NDArray[np.float64] | None = None,
    faces: NDArray[np.int32] | NDArray[np.int64] | None = None,
    export_mode: bool = False,
) -> RigValidationReport:
    """Run P3-05 / P3-18 validators and return structured pass/fail report."""
    checks: list[ValidationCheck] = [
        _check_single_root(rig),
        _check_acyclic(rig),
        _check_lr_symmetry(rig),
        _check_bone_lengths(rig, vertices=vertices),
    ]

    if vertices is not None and vertices.shape[0] > 0:
        checks.append(_check_joints_inside_volume(rig, vertices, faces=faces))

    if skin_weights is not None:
        checks.extend(_check_weights_and_islands(rig, skin_weights, faces, export_mode=export_mode))

    passed = all(c.passed for c in checks)
    return RigValidationReport(passed=passed, checks=checks)
