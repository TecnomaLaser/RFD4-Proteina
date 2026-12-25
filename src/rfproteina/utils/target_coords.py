"""Write arbitrary absolute coordinate targets into ``C_CRD``.

The stock authoring path copies conditioning targets off the input structure:
:py:func:`~rfproteina.transforms.utils.conditioning_utils.set_absolute_coordinate_conditioning`
sets ``C_CRD[i] = atom_array.coord[i]``, and the ``condition_spec`` format exposes
``C_CRD`` as a boolean presence flag on top of it. So the condition can only ever say
"keep this atom where it already is".

``C_CRD`` is not a mask, though. It is an ``(n_atoms, 3)`` float payload, read straight
out of the batch by
:py:class:`~rfproteina.nn.feature_factory.ConditionalAtom37NanometersCoorsSeqFeat`
with no fallback to ``atom_array.coord``. Whatever is written there is what the model
conditions on. This module writes a *target* geometry into it that need not be the
input's own, so the scaffold is built toward a specified arrangement rather than the
one the input happens to have.

Three facts about the surrounding machinery shape what this module has to do.

1. **Nothing pins the conditioned atoms.** They are integrated from noise like every
   other emitted token; the target reaches the model purely as an input feature. The
   design follows the target only to the extent the model chooses to.
2. **The mismatch is silent at inference.**
   ``check_conditioning_annotation_matches_ground_truth`` is the one check that would
   compare ``C_CRD`` against the live coordinates, and it returns early when
   ``is_inference``. ``CenterOnCoordinateConditionedAtoms`` computes its centroid from
   the live coordinates and shifts ``C_CRD`` by the same offset, so the centering
   invariant passes as well. Nothing downstream will object to a displaced target, so
   this module reports the mismatch it creates rather than relying on the pipeline.
3. **Only the conditioned *set* is validated, not its values.**
   ``C_CRDGRP.set_annotation`` requires group 0 to match the finite entries of
   ``C_CRD`` exactly. Rewriting values at already-conditioned atoms leaves that
   membership untouched; conditioning an atom that was not conditioned before changes
   it, and the group annotation has to be rewritten in the same breath.

Because the model's frame is set by the centroid of the conditioned atoms, a rigid
displacement of *every* conditioned atom is very nearly a no-op -- the centering
transform absorbs it. A displacement is only meaningful relative to the rest of the
conditioned geometry, so retarget a subset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from atomworks.io.utils.atom_array_plus import AtomArrayPlus, as_atom_array_plus
from atomworks.io.utils.io_utils import to_cif_file
from atomworks.ml.conditions import C_CRD

import rfproteina.conditions  # noqa: F401  -- register condition columns before any parse
from rfproteina.conditions import C_CRDGRP
from rfproteina.inference_utils.condition_spec import load_condition_spec_inputs
from rfproteina.utils.ddp import RankedLogger
from rfproteina.utils.mask_spec import resolve_mask

logger = RankedLogger(__name__, rank_zero_only=True)

__all__ = [
    "RetargetReport",
    "apply_target_spec",
    "resolve_targets_for_entry",
    "retarget_from_structure",
    "set_coordinate_targets",
    "write_retargeted_cif",
]


@dataclass
class RetargetReport:
    """What one retargeting actually did, in the units the user cares about."""

    n_atoms: int = 0
    n_newly_conditioned: int = 0
    max_displacement: float = 0.0
    mean_displacement: float = 0.0
    rms_displacement: float = 0.0
    n_reference_unmatched: int = 0
    per_selection: list[dict[str, Any]] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"retargeted {self.n_atoms} atoms "
            f"({self.n_newly_conditioned} newly coordinate-conditioned)",
            f"  displacement from the input structure: "
            f"max {self.max_displacement:.3f} A, mean {self.mean_displacement:.3f} A, "
            f"rms {self.rms_displacement:.3f} A",
        ]
        for entry in self.per_selection:
            lines.append(
                f"  {entry['select']}: {entry['n_atoms']} atoms, "
                f"max {entry['max_displacement']:.3f} A ({entry['op']})"
            )
        if self.n_reference_unmatched:
            lines.append(
                f"  {self.n_reference_unmatched} reference atom(s) had no counterpart in the "
                f"selection and were ignored."
            )
        if self.max_displacement > 0:
            lines.append(
                "  NOTE: C_CRD no longer equals atom_array.coord at these atoms. That mismatch "
                "is deliberate and is NOT checked at inference."
            )
        else:
            lines.append(
                "  WARNING: every written target equals the structure's own coordinate, so this "
                "condition only restates the input and asks the model for no change."
            )
        return "\n".join(lines)


def _displacement_stats(delta: np.ndarray) -> tuple[float, float, float]:
    if delta.size == 0:
        return 0.0, 0.0, 0.0
    norms = np.linalg.norm(delta, axis=-1)
    return (
        float(norms.max()),
        float(norms.mean()),
        float(np.sqrt((norms**2).mean())),
    )


def set_coordinate_targets(
    atom_array: AtomArrayPlus,
    indices: np.ndarray,
    targets: np.ndarray,
    *,
    allow_new_conditioned_atoms: bool = False,
) -> RetargetReport:
    """Write ``targets`` into ``C_CRD`` at ``indices``, in place.

    This is the value-writing counterpart to
    :py:func:`~rfproteina.transforms.utils.conditioning_utils.set_absolute_coordinate_conditioning`,
    which can only copy ``atom_array.coord``.

    Args:
        atom_array: Structure to modify in place.
        indices: Atom indices to retarget.
        targets: ``(len(indices), 3)`` absolute coordinates in Angstrom, in the input
            structure's own frame. The pipeline re-centers them along with the
            coordinates, so they do not need pre-centering.
        allow_new_conditioned_atoms: Permit conditioning atoms that carried no
            coordinate condition before. This changes which atoms are conditioned, so
            ``C_CRDGRP`` group-0 membership is rewritten to match. Off by default: for
            an existing annotated CIF, a selection that lands on unconditioned atoms is
            usually a selection mistake rather than an intent to widen the condition.

    Returns:
        A :py:class:`RetargetReport` describing the write.

    Raises:
        ValueError: If shapes disagree, targets are not finite, the selection touches
            an internal-coordinate group, or it touches unconditioned atoms without
            ``allow_new_conditioned_atoms``.
    """
    indices = np.asarray(indices, dtype=int).ravel()
    targets = np.asarray(targets, dtype=float)
    if targets.shape != (indices.size, 3):
        raise ValueError(
            f"targets must have shape ({indices.size}, 3) to match the selection, got {targets.shape}."
        )
    if indices.size == 0:
        return RetargetReport()
    if not np.isfinite(targets).all():
        raise ValueError(
            "Coordinate targets must be finite. A NaN entry would clear the condition at that "
            "atom rather than move it; drop the atom from the selection instead."
        )
    if indices.min() < 0 or indices.max() >= atom_array.array_length():
        raise ValueError("Selection contains atom indices outside the structure.")
    if np.unique(indices).size != indices.size:
        raise ValueError("Selection contains duplicate atom indices.")

    # An atom in an internal-coordinate group is conditioned on relative geometry that
    # `MaterializeInternalCoords` derives from the live coordinates. Writing an absolute
    # target there would mean two conditions on one atom, so refuse rather than guess
    # which one was meant.
    internal = C_CRDGRP.is_internal(atom_array)
    if internal[indices].any():
        offenders = np.flatnonzero(internal[indices])
        raise ValueError(
            f"{offenders.size} selected atoms belong to an internal-coordinate group "
            f"(C_CRDGRP > 0). Absolute targets and internal-coordinate conditioning are "
            f"alternatives, not layers. Move the region to absolute conditioning first, or "
            f"exclude it from the selection."
        )

    coords = C_CRD.annotation(atom_array, default="generate").copy()
    was_conditioned = np.isfinite(coords).all(axis=1)
    newly = indices[~was_conditioned[indices]]
    if newly.size and not allow_new_conditioned_atoms:
        raise ValueError(
            f"{newly.size} of {indices.size} selected atoms carry no coordinate condition, so a "
            f"target would widen the conditioned set rather than move it. Pass "
            f"allow_new_conditioned_atoms=True if that is intended, or narrow the selection "
            f"(first offending atom index: {int(newly[0])})."
        )

    delta = targets - atom_array.coord[indices]
    coords[indices] = targets
    C_CRD.set_annotation(atom_array, coords)

    if newly.size:
        # C_CRDGRP.set_annotation enforces that group 0 is exactly the finite entries of
        # C_CRD, and it reads the C_CRD we just wrote -- so this has to follow the write,
        # not precede it. Saved internal targets in groups whose membership this changes
        # are discarded rather than left pointing at a stale arrangement.
        groups = C_CRDGRP.annotation(atom_array, default="generate").copy()
        groups[newly] = C_CRDGRP.KNOWN_ABSOLUTE_COORDS
        C_CRDGRP.set_annotation(atom_array, groups, on_internal_coord_mismatch="clear")

    _assert_consistent(atom_array)

    max_d, mean_d, rms_d = _displacement_stats(delta)
    return RetargetReport(
        n_atoms=int(indices.size),
        n_newly_conditioned=int(newly.size),
        max_displacement=max_d,
        mean_displacement=mean_d,
        rms_displacement=rms_d,
    )


def _assert_consistent(atom_array: AtomArrayPlus) -> None:
    """Re-check the one invariant the inference pipeline does not re-check for us."""
    coords = C_CRD.annotation(atom_array, default="generate")
    finite = np.isfinite(coords)
    per_atom_all = finite.all(axis=1)
    per_atom_any = finite.any(axis=1)
    if not np.array_equal(per_atom_all, per_atom_any):
        raise ValueError(
            "C_CRD has atoms with a partially finite target. The feature's mask is derived "
            "with `.any()` while the group check uses `.all()`, so such an atom is conditioned "
            "on a coordinate containing NaN."
        )
    groups = C_CRDGRP.annotation(atom_array, default="generate")
    if not np.array_equal(per_atom_all, groups == C_CRDGRP.KNOWN_ABSOLUTE_COORDS):
        raise ValueError(
            "C_CRDGRP group 0 no longer matches the finite entries of C_CRD. This should have "
            "been repaired alongside the target write; the structure is not safe to save."
        )


def retarget_from_structure(
    atom_array: AtomArrayPlus,
    indices: np.ndarray,
    reference: AtomArrayPlus,
    *,
    match_on: tuple[str, ...] = ("chain_id", "res_id", "atom_name"),
    require_identity: bool = True,
) -> tuple[np.ndarray, int]:
    """Return targets for ``indices`` read off ``reference`` by atom identity.

    Matches on ``match_on`` rather than position, so the reference may be a different
    length and in a different order. The reference's own frame is used as-is: it is a
    target geometry, not something to superpose.

    Args:
        atom_array: Structure being retargeted.
        indices: Atom indices whose targets to resolve.
        reference: Structure carrying the target geometry.
        match_on: Annotations used to pair atoms.
        require_identity: Also require ``res_name`` to agree on every matched pair. Keep
            this on unless the reference deliberately carries different identities: a
            reference whose numbering has shifted by a residue still matches on
            ``(chain_id, res_id, atom_name)`` and would silently supply the neighbour's
            coordinates.

    Returns:
        ``(targets, n_reference_unmatched)`` -- the targets in the order of ``indices``,
        and how many reference atoms found no counterpart in the selection. The latter is
        reported rather than raised: a reference may legitimately be a whole structure
        while the selection is one fragment, so a nonzero count is only a warning sign
        when the reference was meant to be exactly the motif.

    Raises:
        ValueError: If a selected atom has no match or more than one in the reference, or
            if ``require_identity`` and a matched pair disagrees on ``res_name``.
    """

    def keys(arr: AtomArrayPlus, idx: np.ndarray | None = None) -> np.ndarray:
        cols = []
        for name in match_on:
            values = arr.get_annotation(name)
            cols.append((values if idx is None else values[idx]).astype(str))
        return np.array(["\x1f".join(parts) for parts in zip(*cols, strict=True)], dtype=object)

    want = keys(atom_array, indices)
    have = keys(reference)
    lookup: dict[str, list[int]] = {}
    for position, key in enumerate(have):
        lookup.setdefault(key, []).append(position)

    missing = [k for k in want if k not in lookup]
    if missing:
        raise ValueError(
            f"{len(missing)} selected atoms have no match in the reference structure on "
            f"{match_on}. First: {missing[0].replace(chr(31), '/')}.\n"
            "Two mismatches account for most of these. A generated or predicted structure is "
            "numbered over the realized design (every linker residue included), while a spec's "
            "input CIF is numbered over the collapsed motif, so res_id means different things in "
            "the two files -- renumber the reference into the input's numbering first. And model "
            "output carries heavy atoms only, so a selection that includes hydrogens will never "
            "match; exclude them from the selection."
        )
    ambiguous = [k for k in want if len(lookup[k]) > 1]
    if ambiguous:
        raise ValueError(
            f"{len(ambiguous)} selected atoms match more than one reference atom on {match_on}. "
            f"First: {ambiguous[0].replace(chr(31), '/')}. Narrow `match_on` or de-duplicate the "
            f"reference."
        )

    if require_identity:
        mismatched = []
        for position, key in zip(indices, want, strict=True):
            ref_index = lookup[key][0]
            if str(atom_array.res_name[position]) != str(reference.res_name[ref_index]):
                mismatched.append(
                    f"{key.replace(chr(31), '/')}: structure has "
                    f"{atom_array.res_name[position]}, reference has {reference.res_name[ref_index]}"
                )
        if mismatched:
            raise ValueError(
                f"Residue identity disagrees between structure and reference at "
                f"{len(mismatched)} atom(s): {'; '.join(mismatched[:5])}. A reference whose "
                f"numbering has shifted still matches on {match_on}, so this usually means the "
                f"wrong residues are being read. Pass require_identity=False only if the "
                f"reference is meant to carry different identities."
            )

    n_unmatched = len(set(have) - set(want))
    return np.array([reference.coord[lookup[k][0]] for k in want], dtype=float), n_unmatched


def resolve_targets_for_entry(
    atom_array: AtomArrayPlus,
    indices: np.ndarray,
    entry: dict[str, Any],
    *,
    spec_dir: Path = Path("."),
) -> tuple[np.ndarray, str, int]:
    """Public entry point for resolving one spec entry's target operation.

    Used by ``condition_spec`` so that a ``C_CRD`` declaration can carry its own target
    coordinates, rather than requiring a second pass over the written CIF.
    """
    return _targets_for_entry(atom_array, indices, entry, spec_dir=spec_dir)


def _targets_for_entry(
    atom_array: AtomArrayPlus,
    indices: np.ndarray,
    entry: dict[str, Any],
    *,
    spec_dir: Path,
) -> tuple[np.ndarray, str, int]:
    """Resolve one spec entry's operation into explicit targets.

    Returns ``(targets, description, n_reference_unmatched)``.
    """
    ops = [k for k in ("translate", "coords", "from_structure") if k in entry]
    if len(ops) != 1:
        raise ValueError(
            f"Each target entry needs exactly one of translate / coords / from_structure; "
            f"got {ops or 'none'} for select {entry.get('select')!r}."
        )
    op = ops[0]
    current = atom_array.coord[indices]
    if not np.isfinite(current).all():
        raise ValueError(
            f"Selection {entry['select']!r} includes atoms with non-finite input coordinates, so "
            f"their target cannot be derived from the structure. Use explicit `coords`."
        )

    if op == "translate":
        shift = np.asarray(entry["translate"], dtype=float)
        if shift.shape != (3,):
            raise ValueError(f"translate must be three numbers, got {entry['translate']!r}.")
        return current + shift, f"translate {shift.tolist()}", 0

    if op == "coords":
        targets = np.asarray(entry["coords"], dtype=float)
        if targets.ndim == 1:
            targets = targets[None, :]
        if targets.shape == (1, 3) and indices.size != 1:
            raise ValueError(
                f"`coords` gives one position but selection {entry['select']!r} matched "
                f"{indices.size} atoms. Give one row per atom, or use `translate` for a rigid move."
            )
        return targets, "explicit coords", 0

    ref_path = Path(entry["from_structure"])
    if not ref_path.is_absolute():
        ref_path = (spec_dir / ref_path).resolve()
    reference = load_condition_spec_inputs([ref_path], as_annotated_cif=True)
    match_on = tuple(entry.get("match_on", ("chain_id", "res_id", "atom_name")))

    # `read: condition` takes the reference's own C_CRD instead of its coordinates. This is
    # what the re-optimization loop needs: a generated design carries the geometry it was
    # conditioned on in C_CRD, in its own numbering, while its coordinates are where the
    # design actually went. Writing a prediction's target from the design's *coordinates*
    # would ask for the design, not for the motif it was built to.
    read = entry.get("read", "coord")
    if read not in ("coord", "condition"):
        raise ValueError(f"`read` must be 'coord' or 'condition', got {read!r}.")
    if read == "condition":
        payload = C_CRD.annotation(reference, default="generate")
        conditioned = np.isfinite(payload).all(axis=1)
        if not conditioned.any():
            raise ValueError(
                f"{ref_path.name} carries no coordinate conditioning, so there is no target to "
                f"read from it. Use `read: coord` to take its coordinates instead."
            )
        reference = reference[conditioned].copy()
        reference.coord = payload[conditioned].astype(np.float32)
    targets, n_unmatched = retarget_from_structure(
        atom_array,
        indices,
        reference,
        match_on=match_on,
        require_identity=bool(entry.get("require_identity", True)),
    )
    return targets, f"from_structure {ref_path.name} ({read})", n_unmatched


def apply_target_spec(
    atom_array: AtomArrayPlus,
    entries: list[dict[str, Any]],
    *,
    spec_dir: Path = Path("."),
    allow_new_conditioned_atoms: bool = False,
) -> RetargetReport:
    """Apply every entry of a ``targets:`` list to ``atom_array`` in place.

    Entries are applied in declaration order, so a later entry overrides an earlier one
    on any atom they share -- the same last-write-wins rule ``condition_spec`` uses.

    Every operation is resolved against the **input structure's** coordinates, not
    against the target written by an earlier entry, so overlapping entries do not
    compose: two ``translate`` entries over the same atom leave it displaced by the
    second shift alone. ``translate`` therefore always means "this far from where the
    atom sits in the input", whatever else the spec says, which keeps a spec readable
    without tracing it in order.
    """
    total = RetargetReport()
    deltas: list[np.ndarray] = []
    touched: set[int] = set()

    for entry in entries:
        if "select" not in entry:
            raise ValueError(f"Every target entry needs a `select` field; got {sorted(entry)}.")
        mask = resolve_mask(atom_array, entry["select"])
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            raise ValueError(
                f"Selection {entry['select']!r} matched no atoms. An empty selection silently "
                f"retargets nothing, so it is treated as an error."
            )
        targets, op, n_unmatched = _targets_for_entry(atom_array, indices, entry, spec_dir=spec_dir)
        delta = targets - atom_array.coord[indices]
        report = set_coordinate_targets(
            atom_array,
            indices,
            targets,
            allow_new_conditioned_atoms=allow_new_conditioned_atoms,
        )
        deltas.append(delta)
        touched.update(indices.tolist())
        total.n_newly_conditioned += report.n_newly_conditioned
        total.n_reference_unmatched += n_unmatched
        total.per_selection.append(
            {
                "select": entry["select"],
                "op": op,
                "n_atoms": report.n_atoms,
                "max_displacement": report.max_displacement,
            }
        )

    total.n_atoms = len(touched)
    if deltas:
        stacked = np.concatenate(deltas, axis=0)
        total.max_displacement, total.mean_displacement, total.rms_displacement = _displacement_stats(stacked)
    return total


def load_target_spec(path: str | PathLike) -> dict[str, Any]:
    """Load a target spec (YAML or JSON, by extension)."""
    path = Path(path)
    with open(path) as handle:
        return json.load(handle) if path.suffix == ".json" else yaml.safe_load(handle)


def write_retargeted_cif(
    input_path: str | PathLike,
    output_path: str | PathLike,
    entries: list[dict[str, Any]],
    *,
    spec_dir: Path | None = None,
    allow_new_conditioned_atoms: bool = False,
) -> tuple[Path, RetargetReport]:
    """Read an annotated CIF, apply ``entries``, and write the result.

    The input is loaded with existing conditions intact, so everything the original
    carried -- sequence conditioning, index groups, hotspots, burial -- survives
    untouched. Only ``C_CRD`` (and ``C_CRDGRP``, when the conditioned set changes) is
    rewritten.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    atom_array = as_atom_array_plus(load_condition_spec_inputs([input_path], as_annotated_cif=True))

    report = apply_target_spec(
        atom_array,
        entries,
        spec_dir=spec_dir if spec_dir is not None else input_path.parent,
        allow_new_conditioned_atoms=allow_new_conditioned_atoms,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    to_cif_file(atom_array, output_path, save_standard_annotations=True, chain_disambiguation="chain_iid")
    logger.info(f"\n--- target_coords: {output_path.name} ---\n{report.render()}")
    return output_path, report
