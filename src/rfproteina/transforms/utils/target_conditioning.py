"""Write chosen target coordinates into absolute coordinate conditioning.

:py:func:`~rfproteina.transforms.utils.conditioning_utils.set_absolute_coordinate_conditioning`
copies ``atom_array.coord``, so the condition can only ever restate geometry the structure
already has. Re-optimising an input geometry needs the opposite: a condition carrying
coordinates the structure does *not* have -- the motif where it ought to be, written onto a
structure whose motif has moved, such as an unbiased refold. Partial diffusion then relaxes
that structure toward the stated geometry instead of its own.

``condition_coordinate_1_atom`` is an ``(N, 3)`` float array, not a mask and not a view of
``aa.coord``, and featurization reads the annotation rather than re-deriving it from the
structure (``ConditionalAtom37NanometersCoorsSeqFeat`` in ``rfproteina/nn/feature_factory.py``
reads ``batch[C_CRD.full_name]`` and takes its mask from which values are finite). So an
arbitrary target written here is what the model conditions on.

Two things this module exists to get right:

- ``C_CRDGRP`` must label every atom carrying a finite absolute target as group 0, or
  ``materialize_internal_coords`` raises "Absolute coordinate targets must exist exactly on
  coordinate group 0". The group annotation is therefore re-derived *after* the coordinates are
  written, which is what the error in ``rfproteina/conditions.py`` means by "modify ``C_CRD``
  first".
- Nothing downstream notices that the target disagrees with ``aa.coord``.
  ``check_coordinates_not_nan`` validates ``coords`` wherever ``C_CRD`` is finite, so a
  structure keeping its own drifted coordinates passes silently. A displacement summary is
  returned so the disagreement is visible and deliberate rather than assumed.
"""

from dataclasses import dataclass

import numpy as np
from atomworks.ml.conditions import C_CRD
from biotite.structure.atoms import AtomArray

from rfproteina.conditions import C_CRDGRP
from rfproteina.utils.ddp import RankedLogger

logger = RankedLogger(__name__, rank_zero_only=True)

#: Fields matched when pairing a structure's atoms with a reference's.
DEFAULT_MATCH_FIELDS = ("chain_id", "res_id", "atom_name")


@dataclass(frozen=True)
class TargetSummary:
    """What a target write asked for, so the caller can see it is asking for a change.

    Attributes:
        n_atoms: Atoms whose absolute coordinate target was written.
        rmsd_to_structure: RMS displacement between the written targets and the structure's own
            coordinates at those atoms. Zero means the condition only restates the structure, so
            partial diffusion has nothing to pull toward.
        max_displacement: Largest single-atom displacement, in Angstroms.
        n_reference_unmatched: Reference atoms that found no counterpart in the structure.
    """

    n_atoms: int
    rmsd_to_structure: float
    max_displacement: float
    n_reference_unmatched: int

    def __str__(self) -> str:
        return (
            f"{self.n_atoms} atom(s) conditioned; targets sit {self.rmsd_to_structure:.2f} A RMS "
            f"(max {self.max_displacement:.2f} A) from the structure's own coordinates; "
            f"{self.n_reference_unmatched} reference atom(s) unmatched"
        )


def set_absolute_coordinate_targets(
    atom_array: AtomArray,
    indices: np.ndarray,
    coords: np.ndarray,
) -> TargetSummary:
    """Condition the given atoms on supplied coordinates rather than their own.

    The sibling of ``set_absolute_coordinate_conditioning`` that does not read
    ``atom_array.coord``. Existing targets outside ``indices`` are preserved.

    Args:
        atom_array: Structure to annotate, edited in place.
        indices: Atom indices to condition. Shape: [k].
        coords: Target coordinates in Angstroms, in the order of ``indices``. Shape: [k, 3].

    Returns:
        A :py:class:`TargetSummary` describing what was written.

    Raises:
        ValueError: If the shapes disagree, a target is not finite, or an index is out of range.
    """
    indices = np.asarray(indices, dtype=int).reshape(-1)
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (indices.size, 3):
        raise ValueError(f"Expected coords of shape {(indices.size, 3)}, got {coords.shape}.")
    if indices.size and (indices.min() < 0 or indices.max() >= atom_array.array_length()):
        raise ValueError("Atom indices out of range for this structure.")
    if not np.isfinite(coords).all():
        raise ValueError(
            "Absolute coordinate targets must be entirely finite; a partially unset target is "
            "rejected downstream by materialize_internal_coords."
        )
    if indices.size != np.unique(indices).size:
        raise ValueError("Repeated atom indices would make the written target order-dependent.")

    displacement = np.linalg.norm(coords - atom_array.coord[indices], axis=1) if indices.size else np.zeros(0)

    targets = C_CRD.annotation(atom_array, default="generate").copy()
    targets[indices] = coords
    C_CRD.set_annotation(atom_array, targets)

    # Re-derive the group labels now that the coordinates are in place: the default infers
    # group 0 exactly where C_CRD is finite, which is the invariant the model checks.
    groups = C_CRDGRP.annotation(atom_array, default="generate").copy()
    groups[indices] = C_CRDGRP.default_annotation(atom_array)[indices]
    C_CRDGRP.set_annotation(atom_array, groups, on_internal_coord_mismatch="clear")

    return TargetSummary(
        n_atoms=int(indices.size),
        rmsd_to_structure=float(np.sqrt((displacement**2).mean())) if indices.size else 0.0,
        max_displacement=float(displacement.max()) if indices.size else 0.0,
        n_reference_unmatched=0,
    )


def _match_key(array: AtomArray, fields: tuple[str, ...]) -> dict[tuple, int]:
    """Map each atom's identity tuple to its index, rejecting duplicates."""
    columns = [np.asarray(array.get_annotation(f) if f != "coord" else array.coord) for f in fields]
    keys: dict[tuple, int] = {}
    for i, key in enumerate(zip(*columns, strict=True)):
        key = tuple(key)
        if key in keys:
            raise ValueError(
                f"Atoms {keys[key]} and {i} share the identity {key}; matching on {fields} is "
                f"ambiguous for this structure. Add a field, or select a single chain first."
            )
        keys[key] = i
    return keys


def apply_reference_targets(
    atom_array: AtomArray,
    reference: AtomArray,
    selection: np.ndarray | None = None,
    match_fields: tuple[str, ...] = DEFAULT_MATCH_FIELDS,
    require_identity: bool = True,
    require_full_coverage: bool = True,
) -> TargetSummary:
    """Condition a structure on a reference's coordinates for every atom they share.

    The intended reference is the starting motif renumbered into the structure's own numbering,
    which makes ``(chain_id, res_id, atom_name)`` an exact key.

    Args:
        atom_array: Structure to annotate, edited in place.
        reference: Structure carrying the target coordinates.
        selection: Optional boolean mask or index array restricting which of ``atom_array``'s
            atoms may be conditioned. Defaults to all of them.
        match_fields: Annotation names used to pair atoms. Defaults to
            :py:data:`DEFAULT_MATCH_FIELDS`.
        require_identity: Require ``res_name`` to agree on every matched pair. Keep this on
            unless the reference deliberately carries different identities.
        require_full_coverage: Raise if any reference atom finds no counterpart, rather than
            silently conditioning part of the motif.

    Returns:
        A :py:class:`TargetSummary` describing what was written.

    Raises:
        ValueError: On an ambiguous key, a residue-identity mismatch, incomplete coverage when
            required, or no matched atoms at all.
    """
    structure_keys = _match_key(atom_array, match_fields)
    reference_keys = _match_key(reference, match_fields)

    if selection is None:
        allowed = np.ones(atom_array.array_length(), dtype=bool)
    else:
        selection = np.asarray(selection)
        allowed = (
            selection.astype(bool)
            if selection.dtype == bool
            else np.isin(np.arange(atom_array.array_length()), selection)
        )

    indices: list[int] = []
    coords: list[np.ndarray] = []
    unmatched: list[tuple] = []
    mismatched: list[str] = []
    for key, ref_index in reference_keys.items():
        index = structure_keys.get(key)
        if index is None or not allowed[index]:
            unmatched.append(key)
            continue
        if require_identity and atom_array.res_name[index] != reference.res_name[ref_index]:
            mismatched.append(
                f"{key}: structure has {atom_array.res_name[index]}, reference has {reference.res_name[ref_index]}"
            )
            continue
        indices.append(index)
        coords.append(reference.coord[ref_index])

    if mismatched:
        raise ValueError(
            "Residue identity disagrees between structure and reference at "
            f"{len(mismatched)} atom(s): "
            + "; ".join(mismatched[:5])
            + ". Pass require_identity=False only if that is intended."
        )
    if require_full_coverage and unmatched:
        raise ValueError(
            f"{len(unmatched)} reference atom(s) have no counterpart in the structure, e.g. "
            f"{unmatched[:5]}. Conditioning on part of a motif changes what is being asked for; "
            f"pass require_full_coverage=False to accept it."
        )
    if not indices:
        raise ValueError("No atoms matched between structure and reference; nothing was conditioned.")

    summary = set_absolute_coordinate_targets(atom_array, np.asarray(indices), np.asarray(coords))
    summary = TargetSummary(
        n_atoms=summary.n_atoms,
        rmsd_to_structure=summary.rmsd_to_structure,
        max_displacement=summary.max_displacement,
        n_reference_unmatched=len(unmatched),
    )
    if summary.rmsd_to_structure == 0.0:
        logger.warning(
            "The written targets equal the structure's own coordinates, so the condition only "
            "restates the structure and partial diffusion has nothing to relax toward."
        )
    return summary
