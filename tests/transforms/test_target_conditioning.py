"""Tests for conditioning a structure on coordinates it does not have.

The point of the module under test is that the condition must be allowed to disagree with
``aa.coord``: that disagreement is what partial diffusion relaxes toward. Nothing downstream
notices if it is absent, so the tests pin both the disagreement and the ``C_CRDGRP``
bookkeeping that makes the written target legal.
"""

import numpy as np
import pytest
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.ml.conditions import C_CRD
from biotite.structure import AtomArray

from rfproteina.conditions import C_CRDGRP
from rfproteina.transforms.utils.target_conditioning import (
    apply_reference_targets,
    set_absolute_coordinate_targets,
    translate_absolute_coordinate_targets,
)

_BACKBONE = ("N", "CA", "C", "O")
_RESIDUE_ATOMS = {
    "GLY": _BACKBONE,
    "ALA": (*_BACKBONE, "CB"),
    "SER": (*_BACKBONE, "CB", "OG"),
}


def _structure(residues: list[tuple[int, str]], offset: float = 0.0) -> AtomArray:
    """Two-or-more residue chain A, coordinates laid out so each atom is distinct."""
    names: list[str] = []
    res_names: list[str] = []
    res_ids: list[int] = []
    for res_id, res_name in residues:
        for name in _RESIDUE_ATOMS[res_name]:
            names.append(name)
            res_names.append(res_name)
            res_ids.append(res_id)

    aa = as_atom_array_plus(AtomArray(len(names)))
    aa.atom_name = np.array(names)
    aa.element = np.array([name[0] for name in names])
    aa.res_name = np.array(res_names)
    aa.res_id = np.array(res_ids)
    aa.chain_id[:] = "A"
    aa.set_annotation("molecule_iid", np.zeros(len(aa), dtype=int))
    aa.set_annotation("is_polymer", np.ones(len(aa), dtype=bool))
    aa.set_annotation("atomize", np.zeros(len(aa), dtype=bool))
    aa.coord = (np.arange(len(names) * 3, dtype=np.float32).reshape(len(names), 3) + offset).astype(np.float32)
    return aa


def test_target_is_written_verbatim_and_not_taken_from_the_structure():
    aa = _structure([(1, "GLY"), (2, "ALA")])
    indices = np.array([0, 1])
    targets = np.array([[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]])

    summary = set_absolute_coordinate_targets(aa, indices, targets)
    stored = C_CRD.annotation(aa, default="generate")

    assert np.allclose(stored[indices], targets)
    assert not np.allclose(stored[indices], aa.coord[indices]), "the whole point is the disagreement"
    assert summary.n_atoms == 2
    assert summary.rmsd_to_structure > 0.0


def test_unconditioned_atoms_are_left_unset():
    aa = _structure([(1, "GLY"), (2, "ALA")])

    set_absolute_coordinate_targets(aa, np.array([0]), np.array([[1.0, 2.0, 3.0]]))
    stored = C_CRD.annotation(aa, default="generate")

    assert np.isfinite(stored[0]).all()
    assert np.isnan(stored[1:]).all()


def test_coordinate_group_zero_is_set_exactly_where_a_target_exists():
    """``materialize_internal_coords`` rejects any other arrangement."""
    aa = _structure([(1, "GLY"), (2, "ALA")])
    indices = np.array([0, 2, 4])

    set_absolute_coordinate_targets(aa, indices, np.zeros((3, 3)))
    groups = C_CRDGRP.annotation(aa, default="generate")
    has_target = np.isfinite(C_CRD.annotation(aa, default="generate")).all(axis=1)

    assert np.array_equal(groups == C_CRDGRP.KNOWN_ABSOLUTE_COORDS, has_target)


def test_existing_targets_outside_the_selection_survive():
    aa = _structure([(1, "GLY"), (2, "ALA")])

    set_absolute_coordinate_targets(aa, np.array([0]), np.array([[1.0, 1.0, 1.0]]))
    set_absolute_coordinate_targets(aa, np.array([5]), np.array([[2.0, 2.0, 2.0]]))
    stored = C_CRD.annotation(aa, default="generate")

    assert np.allclose(stored[0], [1.0, 1.0, 1.0])
    assert np.allclose(stored[5], [2.0, 2.0, 2.0])


@pytest.mark.parametrize(
    "indices, coords",
    [
        (np.array([0, 1]), np.zeros((3, 3))),  # shape disagreement
        (np.array([0]), np.array([[np.nan, 0.0, 0.0]])),  # partially unset target
        (np.array([0, 0]), np.zeros((2, 3))),  # repeated index
    ],
)
def test_malformed_targets_are_rejected(indices, coords):
    aa = _structure([(1, "GLY"), (2, "ALA")])

    with pytest.raises(ValueError):
        set_absolute_coordinate_targets(aa, indices, coords)


def test_out_of_range_index_is_rejected():
    aa = _structure([(1, "GLY")])

    with pytest.raises(ValueError, match="out of range"):
        set_absolute_coordinate_targets(aa, np.array([99]), np.zeros((1, 3)))


def test_reference_targets_are_matched_by_chain_residue_and_atom_name():
    structure = _structure([(1, "GLY"), (2, "ALA")], offset=0.0)
    reference = _structure([(1, "GLY"), (2, "ALA")], offset=100.0)

    summary = apply_reference_targets(structure, reference)
    stored = C_CRD.annotation(structure, default="generate")

    assert summary.n_atoms == reference.array_length()
    assert summary.n_reference_unmatched == 0
    assert np.allclose(stored, reference.coord)
    assert summary.rmsd_to_structure == pytest.approx(
        float(np.sqrt(((reference.coord - structure.coord) ** 2).sum(axis=1).mean()))
    )


def test_identity_mismatch_is_refused_by_default_and_waivable():
    structure = _structure([(1, "GLY"), (2, "ALA")])
    reference = _structure([(1, "GLY"), (2, "SER")], offset=100.0)
    # Restrict to the shared backbone so only the identity differs, not the atom set.
    shared = np.isin(reference.atom_name, _BACKBONE)

    with pytest.raises(ValueError, match="identity disagrees"):
        apply_reference_targets(structure, reference[shared])

    summary = apply_reference_targets(structure, reference[shared], require_identity=False)
    assert summary.n_atoms == int(shared.sum())


def test_incomplete_coverage_is_refused_by_default():
    """Conditioning part of a motif silently changes what is being asked for."""
    structure = _structure([(1, "GLY")])
    reference = _structure([(1, "GLY"), (2, "GLY")], offset=100.0)

    with pytest.raises(ValueError, match="no counterpart"):
        apply_reference_targets(structure, reference)

    summary = apply_reference_targets(structure, reference, require_full_coverage=False)
    assert summary.n_atoms == len(_RESIDUE_ATOMS["GLY"])
    assert summary.n_reference_unmatched == len(_RESIDUE_ATOMS["GLY"])


def test_selection_restricts_which_atoms_may_be_conditioned():
    structure = _structure([(1, "GLY"), (2, "ALA")])
    reference = _structure([(1, "GLY"), (2, "ALA")], offset=100.0)
    only_first_residue = structure.res_id == 1

    summary = apply_reference_targets(structure, reference, selection=only_first_residue, require_full_coverage=False)
    stored = C_CRD.annotation(structure, default="generate")

    assert summary.n_atoms == len(_RESIDUE_ATOMS["GLY"])
    assert np.isfinite(stored[structure.res_id == 1]).all()
    assert np.isnan(stored[structure.res_id == 2]).all()


def test_no_overlap_raises_rather_than_writing_nothing():
    structure = _structure([(1, "GLY")])
    reference = _structure([(5, "GLY")], offset=100.0)

    with pytest.raises(ValueError, match="No atoms matched"):
        apply_reference_targets(structure, reference, require_full_coverage=False)


def test_targets_equal_to_the_structure_are_reported_as_a_no_op():
    """A zero displacement means the condition only restates the structure."""
    structure = _structure([(1, "GLY")])
    reference = _structure([(1, "GLY")])

    summary = apply_reference_targets(structure, reference)

    assert summary.rmsd_to_structure == pytest.approx(0.0)
    assert summary.max_displacement == pytest.approx(0.0)


def test_internal_coordinate_groups_are_refused():
    """Absolute and internal conditioning are alternatives; overwriting would discard C_INTCRD."""
    structure = _structure([(1, "GLY"), (2, "ALA")])
    groups = C_CRDGRP.annotation(structure, default="generate").copy()
    groups[structure.res_id == 1] = 1
    C_CRDGRP.set_annotation(structure, groups)

    with pytest.raises(ValueError, match="internal-coordinate group"):
        set_absolute_coordinate_targets(
            structure,
            np.flatnonzero(structure.res_id == 1),
            np.zeros((int((structure.res_id == 1).sum()), 3)),
        )

    # Nothing was written, and the internal group survives.
    assert np.isnan(C_CRD.annotation(structure, default="generate")).all()
    assert C_CRDGRP.is_internal(structure)[structure.res_id == 1].all()


def test_widening_the_conditioned_set_is_reported_and_can_be_refused():
    structure = _structure([(1, "GLY"), (2, "ALA")])
    first = np.flatnonzero(structure.res_id == 1)

    summary = set_absolute_coordinate_targets(structure, first, np.zeros((first.size, 3)))
    assert summary.n_newly_conditioned == first.size

    # Rewriting the same atoms moves a motif rather than widening the set.
    moved = set_absolute_coordinate_targets(structure, first, np.ones((first.size, 3)), allow_widening=False)
    assert moved.n_newly_conditioned == 0

    second = np.flatnonzero(structure.res_id == 2)
    with pytest.raises(ValueError, match="widen the conditioned set"):
        set_absolute_coordinate_targets(structure, second, np.zeros((second.size, 3)), allow_widening=False)


def test_translate_offsets_the_structures_own_coordinates():
    structure = _structure([(1, "GLY")])
    indices = np.arange(structure.array_length())
    original = structure.coord.copy()

    summary = translate_absolute_coordinate_targets(structure, indices, np.array([0.0, 0.0, 5.0]))
    stored = C_CRD.annotation(structure, default="generate")

    assert np.allclose(stored, original + np.array([0.0, 0.0, 5.0]))
    assert np.allclose(structure.coord, original)  # the structure itself is untouched
    assert summary.max_displacement == pytest.approx(5.0)
    assert summary.rmsd_to_structure == pytest.approx(5.0)


def test_translate_rejects_a_non_finite_offset():
    structure = _structure([(1, "GLY")])
    with pytest.raises(ValueError, match="finite"):
        translate_absolute_coordinate_targets(structure, np.arange(4), np.array([np.nan, 0.0, 0.0]))
