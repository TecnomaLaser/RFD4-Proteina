"""Tests for writing arbitrary coordinate targets into ``C_CRD``.

The point of the module under test is that ``C_CRD`` stops agreeing with
``atom_array.coord``. Nothing in the inference pipeline checks that agreement, so these
tests stand in for the check: they pin down that the intended atoms move by the intended
amount, that no other conditioning is disturbed, and that the ways of getting this wrong
raise rather than quietly producing a structure the model will happily condition on.
"""

import numpy as np
import pytest
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.ml.conditions import C_CRD, C_SEQ
from biotite.structure import AtomArray

import rfproteina.conditions  # noqa: F401  -- register condition columns
from rfproteina.conditions import C_CRDGRP
from rfproteina.utils.target_coords import (
    apply_target_spec,
    retarget_from_structure,
    set_coordinate_targets,
)


def _toy_array(n: int = 6) -> AtomArray:
    """Two glycines' worth of backbone atoms, chain A, res_id 1 and 2."""
    atoms = as_atom_array_plus(AtomArray(n))
    atoms.coord = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    atoms.chain_id = np.array(["A"] * n)
    atoms.res_id = np.repeat([1, 2], n // 2)
    atoms.res_name = np.array(["GLY"] * n)
    atoms.atom_name = np.tile(["N", "CA", "C"], n // 3)
    atoms.element = np.array(["N", "C", "C"] * (n // 3))
    return atoms


def _condition_all(atoms: AtomArray) -> None:
    """Coordinate-condition every atom, the way the stock authoring path would."""
    C_CRD.set_annotation(atoms, atoms.coord.astype(float).copy())
    C_CRDGRP.set_annotation(
        atoms, np.zeros(atoms.array_length(), dtype=int) + C_CRDGRP.KNOWN_ABSOLUTE_COORDS
    )


def test_targets_are_written_without_touching_the_structure() -> None:
    atoms = _toy_array()
    _condition_all(atoms)
    original_coord = atoms.coord.copy()

    indices = np.array([0, 1, 2])
    shift = np.array([5.0, 0.0, 0.0])
    report = set_coordinate_targets(atoms, indices, atoms.coord[indices] + shift)

    written = C_CRD.annotation(atoms, default="generate")
    np.testing.assert_allclose(written[indices], original_coord[indices] + shift)
    # Atoms outside the selection keep their original target...
    np.testing.assert_allclose(written[3:], original_coord[3:])
    # ...and the structure itself is untouched, which is the whole point: C_CRD is now a
    # target geometry rather than a copy of the input.
    np.testing.assert_allclose(atoms.coord, original_coord)
    assert report.n_atoms == 3
    assert report.max_displacement == pytest.approx(5.0)
    assert report.n_newly_conditioned == 0


def test_other_conditions_survive_a_retarget() -> None:
    atoms = _toy_array()
    _condition_all(atoms)
    seq = C_SEQ.annotation(atoms, default="generate").copy()
    seq[:3] = C_SEQ.ground_truth_value(atoms)[:3]
    C_SEQ.set_annotation(atoms, seq)
    before = C_SEQ.annotation(atoms, default="generate").copy()

    set_coordinate_targets(atoms, np.array([0, 1, 2]), atoms.coord[:3] + 3.0)

    np.testing.assert_array_equal(C_SEQ.annotation(atoms, default="generate"), before)


def test_unconditioned_atoms_are_refused_by_default() -> None:
    atoms = _toy_array()
    _condition_all(atoms)
    # Clear the condition on the last three atoms.
    coords = C_CRD.annotation(atoms, default="generate").copy()
    coords[3:] = np.nan
    C_CRD.set_annotation(atoms, coords)
    groups = C_CRDGRP.annotation(atoms, default="generate").copy()
    groups[3:] = C_CRDGRP.UNKNOWN_COORDS
    C_CRDGRP.set_annotation(atoms, groups)

    with pytest.raises(ValueError, match="carry no coordinate condition"):
        set_coordinate_targets(atoms, np.array([2, 3]), np.zeros((2, 3)))


def test_opting_in_widens_the_conditioned_set_and_fixes_the_group() -> None:
    atoms = _toy_array()
    _condition_all(atoms)
    coords = C_CRD.annotation(atoms, default="generate").copy()
    coords[3:] = np.nan
    C_CRD.set_annotation(atoms, coords)
    groups = C_CRDGRP.annotation(atoms, default="generate").copy()
    groups[3:] = C_CRDGRP.UNKNOWN_COORDS
    C_CRDGRP.set_annotation(atoms, groups)

    report = set_coordinate_targets(
        atoms, np.array([3, 4]), np.zeros((2, 3)), allow_new_conditioned_atoms=True
    )

    assert report.n_newly_conditioned == 2
    # Group 0 must track the finite entries of C_CRD exactly, or C_CRDGRP.set_annotation
    # would reject the next edit to this structure.
    finite = np.isfinite(C_CRD.annotation(atoms, default="generate")).all(axis=1)
    groups = C_CRDGRP.annotation(atoms, default="generate")
    np.testing.assert_array_equal(finite, groups == C_CRDGRP.KNOWN_ABSOLUTE_COORDS)
    assert not finite[5]


def test_internal_coordinate_groups_are_refused() -> None:
    atoms = _toy_array()
    _condition_all(atoms)
    coords = C_CRD.annotation(atoms, default="generate").copy()
    coords[3:] = np.nan
    C_CRD.set_annotation(atoms, coords)
    groups = C_CRDGRP.annotation(atoms, default="generate").copy()
    groups[3:] = 1  # an internal-coordinate group
    C_CRDGRP.set_annotation(atoms, groups)

    with pytest.raises(ValueError, match="internal-coordinate group"):
        set_coordinate_targets(
            atoms, np.array([3]), np.zeros((1, 3)), allow_new_conditioned_atoms=True
        )


def test_non_finite_targets_are_refused() -> None:
    atoms = _toy_array()
    _condition_all(atoms)
    targets = atoms.coord[:2].astype(float).copy()
    targets[0, 1] = np.nan

    with pytest.raises(ValueError, match="must be finite"):
        set_coordinate_targets(atoms, np.array([0, 1]), targets)


def test_shape_and_duplicate_guards() -> None:
    atoms = _toy_array()
    _condition_all(atoms)

    with pytest.raises(ValueError, match="shape"):
        set_coordinate_targets(atoms, np.array([0, 1]), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="duplicate"):
        set_coordinate_targets(atoms, np.array([0, 0]), np.zeros((2, 3)))


def test_retarget_from_structure_matches_by_identity_not_order() -> None:
    atoms = _toy_array()
    _condition_all(atoms)

    reference = _toy_array()
    # Reverse the reference and give it a distinct geometry, so a positional match would
    # return the wrong rows.
    reference = reference[::-1]
    reference.coord = reference.coord + np.array([0.0, 0.0, 10.0], dtype=np.float32)

    indices = np.array([0, 2, 4])
    targets, n_unmatched = retarget_from_structure(atoms, indices, as_atom_array_plus(reference))

    np.testing.assert_allclose(targets, atoms.coord[indices] + np.array([0.0, 0.0, 10.0]), atol=1e-5)
    # Three of the reference's six atoms were not selected.
    assert n_unmatched == 3


def test_retarget_from_structure_reports_missing_atoms() -> None:
    atoms = _toy_array()
    _condition_all(atoms)
    reference = as_atom_array_plus(_toy_array()[:3])

    with pytest.raises(ValueError, match="no match in the reference"):
        retarget_from_structure(atoms, np.array([0, 5]), reference)


def test_residue_identity_mismatch_is_refused() -> None:
    """A reference numbered one residue off still matches on (chain, res_id, atom_name).

    Without the identity check it would quietly hand over the neighbouring residue's
    coordinates, which is the failure mode this guard exists for.
    """
    atoms = _toy_array()
    _condition_all(atoms)
    reference = _toy_array()
    reference.res_name = np.array(["ALA"] * reference.array_length())

    with pytest.raises(ValueError, match="Residue identity disagrees"):
        retarget_from_structure(atoms, np.array([0, 1]), as_atom_array_plus(reference))

    targets, _ = retarget_from_structure(
        atoms, np.array([0, 1]), as_atom_array_plus(reference), require_identity=False
    )
    assert targets.shape == (2, 3)


def test_a_target_equal_to_the_structure_is_reported_as_a_no_op() -> None:
    atoms = _toy_array()
    _condition_all(atoms)

    report = apply_target_spec(atoms, [{"select": "sel('A/*/1')", "translate": [0.0, 0.0, 0.0]}])

    assert report.max_displacement == 0.0
    assert "only restates the input" in report.render()


def test_spec_entries_apply_in_order_without_composing() -> None:
    """A later entry overrides an earlier one; shifts are relative to the input structure.

    Both entries below touch CA. The second wins outright rather than stacking on the
    first, because every operation is resolved against ``atom_array.coord`` -- which this
    module never modifies -- and not against the target an earlier entry wrote.
    """
    atoms = _toy_array()
    _condition_all(atoms)
    original = atoms.coord.copy()

    report = apply_target_spec(
        atoms,
        [
            {"select": "sel('A/*/1')", "translate": [1.0, 0.0, 0.0]},
            {"select": "sel('A/*/1/CA')", "translate": [0.0, 2.0, 0.0]},
        ],
    )

    written = C_CRD.annotation(atoms, default="generate")
    # res 1 is atoms 0..2. N and C took the first entry's shift; CA took the second
    # entry's shift alone, measured from the input structure.
    np.testing.assert_allclose(written[0], original[0] + [1.0, 0.0, 0.0])
    np.testing.assert_allclose(written[1], original[1] + [0.0, 2.0, 0.0])
    np.testing.assert_allclose(written[2], original[2] + [1.0, 0.0, 0.0])
    np.testing.assert_allclose(written[3:], original[3:])
    # Three distinct atoms were touched even though two entries ran.
    assert report.n_atoms == 3


def test_empty_selection_is_an_error() -> None:
    atoms = _toy_array()
    _condition_all(atoms)

    with pytest.raises(ValueError, match="matched no atoms"):
        apply_target_spec(atoms, [{"select": "sel('Z')", "translate": [1.0, 0.0, 0.0]}])


def test_entry_needs_exactly_one_operation() -> None:
    atoms = _toy_array()
    _condition_all(atoms)

    with pytest.raises(ValueError, match="exactly one of"):
        apply_target_spec(atoms, [{"select": "sel('A/*/1')"}])
    with pytest.raises(ValueError, match="exactly one of"):
        apply_target_spec(
            atoms,
            [{"select": "sel('A/*/1')", "translate": [1.0, 0.0, 0.0], "coords": [[0.0, 0.0, 0.0]]}],
        )


def test_condition_spec_entry_can_carry_its_own_target(tmp_path) -> None:
    """A `C_CRD` entry with a target writes it, rather than copying the structure.

    This is the first-class form: the condition and the coordinates it should hold are
    declared together in the spec, so no second pass over the written CIF is needed. The
    entries without a target in the same block must still behave as before.
    """
    from rfproteina.inference_utils.condition_spec import _apply_conditions

    atoms = _toy_array()
    original = atoms.coord.copy()
    conditions = {
        "C_CRD": {
            True: [
                {"select": "sel('A/*/1')"},
                {"select": "sel('A/*/2')", "translate": [5.0, 0.0, 0.0]},
            ]
        }
    }
    _apply_conditions(atoms, conditions, atoms.res_id.copy(), tmp_path)

    written = C_CRD.annotation(atoms, default="generate")
    # Residue 1 was conditioned the ordinary way: target equals the structure.
    np.testing.assert_allclose(written[:3], original[:3])
    # Residue 2 carried a target: shifted, while the structure itself is untouched.
    np.testing.assert_allclose(written[3:], original[3:] + [5.0, 0.0, 0.0])
    np.testing.assert_allclose(atoms.coord, original)


def test_condition_spec_target_requires_switching_the_condition_on(tmp_path) -> None:
    from rfproteina.inference_utils.condition_spec import _apply_conditions

    atoms = _toy_array()
    conditions = {"C_CRD": {False: [{"select": "sel('A/*/1')", "translate": [1.0, 0.0, 0.0]}]}}

    with pytest.raises(ValueError, match="only makes sense when switching the condition on"):
        _apply_conditions(atoms, conditions, atoms.res_id.copy(), tmp_path)
