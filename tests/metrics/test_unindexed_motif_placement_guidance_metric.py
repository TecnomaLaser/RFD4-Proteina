"""Unit tests for the unindexed-motif placement guidance metric.

The behaviour that matters is the token bookkeeping: the conditioned placement is read off the
*unindexed* token while the gradient must land on the *generated* token it was mapped onto. A
metric that read both from the same row would look correct on a cost value and quietly push
nothing, because unindexed tokens are masked out of the delta downstream.
"""

import pytest
import torch
from atomworks.ml.conditions import C_CRD

from rfproteina.metrics.unindexed_motif_placement_guidance_metric import (
    ANGSTROM_PER_NM,
    CA_ATOM37_INDEX,
    UnindexedMotifPlacementMetric,
)

N_TOKENS = 6
N_VALID = 4


def _batch(n_valid: int = N_VALID, n_tokens: int = N_TOKENS) -> dict[str, torch.Tensor]:
    """A one-sample batch with `n_valid` valid tokens and no coordinate conditioning set."""
    padding_mask = torch.zeros(1, n_tokens, dtype=torch.bool)
    padding_mask[:, :n_valid] = True
    conditioned = torch.full((1, n_tokens, 37, 3), float("nan"))
    return {"padding_mask": padding_mask, C_CRD.full_name: conditioned}


def _bb_ca(n_tokens: int = N_TOKENS) -> torch.Tensor:
    return torch.zeros(1, n_tokens, 3, requires_grad=True)


def test_cost_is_squared_distance_from_generated_token_to_conditioned_placement():
    batch = _batch()
    # Unindexed token 2 is conditioned 10 A = 1 nm along x; it was inserted onto generated token 0.
    batch[C_CRD.full_name][0, 2, CA_ATOM37_INDEX, :] = torch.tensor([ANGSTROM_PER_NM, 0.0, 0.0])
    bb_ca = _bb_ca()

    out = UnindexedMotifPlacementMetric().compute(
        bb_ca=bb_ca, batch=batch, predicted_insertion_mapping=[{2: 0}]
    )

    assert out["sq_dist"].item() == pytest.approx(1.0)


def test_gradient_lands_on_the_generated_token_not_the_unindexed_one():
    batch = _batch()
    batch[C_CRD.full_name][0, 2, CA_ATOM37_INDEX, :] = torch.tensor([ANGSTROM_PER_NM, 0.0, 0.0])
    bb_ca = _bb_ca()

    out = UnindexedMotifPlacementMetric().compute(
        bb_ca=bb_ca, batch=batch, predicted_insertion_mapping=[{2: 0}]
    )
    (grad,) = torch.autograd.grad(out["sq_dist"], bb_ca)

    assert not torch.allclose(grad[0, 0], torch.zeros(3)), "generated token 0 should receive gradient"
    assert torch.allclose(grad[0, 2], torch.zeros(3)), "unindexed token 2 must receive none"
    assert torch.allclose(grad[0, 1], torch.zeros(3))
    assert torch.allclose(grad[0, 3], torch.zeros(3))
    # The pull points from the prediction toward the target, i.e. +x here.
    assert grad[0, 0, 0].item() < 0.0


def test_unconditioned_tokens_are_skipped():
    """A mapped token whose CA carries no conditioning contributes nothing."""
    batch = _batch()  # every C_CRD entry is NaN
    bb_ca = _bb_ca()

    out = UnindexedMotifPlacementMetric().compute(
        bb_ca=bb_ca, batch=batch, predicted_insertion_mapping=[{2: 0}]
    )
    (grad,) = torch.autograd.grad(out["sq_dist"], bb_ca)

    assert out["sq_dist"].item() == pytest.approx(0.0)
    assert torch.allclose(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("mapping", [None, [], [{}]])
def test_no_mapping_contributes_nothing_and_stays_differentiable(mapping):
    bb_ca = _bb_ca()

    out = UnindexedMotifPlacementMetric().compute(
        bb_ca=bb_ca, batch=_batch(), predicted_insertion_mapping=mapping
    )
    (grad,) = torch.autograd.grad(out["sq_dist"], bb_ca)

    assert out["sq_dist"].item() == pytest.approx(0.0)
    assert torch.allclose(grad, torch.zeros_like(grad))


def test_token_ids_are_lifted_through_the_padding_mask():
    """Ids index the valid token axis, so they must be lifted before indexing the padded state."""
    n_tokens, n_valid = 8, 3
    padding_mask = torch.zeros(1, n_tokens, dtype=torch.bool)
    # Valid tokens sit at padded positions 2, 5 and 6.
    padding_mask[0, [2, 5, 6]] = True
    conditioned = torch.full((1, n_tokens, 37, 3), float("nan"))
    # Valid token 2 is padded position 6.
    conditioned[0, 6, CA_ATOM37_INDEX, :] = torch.tensor([0.0, 2 * ANGSTROM_PER_NM, 0.0])
    batch = {"padding_mask": padding_mask, C_CRD.full_name: conditioned}
    bb_ca = torch.zeros(1, n_tokens, 3, requires_grad=True)

    # Valid token 2 was inserted onto valid token 0, i.e. padded position 2.
    out = UnindexedMotifPlacementMetric().compute(
        bb_ca=bb_ca, batch=batch, predicted_insertion_mapping=[{2: 0}]
    )
    (grad,) = torch.autograd.grad(out["sq_dist"], bb_ca)

    assert out["sq_dist"].item() == pytest.approx(4.0)
    assert not torch.allclose(grad[0, 2], torch.zeros(3))
    assert torch.allclose(grad[0, 6], torch.zeros(3))
    assert n_valid == int(padding_mask.sum())


def test_out_of_range_token_id_is_skipped_rather_than_raising():
    batch = _batch()
    bb_ca = _bb_ca()

    out = UnindexedMotifPlacementMetric().compute(
        bb_ca=bb_ca, batch=batch, predicted_insertion_mapping=[{99: 0}]
    )

    assert out["sq_dist"].item() == pytest.approx(0.0)


def test_mean_over_atoms_divides_by_the_number_of_inserted_atoms():
    batch = _batch()
    for token in (2, 3):
        batch[C_CRD.full_name][0, token, CA_ATOM37_INDEX, :] = torch.tensor(
            [ANGSTROM_PER_NM, 0.0, 0.0]
        )
    bb_ca = _bb_ca()

    summed = UnindexedMotifPlacementMetric(mean_over_atoms=False).compute(
        bb_ca=bb_ca, batch=batch, predicted_insertion_mapping=[{2: 0, 3: 1}]
    )
    averaged = UnindexedMotifPlacementMetric(mean_over_atoms=True).compute(
        bb_ca=bb_ca, batch=batch, predicted_insertion_mapping=[{2: 0, 3: 1}]
    )

    assert summed["sq_dist"].item() == pytest.approx(2.0)
    assert averaged["sq_dist"].item() == pytest.approx(1.0)


def test_metric_declares_the_insertion_mapping_namespace():
    """GuidanceModel runs the insertion provider only if a term reads this namespace."""
    required = UnindexedMotifPlacementMetric().required_kwargs

    assert ("predicted_insertion_mapping",) in required
    assert ("state", "bb_ca") in required
    assert UnindexedMotifPlacementMetric.differentiable is True
