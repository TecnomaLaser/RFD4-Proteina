"""Differentiable guidance metric: pull an unindexed motif onto its conditioned placement.

Unindexed motif tokens are *context* -- ``is_in_context_conditioning`` is ``~C_IDX.mask``, so
:py:func:`~rfproteina.model_masks.compute_flow_emit_masks` excludes them and a guidance delta
added to them is zeroed on the way out. The motif in the output does not live on those tokens:
the insertion head maps each unindexed token onto a *generated* token, and generated tokens are
emitted. So guidance can reach the motif, but only through that mapping.

This metric therefore reads the ``predicted_insertion_mapping`` namespace (provided lazily by
:py:meth:`~rfproteina.proteina.Proteina.insertion_mapping_for_guidance`), gathers the CA
coordinates of the *generated* tokens the motif landed on, and costs them against the absolute
coordinates the corresponding *unindexed* tokens were conditioned to.

What this measures is **placement**, not internal geometry. The distinction is the one drawn
between ``design_unindexed_motif_allatom_rmsd`` and ``design_unindexed_motif_placement_rmsd``
in ``configs/metrics/inline_metrics/design_metrics.yaml``: a cost that superposes the motif onto
its own reference scores near zero for a motif placed far from where it was asked to be, and
rewarding it optimises the wrong quantity. No superposition happens here -- coordinate
conditioning is absolute, so the conditioned coordinates already fix where the motif belongs,
and the plain squared distance is the placement error.

Output ``sq_dist`` is a *cost*; give it a negative-weight schedule to pull the motif in.
"""

from functools import cached_property

import torch
from atomworks.ml.conditions import C_CRD
from jaxtyping import Float
from torch import Tensor

from rfproteina.metrics.metric import Metric
from rfproteina.utils.ddp import RankedLogger

logger = RankedLogger(__name__, rank_zero_only=True)

# Index of CA in the unified atom37 encoding, matching the backbone slice taken by
# `ConditionalAtom37NanometersCoorsSeqFeat` in `rfproteina/nn/feature_factory.py`.
CA_ATOM37_INDEX = 1

# `C_CRD` arrives from collate in Angstroms; the flow state (`bb_ca`) is in nanometres.
ANGSTROM_PER_NM = 10.0


class UnindexedMotifPlacementMetric(Metric):
    """Squared distance from each inserted motif token to its conditioned placement."""

    differentiable = True

    def __init__(self, mean_over_atoms: bool = False) -> None:
        """Initialise the metric.

        Args:
            mean_over_atoms: Average the squared distances instead of summing them. A mean keeps
                the gradient scale independent of motif size, which makes one weight transfer
                between inputs with differently sized motifs; a sum weights a large motif more
                heavily. Defaults to ``False`` (sum), matching ``ContractCAMetric``.
        """
        super().__init__()
        self.mean_over_atoms = mean_over_atoms

    @cached_property
    def kwargs_to_compute_args(self) -> dict[str, tuple[str, ...]]:
        """Read the grad-enabled CA state, the sampler batch, and the insertion mapping."""
        return {
            "bb_ca": ("state", "bb_ca"),
            "batch": ("extra_info", "batch"),
            "predicted_insertion_mapping": ("predicted_insertion_mapping",),
        }

    @staticmethod
    def _valid_token_positions(padding_mask: Tensor) -> Tensor:
        """Positions of the valid tokens of one sample, in the padded token axis.

        ``build_predicted_insertion_mapping`` is handed logits already sliced to valid tokens, and
        returns ``token_id`` values indexing that valid axis. The flow state is padded, so the ids
        have to be lifted back through this before they can index it.
        """
        return torch.nonzero(padding_mask, as_tuple=False).flatten()

    def compute(
        self,
        bb_ca: Float[Tensor, "b n 3"],
        batch: dict[str, Tensor],
        predicted_insertion_mapping: list[dict[int, int]] | None = None,
    ) -> dict[str, Tensor]:
        """Return the summed squared placement error of the inserted motif.

        Args:
            bb_ca: Clean-prediction backbone CA coordinates in nanometres. Shape: [b, n, 3].
            batch: Sampler batch; supplies ``padding_mask`` and the ``C_CRD`` coordinate
                conditioning payload.
            predicted_insertion_mapping: One ``{unindexed_token_id: generated_token_id}`` dict per
                sample. ``None`` or empty dicts contribute nothing.

        Returns:
            ``{"sq_dist": <scalar tensor>}``, with grad intact through ``bb_ca``. The cost is zero
            when there is no unindexed conditioning, no mapping, or no conditioned CA to aim at.
        """
        zero = bb_ca.sum() * 0.0  # keeps the term connected to the graph when nothing contributes

        conditioned = batch.get(C_CRD.full_name)
        if conditioned is None:
            logger.warning(
                f"No {C_CRD.full_name} in batch; UnindexedMotifPlacementMetric contributes nothing."
            )
            return {"sq_dist": zero}
        if not predicted_insertion_mapping:
            return {"sq_dist": zero}

        padding_mask = batch["padding_mask"]
        total = zero
        n_atoms = 0

        for sample, mapping in enumerate(predicted_insertion_mapping):
            if not mapping:
                continue

            positions = self._valid_token_positions(padding_mask[sample])
            unindexed_ids = torch.tensor(list(mapping.keys()), device=bb_ca.device, dtype=torch.long)
            generated_ids = torch.tensor(list(mapping.values()), device=bb_ca.device, dtype=torch.long)
            if int(torch.max(torch.cat([unindexed_ids, generated_ids]))) >= positions.numel():
                logger.warning(
                    f"Insertion mapping for sample {sample} references a token id outside the "
                    f"{positions.numel()} valid tokens; skipping this sample."
                )
                continue

            # The conditioned placement lives on the unindexed token; the gradient path lives on
            # the generated token it was mapped onto.
            target = conditioned[sample, positions[unindexed_ids], CA_ATOM37_INDEX, :]
            keep = torch.isfinite(target).all(dim=-1)
            if not bool(keep.any()):
                continue

            predicted = bb_ca[sample, positions[generated_ids][keep], :]
            total = total + ((predicted - target[keep] / ANGSTROM_PER_NM) ** 2).sum()
            n_atoms += int(keep.sum())

        if self.mean_over_atoms and n_atoms:
            total = total / n_atoms
        return {"sq_dist": total}
