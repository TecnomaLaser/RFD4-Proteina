#!/usr/bin/env python3
"""Condition a structure on a reference's coordinates instead of its own.

Run inside the project venv (``source .venv/bin/activate``).

For re-optimising an input geometry: take a structure whose motif has drifted -- typically an
unbiased refold -- and write the motif's *intended* coordinates into its absolute coordinate
conditioning. Partial diffusion on the result relaxes it toward the stated geometry rather than
its own, which is the coordinate-restrained relax this is an analogue of. The refold used to
score the result stays unbiased; the bias goes into the input geometry, not the prediction.

The reference is the starting motif renumbered into the structure's numbering, which makes
``(chain_id, res_id, atom_name)`` an exact key.

Usage::

    scripts/write_target_coordinate_conditioning.py refold.pdb \\
        --reference hAChE_FRA_min_acyl_conf_188.cif \\
        --out refold_targeted.cif

``--atoms auto`` (the default) conditions backbone ``N/CA/C/O`` wherever the reference has it,
and side-chain atoms only at residues whose identity the structure kept -- which is what
backbone-only fragment conditioning plus a handful of sequence-fixed residues leaves behind
after redesign. ``--atoms backbone`` ignores side chains entirely; ``--atoms all`` demands that
every reference atom match, identity included, and fails loudly when it does not.
"""

import argparse
from pathlib import Path

import numpy as np
from atomworks.io.parser import parse
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.io.utils.io_utils import to_cif_file
from biotite.structure.atoms import AtomArray

from rfproteina.transforms.utils.target_conditioning import apply_reference_targets
from rfproteina.utils.parse_presets import RCSB_WITH_METALS
from rfproteina.utils.verbosity import configure_verbosity

BACKBONE = ("N", "CA", "C", "O")


def load(path: Path, assembly: str) -> AtomArray:
    """Parse a structure file into an annotated atom array."""
    parsed = parse(str(path), config=RCSB_WITH_METALS)
    assemblies = parsed["assemblies"]
    if assembly not in assemblies:
        raise SystemExit(f"{path}: no assembly {assembly!r}; available: {sorted(assemblies)}")
    return as_atom_array_plus(assemblies[assembly][0])


def reference_subset(structure: AtomArray, reference: AtomArray, atoms: str) -> np.ndarray:
    """Boolean mask over ``reference`` selecting the atoms to condition on."""
    is_backbone = np.isin(reference.atom_name, BACKBONE)
    if atoms == "all":
        return np.ones(reference.array_length(), dtype=bool)
    if atoms == "backbone":
        return is_backbone

    # auto: backbone everywhere, side chains only where the structure kept the identity.
    identity = {
        (chain, int(res_id)): res_name
        for chain, res_id, res_name in zip(structure.chain_id, structure.res_id, structure.res_name, strict=True)
    }
    keeps_identity = np.array(
        [
            identity.get((chain, int(res_id))) == res_name
            for chain, res_id, res_name in zip(reference.chain_id, reference.res_id, reference.res_name, strict=True)
        ],
        dtype=bool,
    )
    return is_backbone | keeps_identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("structure", type=Path, help="Structure to condition (CIF or PDB), e.g. a refold.")
    parser.add_argument("--reference", type=Path, required=True, help="Structure carrying the target coordinates.")
    parser.add_argument("--out", type=Path, required=True, help="Annotated CIF to write.")
    parser.add_argument(
        "--atoms",
        choices=("auto", "backbone", "all"),
        default="auto",
        help="Which reference atoms to condition on (default: auto).",
    )
    parser.add_argument("--assembly", default="1", help="Assembly key to take from each file (default: 1).")
    parser.add_argument(
        "--allow-partial-coverage",
        action="store_true",
        help="Permit reference atoms with no counterpart instead of failing.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show routine warnings and diagnostics.")
    args = parser.parse_args()
    configure_verbosity(args.verbose)

    structure = load(args.structure, args.assembly)
    reference = load(args.reference, args.assembly)

    subset = reference_subset(structure, reference, args.atoms)
    if not subset.any():
        raise SystemExit("No reference atoms selected; check --atoms and the reference file.")

    summary = apply_reference_targets(
        structure,
        reference[subset],
        require_identity=(args.atoms == "all"),
        require_full_coverage=not args.allow_partial_coverage,
    )
    print(summary)
    if summary.rmsd_to_structure == 0.0:
        print("WARNING: the targets equal the structure's own coordinates; nothing to relax toward.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_cif_file(structure, str(args.out), save_standard_annotations=True, chain_disambiguation="chain_iid")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
