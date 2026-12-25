#!/usr/bin/env python
"""Write target coordinates into an annotated CIF's ``C_CRD`` condition.

The stock path can only copy conditioning targets off the input structure, so the
condition always says "keep this atom where it is". This writes a target geometry that
need not be the input's own, which is what makes the model build a scaffold toward a
specified arrangement instead of the arrangement it was handed.

Spec form (``--spec``):

    input: motif.cif
    output: motif_retargeted.cif
    targets:
      - select: "sel('A/*/[199-212]/[N,CA,C,O]')"
        translate: [8.0, 0.0, 0.0]
      - select: "sel('B')"
        from_structure: desired_active_site.cif
      - select: "sel('A/*/236/CA')"
        coords: [[12.5, -3.0, 44.1]]

Shorthand, for a single rigid displacement:

    python scripts/write_target_coords.py motif.cif out.cif \
        --select "sel('A/*/[199-212]/[N,CA,C,O]')" --translate 8,0,0

Selections use the same ``sel(...)`` / query grammar as ``condition_spec``.

A rigid displacement of *every* conditioned atom is close to a no-op: the pipeline
centers the structure on the centroid of the conditioned atoms, which absorbs it.
Retarget a subset so the displacement is meaningful relative to the rest.
"""

import argparse
from pathlib import Path

from rfproteina.utils.target_coords import load_target_spec, write_retargeted_cif
from rfproteina.utils.verbosity import configure_verbosity


def _parse_vector(raw: str) -> list[float]:
    parts = [p for p in raw.replace(",", " ").split() if p]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected three numbers, got {raw!r}")
    return [float(p) for p in parts]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?", help="Annotated CIF to retarget (omit when using --spec).")
    parser.add_argument("output", nargs="?", help="Destination CIF (omit when using --spec).")
    parser.add_argument("--spec", type=Path, help="Target spec (YAML/JSON) with input, output and targets.")
    parser.add_argument("--select", help="Shorthand: one selection to retarget.")
    parser.add_argument("--translate", type=_parse_vector, help="Shorthand: rigid shift 'x,y,z' in Angstrom.")
    parser.add_argument(
        "--from-structure",
        type=Path,
        help="Shorthand: read targets for --select off this structure, matched by chain/res_id/atom_name.",
    )
    parser.add_argument(
        "--allow-new-conditioned-atoms",
        action="store_true",
        help="Permit conditioning atoms that carried no coordinate condition before.",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging.")
    args = parser.parse_args()

    configure_verbosity(args.verbose)

    if args.spec:
        if args.select or args.input:
            parser.error("--spec is exclusive with the positional/--select shorthand.")
        spec = load_target_spec(args.spec)
        spec_dir = args.spec.resolve().parent
        input_path = (spec_dir / spec["input"]).resolve()
        output_path = (spec_dir / spec["output"]).resolve()
        entries = spec["targets"]
    else:
        if not (args.input and args.output and args.select):
            parser.error("Need input, output and --select, or a --spec file.")
        entry: dict = {"select": args.select}
        if args.translate is not None:
            entry["translate"] = args.translate
        if args.from_structure is not None:
            entry["from_structure"] = str(args.from_structure)
        input_path, output_path, entries = Path(args.input), Path(args.output), [entry]
        spec_dir = Path.cwd()

    written, report = write_retargeted_cif(
        input_path,
        output_path,
        entries,
        spec_dir=spec_dir,
        allow_new_conditioned_atoms=args.allow_new_conditioned_atoms,
    )
    print(f"{written}\n{report.render()}")


if __name__ == "__main__":
    main()
