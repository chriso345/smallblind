from __future__ import annotations

import sys
from pathlib import Path

import cranberry as cb

import smallblind as sb


@cb.enum(strict=True)
class CVDType:
    PROTANOPIA = "protanopia"
    DEUTERANOPIA = "deuteranopia"
    TRITANOPIA = "tritanopia"
    PROTANOMALY = "protanomaly"
    DEUTERANOMALY = "deuteranomaly"
    TRITANOMALY = "tritanomaly"


@cb.globals()
class CVDOptions(cb.Fields):
    cvd: CVDType = cb.option(
        "-t", "--type", help="Type of color vision deficiency", default="deuteranopia"
    )
    severity: float = cb.option(
        "-s",
        "--severity",
        help="Severity for anomalous types (0-1)",
        default=1.0,
        type=float,
    )
    output: str = cb.option(
        "-o", "--output", help="Output file path (png)", default=None
    )
    verbose: bool = cb.flag("-v", "--verbose", help="Enable verbose output")
    input: str = cb.option("-i", "--input", help="Input image file path")


@cb.app("smallblind")
@cb.version(sb.__version__)
@cb.help(subcommand=False)
def main():
    opts = cb.parse_args(globals_cls=CVDOptions).globals

    if opts.input is None:
        print("Error: --input is required", file=sys.stderr)
        sys.exit(1)

    input_path = Path(opts.input)
    if not input_path.exists():
        print(f"Error: {input_path} does not exist", file=sys.stderr)
        sys.exit(1)

    result = sb.simulate(
        str(input_path), sb.CVDType(str(opts.cvd)), severity=opts.severity
    )

    output_file = opts.output or f"{input_path.stem}_{opts.cvd}.png"
    result.save(output_file)

    if opts.verbose:
        print(f"Saved simulated image to: {output_file}")


if __name__ == "__main__":
    main()
