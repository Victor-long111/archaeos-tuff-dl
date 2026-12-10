"""Run inference with the fixed seven-profile settings."""

import argparse
import subprocess
import sys
from pathlib import Path


def build_command(
    line_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    amp: bool,
    profile: str = "common",
    lines: list[str] | None = None,
) -> list[str]:
    if profile != "common":
        raise ValueError("Only one fixed configuration is used for the seven profiles.")
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable, "-X", "utf8", str(root / "code" / "inference.py"),
        "--line-dir", str(line_dir), "--ckpt", str(checkpoint),
        "--outdir", str(output_dir), "--input-keys", "raw", "env", "rms",
        "--patch", "256", "--stride", "128", "--thr", "0.5",
        "--base", "32", "--norm", "gn", "--deep-supervision", "--aux-heads",
        "--auto-arch", "--strict-load", "--valid-from-raw", "--raw-valid-pct", "10.0",
        "--post-min-area", "160", "--post-min-trace-span", "70",
        "--post-min-time-span", "6", "--vis-mode", "seg",
    ]
    if lines:
        command.extend(["--lines", *lines])
    elif line_dir.is_dir():
        files = sorted(line_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No profiles in {line_dir}")
        command.extend(["--line-npz", *map(str, files)])
    if amp:
        command.append("--amp")
    return command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--line-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--profile",
        choices=("common",),
        default="common",
        help="Frozen final inference profile to apply.",
    )
    parser.add_argument(
        "--lines",
        nargs="*",
        default=None,
        help="Optional line-name tokens used to select NPZ files below --line-dir.",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    command = build_command(
        args.line_dir,
        args.checkpoint,
        args.output_dir,
        not args.no_amp,
        profile=args.profile,
        lines=args.lines,
    )
    print(" ".join(f'"{item}"' if " " in item else item for item in command))
    if args.dry_run:
        return
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Final checkpoint not found: {args.checkpoint}")
    if not args.line_dir.is_dir():
        raise NotADirectoryError(f"Test-line directory not found: {args.line_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
