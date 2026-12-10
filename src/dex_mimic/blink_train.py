import argparse
import json
import runpy
import sys
from pathlib import Path

from blinkmimic.train_options import REFERENCE_AWARE_JOINT_LIMITS


def recipe_args(config: dict) -> list[str]:
    defaults = []
    for key, value in config.items():
        if isinstance(value, bool):
            if value:
                defaults.append(f"--{key}")
            elif key.replace("-", "_") == REFERENCE_AWARE_JOINT_LIMITS:
                # BooleanOptionalAction has a negative flag; store_true options do not.
                defaults.append(f"--no-{key}")
        elif value is not None:
            defaults.extend([f"--{key}", str(value)])
    return defaults


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    args, rest = parser.parse_known_args()
    defaults = recipe_args(json.loads(Path(args.config).read_text())) if args.config else []
    sys.argv = ["blinkmimic.train", *defaults, *rest]
    runpy.run_module("blinkmimic.train", run_name="__main__")


if __name__ == "__main__":
    main()
