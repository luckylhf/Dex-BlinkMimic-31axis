"""Training reward options shared by the recipe launcher and checkpoint evaluator."""

import argparse
from collections.abc import Mapping


REFERENCE_AWARE_JOINT_LIMITS = "reference_aware_joint_limits"


def add_reward_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--reference-aware-joint-limits", f"--{REFERENCE_AWARE_JOINT_LIMITS}",
        action=argparse.BooleanOptionalAction,
        help="extend each soft joint-limit reward boundary to the legal reference angle when needed",
    )


def resolve_reference_aware_joint_limits(
    requested: bool | None = None,
    *,
    robot_case: str | None = None,
    checkpoint_args: Mapping[str, object] | None = None,
) -> bool:
    if requested is not None:
        return requested
    if checkpoint_args is not None:
        # Checkpoints created before the option used the fixed soft joint limits.
        return bool(checkpoint_args.get(REFERENCE_AWARE_JOINT_LIMITS, False))
    return robot_case == "v_fulltuning_Loong"
