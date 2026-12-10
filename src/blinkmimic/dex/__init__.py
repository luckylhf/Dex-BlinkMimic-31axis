"""Dex actuator case names shared by training and deployment."""

BASELINE_CASE = "v_baseline_54k"

_CASE_ALIASES = {
    "legacy": BASELINE_CASE,
    "guochuang_50k": "v_fulltuning_Loong",
    "v_fulltuning_50k": "v_fulltuning_Loong",
}


def canonical_case(name: str) -> str:
    """Resolve the names stored by earlier releases to the current case names."""
    return _CASE_ALIASES.get(name, name)
