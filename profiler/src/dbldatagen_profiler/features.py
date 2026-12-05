"""Optional profiler feature groups gated behind removable flags.

Each name enables exactly the code of one group of related proposals. Unknown names fail
loudly. With a group off, profile output must match the code without that group. A group's
code is removed after at most two benchmark rounds: either it becomes default (flag deleted,
behaviour kept) or it is discarded (code deleted).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable


FEATURE_GROUPS = frozenset(
    {
        "string_fidelity",
        "categorical_structure",
        "numeric_fidelity",
        "identifier_statistics",
        "temporal_structure",
    }
)


def normalize_features(features: Iterable[str] | None = None) -> frozenset[str]:
    """Returns a validated feature set; unknown names raise ``ValueError``."""
    if not features:
        return frozenset()
    names = frozenset(features)
    unknown = names - FEATURE_GROUPS
    if unknown:
        allowed = ", ".join(sorted(FEATURE_GROUPS))
        raise ValueError(f"unknown feature group(s): {sorted(unknown)}; allowed: {allowed}")
    return names


def parse_features(text: str) -> frozenset[str]:
    """Parses a comma-separated feature list (empty or blank means none)."""
    names = [part.strip() for part in text.split(",") if part.strip()]
    return normalize_features(names)


def enabled(options: Collection[str] | None, name: str) -> bool:
    """Returns whether feature group ``name`` is enabled in ``options``."""
    return name in (options or ())
