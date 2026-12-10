"""Shared feature-name normalization and alias resolution."""

import re
from typing import Sequence


def normalize_feature_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def resolve_feature_positions(
    source_columns: Sequence[str],
    model_features: Sequence[str],
    aliases: dict[str, list[str]],
    source_description: str = "External dataset",
) -> list[int]:
    positions_by_name: dict[str, list[int]] = {}
    for position, source_name in enumerate(source_columns):
        positions_by_name.setdefault(normalize_feature_name(source_name), []).append(
            position
        )

    positions: list[int] = []
    missing: list[str] = []
    for feature in model_features:
        candidates = [feature, *aliases.get(feature, [])]
        selected = next(
            (
                positions_by_name[normalize_feature_name(candidate)][0]
                for candidate in candidates
                if normalize_feature_name(candidate) in positions_by_name
            ),
            None,
        )
        if selected is None:
            missing.append(feature)
        else:
            positions.append(selected)

    if missing:
        raise ValueError(
            f"{source_description} is missing model features: "
            + ", ".join(missing[:12])
        )
    return positions
