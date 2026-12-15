"""Shared strict JSON input for experiments, calibrations and movie manifests."""

import json
from typing import Any


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate configuration field: {key}")
        fields[key] = value
    return fields


def parse_settings(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON configuration object")
    return data
