"""Apollo record shard discovery for GRIL ingress adapters."""

from __future__ import annotations

from pathlib import Path

from lidar2imu.adapters.base import AdapterConfig
from lidar2lidar.record_utils import discover_record_files


def record_paths(config: AdapterConfig) -> tuple[str, ...]:
    ordered: dict[str, str] = {}
    for input_path in config.inputs:
        for record_path in discover_record_files(str(input_path)):
            resolved = str(Path(record_path).resolve())
            ordered.setdefault(resolved, record_path)
    paths = tuple(ordered.values())
    if not paths:
        raise ValueError("No Apollo record files found in the configured inputs")
    return paths
