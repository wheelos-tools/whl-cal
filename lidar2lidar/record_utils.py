#!/usr/bin/env python3

# Copyright 2026 The WheelOS Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Created Date: 2026-02-09
# Author: daohu527

from __future__ import annotations

import bisect
import copy
import struct
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from common.geometry import quaternion_xyzw_to_matrix

try:
    import open3d as o3d
except ImportError:
    o3d = None

from lidar2lidar import apollo_flatbuffer_messages as flat_messages
from lidar2lidar.record_adapter import Record, ensure_record_available


@dataclass(frozen=True)
class PointCloudMeta:
    topic: str
    frame_id: str
    timestamp_ns: int
    record_path: str
    artifact_path: str | None = None


@dataclass(frozen=True)
class TransformEdge:
    parent_frame: str
    child_frame: str
    transform: np.ndarray
    source_topic: str
    timestamp_ns: int | None
    is_static: bool


def _require_open3d() -> None:
    if o3d is None:
        raise RuntimeError(
            "Open3D is required for LiDAR point-cloud operations but is not installed."
        )


def discover_record_files(input_path: str) -> list[str]:
    path = Path(input_path)
    if path.is_file():
        if path.suffix and path.suffix[1:].isdigit():
            family_prefix = path.stem
            record_files = sorted(
                str(child)
                for child in path.parent.iterdir()
                if child.is_file()
                and child.name.startswith(f"{family_prefix}.")
                and child.name[len(family_prefix) + 1 :].isdigit()
            )
            if record_files:
                return record_files
        return [str(path)]
    if not path.is_dir():
        raise FileNotFoundError(f"Record path not found: {input_path}")

    record_files = sorted(
        str(child)
        for child in path.iterdir()
        if child.is_file() and (".record." in child.name or child.suffix == ".record")
    )
    if record_files:
        return record_files

    return sorted(str(child) for child in path.iterdir() if child.is_file())


def _recording_scene_id(path: Path) -> str:
    name = path.name
    if path.suffix and path.suffix[1:].isdigit():
        name = path.stem
    if name.endswith(".record"):
        name = name[:-7]
    return name


def group_record_scenes(input_path: str) -> list[dict]:
    """Group record files into scenes while keeping split shards together."""
    path = Path(input_path)
    if path.is_file():
        files = discover_record_files(str(path))
        return [{"scene_id": _recording_scene_id(path), "record_files": files}]
    if not path.is_dir():
        raise FileNotFoundError(f"Record path not found: {input_path}")

    direct_records = sorted(
        child
        for child in path.iterdir()
        if child.is_file() and (".record." in child.name or child.suffix == ".record")
    )
    if direct_records:
        grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
        for child in direct_records:
            stem = (
                child.stem
                if (child.suffix and child.suffix[1:].isdigit())
                else child.name
            )
            grouped[(str(child.parent), stem)].append(str(child))
        return [
            {
                "scene_id": _recording_scene_id(Path(files[0])),
                "record_files": sorted(files),
            }
            for (_, _), files in sorted(grouped.items())
        ]

    # Check immediate subdirectories if no direct records exist
    sub_scenes: list[dict] = []
    for subdir in sorted(p for p in path.iterdir() if p.is_dir()):
        sub_records = sorted(
            child
            for child in subdir.iterdir()
            if child.is_file()
            and (".record." in child.name or child.suffix == ".record")
        )
        if sub_records:
            sub_scenes.append(
                {
                    "scene_id": subdir.name,
                    "record_files": [str(c) for c in sub_records],
                }
            )
    if sub_scenes:
        return sub_scenes

    files = discover_record_files(str(path))
    return [{"scene_id": path.name, "record_files": files}]


def list_topics(record_files: Iterable[str]) -> dict[str, int]:
    ensure_record_available()
    counts: Counter[str] = Counter()
    for record_file in record_files:
        with Record(record_file) as record:
            py_reader = getattr(getattr(record, "_impl", None), "_py_reader", None)
            channels = getattr(py_reader, "channels", None)
            if isinstance(channels, dict) and channels:
                for channel, info in channels.items():
                    count = int(getattr(info, "message_number", 0))
                    if count > 0:
                        counts[str(channel)] += count
                continue
            for channel, _, _, _ in record.read_raw_messages():
                counts[channel] += 1
    return dict(counts.most_common())


def infer_pointcloud_topics(topic_counts: dict[str, int]) -> list[str]:
    return sorted(topic for topic in topic_counts if topic.endswith("/PointCloud2"))


def topic_sensor_name(topic: str) -> str:
    parts = topic.split("/")
    if len(parts) >= 2:
        return parts[-2]
    return topic


def resolve_topic_frame_id(topic: str, frame_id: str) -> str:
    if frame_id:
        return frame_id
    return topic_sensor_name(topic)


GPS_TO_UNIX_OFFSET_NS = 315964782_000_000_000


def _timestamp_field_to_ns(value: Any) -> int | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric) or numeric <= 0.0:
        return None
    return int(round(numeric * 1e9))


def message_timestamp_ns(topic: str, msg: Any, fallback_timestamp_ns: int) -> int:
    header = getattr(msg, "header", None)
    measurement_timestamp_ns = _timestamp_field_to_ns(
        getattr(msg, "measurement_time", None)
    )
    header_timestamp_ns = _timestamp_field_to_ns(getattr(header, "timestamp_sec", None))

    if topic in {
        "/apollo/sensor/gnss/best_pose",
        "/apollo/sensor/gnss/heading",
    }:
        if measurement_timestamp_ns is not None:
            return measurement_timestamp_ns + GPS_TO_UNIX_OFFSET_NS

    if measurement_timestamp_ns is not None:
        return measurement_timestamp_ns
    if header_timestamp_ns is not None:
        return header_timestamp_ns
    return int(fallback_timestamp_ns)


def imu_payload(msg: Any) -> Any:
    payload = getattr(msg, "imu", None)
    return msg if payload is None else payload


def _read_protobuf_varint(payload: memoryview, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while offset < len(payload) and shift < 70:
        byte = int(payload[offset])
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
    raise ValueError("Invalid protobuf varint.")


def _skip_protobuf_value(payload: memoryview, offset: int, wire_type: int) -> int:
    if wire_type == 0:
        _, offset = _read_protobuf_varint(payload, offset)
        return offset
    if wire_type == 1:
        next_offset = offset + 8
        if next_offset > len(payload):
            raise ValueError("Truncated protobuf fixed64 value.")
        return next_offset
    if wire_type == 2:
        size, offset = _read_protobuf_varint(payload, offset)
        next_offset = offset + size
        if next_offset > len(payload):
            raise ValueError("Truncated protobuf length-delimited value.")
        return next_offset
    if wire_type == 5:
        next_offset = offset + 4
        if next_offset > len(payload):
            raise ValueError("Truncated protobuf fixed32 value.")
        return next_offset
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}.")


def _protobuf_header_metadata(payload: memoryview) -> tuple[float | None, str]:
    timestamp_sec = None
    frame_id = ""
    offset = 0
    while offset < len(payload):
        tag, offset = _read_protobuf_varint(payload, offset)
        field_number = tag >> 3
        wire_type = tag & 0x07
        if field_number == 1 and wire_type == 1:
            timestamp_sec = float(struct.unpack_from("<d", payload, offset)[0])
        elif field_number == 9 and wire_type == 2:
            size, value_offset = _read_protobuf_varint(payload, offset)
            frame_id = bytes(payload[value_offset : value_offset + size]).decode(
                "utf-8"
            )
        offset = _skip_protobuf_value(payload, offset, wire_type)
    return timestamp_sec, frame_id


def pointcloud_protobuf_metadata(
    payload_bytes: bytes, fallback_timestamp_ns: int
) -> tuple[int, str]:
    """Read PointCloud timing/frame metadata without decoding repeated points."""
    payload = memoryview(payload_bytes)
    measurement_time = None
    header_timestamp = None
    header_frame_id = ""
    frame_id = ""
    offset = 0
    while offset < len(payload):
        tag, offset = _read_protobuf_varint(payload, offset)
        field_number = tag >> 3
        wire_type = tag & 0x07
        if field_number == 1 and wire_type == 2:
            size, value_offset = _read_protobuf_varint(payload, offset)
            header_timestamp, header_frame_id = _protobuf_header_metadata(
                payload[value_offset : value_offset + size]
            )
        elif field_number == 2 and wire_type == 2:
            size, value_offset = _read_protobuf_varint(payload, offset)
            frame_id = bytes(payload[value_offset : value_offset + size]).decode(
                "utf-8"
            )
        elif field_number == 5 and wire_type == 1:
            measurement_time = float(struct.unpack_from("<d", payload, offset)[0])
        offset = _skip_protobuf_value(payload, offset, wire_type)

    timestamp_ns = _timestamp_field_to_ns(measurement_time)
    if timestamp_ns is None:
        timestamp_ns = _timestamp_field_to_ns(header_timestamp)
    if (
        timestamp_ns is not None
        and abs(int(timestamp_ns) - int(fallback_timestamp_ns))
        > 7 * 24 * 60 * 60 * 1_000_000_000
    ):
        raise ValueError("PointCloud sensor timestamp is implausible.")
    return (
        int(fallback_timestamp_ns if timestamp_ns is None else timestamp_ns),
        frame_id or header_frame_id,
    )


def pointcloud_protobuf_xyz_array(payload_bytes: bytes) -> np.ndarray:
    """Decode PointXYZIT coordinates without constructing protobuf objects."""
    payload = memoryview(payload_bytes)
    points = []
    offset = 0
    while offset < len(payload):
        tag, offset = _read_protobuf_varint(payload, offset)
        field_number = tag >> 3
        wire_type = tag & 0x07
        if field_number != 4 or wire_type != 2:
            offset = _skip_protobuf_value(payload, offset, wire_type)
            continue

        size, point_offset = _read_protobuf_varint(payload, offset)
        point_end = point_offset + size
        if point_end > len(payload):
            raise ValueError("Truncated PointXYZIT message.")
        xyz = [np.nan, np.nan, np.nan]
        nested_offset = point_offset
        while nested_offset < point_end:
            point_tag, nested_offset = _read_protobuf_varint(payload, nested_offset)
            point_field = point_tag >> 3
            point_wire_type = point_tag & 0x07
            if 1 <= point_field <= 3 and point_wire_type == 5:
                xyz[point_field - 1] = struct.unpack_from("<f", payload, nested_offset)[
                    0
                ]
            nested_offset = _skip_protobuf_value(
                payload, nested_offset, point_wire_type
            )
        points.append(xyz)
        offset = point_end

    if not points:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(points, dtype=np.float64)


def _raw_pointcloud_meta(
    record: Record,
    channel: str,
    payload: bytes,
    type_name: str,
    raw_timestamp_ns: int,
) -> tuple[int, str]:
    if flat_messages.is_flat_pointcloud_type(type_name):
        ts_ns, fid = flat_messages.pointcloud_flat_metadata(payload, raw_timestamp_ns)
        return ts_ns, resolve_topic_frame_id(channel, fid)
    try:
        ts_ns, fid = pointcloud_protobuf_metadata(payload, raw_timestamp_ns)
        return ts_ns, resolve_topic_frame_id(channel, fid)
    except (UnicodeDecodeError, ValueError, struct.error):
        msg = record.decode_message(channel, payload, type_name)
        header = getattr(msg, "header", None)
        fid = resolve_topic_frame_id(channel, getattr(header, "frame_id", ""))
        ts_ns = message_timestamp_ns(channel, msg, raw_timestamp_ns)
        return int(ts_ns), fid


def get_topic_frame_ids(
    record_files: Iterable[str], topics: Iterable[str]
) -> dict[str, str]:
    ensure_record_available()
    pending = set(topics)
    frame_ids: dict[str, str] = {}

    for record_file in record_files:
        if not pending:
            break
        with Record(record_file) as record:
            for channel, payload, type_name, timestamp_ns in record.read_raw_messages(
                topics=tuple(pending)
            ):
                if channel not in frame_ids:
                    _, frame_id = _raw_pointcloud_meta(
                        record, channel, payload, type_name, int(timestamp_ns)
                    )
                    frame_ids[channel] = frame_id
                    pending.discard(channel)
                if not pending:
                    break

    for topic in topics:
        frame_ids.setdefault(topic, "")
    return frame_ids


def collect_pointcloud_metadata(
    record_files: Iterable[str], topics: Iterable[str]
) -> dict[str, list[PointCloudMeta]]:
    ensure_record_available()
    metadata: dict[str, list[PointCloudMeta]] = defaultdict(list)
    topic_set = tuple(topics)

    for record_file in record_files:
        with Record(record_file) as record:
            for channel, payload, type_name, timestamp_ns in record.read_raw_messages(
                topics=topic_set
            ):
                canonical_timestamp_ns, frame_id = _raw_pointcloud_meta(
                    record, channel, payload, type_name, int(timestamp_ns)
                )
                metadata[channel].append(
                    PointCloudMeta(
                        topic=channel,
                        frame_id=frame_id,
                        timestamp_ns=int(canonical_timestamp_ns),
                        record_path=record_file,
                    )
                )

    for topic in topics:
        metadata.setdefault(topic, [])

    for metas in metadata.values():
        metas.sort(key=lambda item: item.timestamp_ns)
    return metadata


def prefetch_pointcloud_cache(
    metas: Iterable[PointCloudMeta],
) -> dict[tuple[str, int], o3d.geometry.PointCloud]:
    """Load required point clouds with one pass per record file.

    This avoids repeatedly reopening and rescanning long record files for each
    point cloud query or topic.
    """
    _require_open3d()
    ensure_record_available()
    cache: dict[tuple[str, int], o3d.geometry.PointCloud] = {}
    pending_by_record: dict[str, dict[str, set[int]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for meta in metas:
        cache_key = (str(meta.topic), int(meta.timestamp_ns))
        if cache_key in cache:
            continue
        if meta.artifact_path:
            artifact_path = Path(meta.artifact_path)
            if artifact_path.exists():
                cloud = o3d.io.read_point_cloud(str(artifact_path))
                if cloud.is_empty():
                    raise RuntimeError(
                        f"Cached point cloud at {artifact_path} is empty or unreadable."
                    )
                cache[cache_key] = cloud
                continue
        pending_by_record[str(meta.record_path)][str(meta.topic)].add(
            int(meta.timestamp_ns)
        )

    for record_path, topic_pending in pending_by_record.items():
        remaining_count = sum(len(ts) for ts in topic_pending.values())
        if remaining_count == 0:
            continue
        with Record(record_path) as record:
            for (
                channel,
                payload,
                type_name,
                timestamp_ns,
            ) in record.read_raw_messages(topics=tuple(topic_pending)):
                pending_timestamps = topic_pending.get(channel)
                if not pending_timestamps:
                    continue
                raw_timestamp_ns = int(timestamp_ns)
                canonical_timestamp_ns, _ = _raw_pointcloud_meta(
                    record, channel, payload, type_name, raw_timestamp_ns
                )
                if (
                    canonical_timestamp_ns not in pending_timestamps
                    and raw_timestamp_ns not in pending_timestamps
                ):
                    continue

                if flat_messages.is_flat_pointcloud_type(type_name):
                    points = flat_messages.pointcloud_flat_xyz_array(payload)
                    cloud = o3d.geometry.PointCloud()
                    cloud.points = o3d.utility.Vector3dVector(
                        points[np.isfinite(points).all(axis=1)]
                    )
                else:
                    try:
                        points = pointcloud_protobuf_xyz_array(payload)
                        cloud = o3d.geometry.PointCloud()
                        cloud.points = o3d.utility.Vector3dVector(
                            points[np.isfinite(points).all(axis=1)]
                        )
                    except (ValueError, struct.error):
                        msg = record.decode_message(channel, payload, type_name)
                        cloud = pointcloud_message_to_open3d(msg)
                if canonical_timestamp_ns in pending_timestamps:
                    cache[(str(channel), int(canonical_timestamp_ns))] = cloud
                    pending_timestamps.discard(canonical_timestamp_ns)
                    remaining_count -= 1
                if raw_timestamp_ns in pending_timestamps:
                    cache[(str(channel), int(raw_timestamp_ns))] = cloud
                    pending_timestamps.discard(raw_timestamp_ns)
                    remaining_count -= 1
                if remaining_count <= 0:
                    break

    return cache


def pointcloud_message_to_open3d(msg) -> o3d.geometry.PointCloud:
    _require_open3d()
    if hasattr(msg, "points_xyz_array"):
        points = np.asarray(msg.points_xyz_array(), dtype=np.float64)
    else:
        points = np.array(
            [(point.x, point.y, point.z) for point in msg.point], dtype=np.float64
        )
    if points.size == 0:
        return o3d.geometry.PointCloud()

    mask = np.isfinite(points).all(axis=1)
    points = points[mask]

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def load_pointcloud_from_meta(meta: PointCloudMeta) -> o3d.geometry.PointCloud:
    _require_open3d()
    if meta.artifact_path:
        artifact_path = Path(meta.artifact_path)
        if artifact_path.exists():
            cloud = o3d.io.read_point_cloud(str(artifact_path))
            if cloud.is_empty():
                raise RuntimeError(
                    f"Cached point cloud at {artifact_path} is empty or unreadable."
                )
            return cloud
    ensure_record_available()
    with Record(meta.record_path) as record:
        for channel, msg, timestamp_ns in record.read_messages(topics=[meta.topic]):
            message_timestamp = message_timestamp_ns(channel, msg, int(timestamp_ns))
            if channel == meta.topic and (
                int(timestamp_ns) == meta.timestamp_ns
                or message_timestamp == meta.timestamp_ns
            ):
                return pointcloud_message_to_open3d(msg)
    raise RuntimeError(
        "Failed to reload point cloud from "
        f"{meta.record_path} topic {meta.topic} at {meta.timestamp_ns}."
    )


def find_synchronized_pairs(
    source_metas: list[PointCloudMeta],
    target_metas: list[PointCloudMeta],
    max_delta_ns: int,
    max_pairs: int,
) -> list[tuple[PointCloudMeta, PointCloudMeta, int]]:
    if not source_metas or not target_metas:
        return []

    target_times = [meta.timestamp_ns for meta in target_metas]
    candidates: list[tuple[PointCloudMeta, PointCloudMeta, int]] = []
    for source_meta in source_metas:
        index = bisect.bisect_left(target_times, source_meta.timestamp_ns)
        neighbor_indices = []
        if index < len(target_metas):
            neighbor_indices.append(index)
        if index > 0:
            neighbor_indices.append(index - 1)

        best_pair = None
        for target_index in neighbor_indices:
            target_meta = target_metas[target_index]
            delta_ns = abs(source_meta.timestamp_ns - target_meta.timestamp_ns)
            if delta_ns <= max_delta_ns:
                if best_pair is None or delta_ns < best_pair[2]:
                    best_pair = (source_meta, target_meta, delta_ns)
        if best_pair is not None:
            candidates.append(best_pair)

    candidates.sort(
        key=lambda item: (item[2], item[0].timestamp_ns, item[1].timestamp_ns)
    )
    selected: list[tuple[PointCloudMeta, PointCloudMeta, int]] = []
    used_sources: set[int] = set()
    used_targets: set[int] = set()
    for source_meta, target_meta, delta_ns in candidates:
        if (
            source_meta.timestamp_ns in used_sources
            or target_meta.timestamp_ns in used_targets
        ):
            continue
        selected.append((source_meta, target_meta, delta_ns))
        used_sources.add(source_meta.timestamp_ns)
        used_targets.add(target_meta.timestamp_ns)

    selected.sort(key=lambda item: item[0].timestamp_ns)
    if max_pairs > 0 and len(selected) > max_pairs:
        indices = np.linspace(0, len(selected) - 1, num=max_pairs, dtype=int)
        selected = [selected[index] for index in indices]
    return selected


def proto_transform_to_matrix(transform_proto) -> np.ndarray:
    translation = transform_proto.translation
    rotation = transform_proto.rotation

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = quaternion_xyzw_to_matrix(
        [
            float(rotation.qx),
            float(rotation.qy),
            float(rotation.qz),
            float(rotation.qw),
        ]
    )
    transform[:3, 3] = [
        float(translation.x),
        float(translation.y),
        float(translation.z),
    ]
    return transform


def extract_tf_edges(record_files: Iterable[str]) -> list[TransformEdge]:
    ensure_record_available()
    static_edges: dict[tuple[str, str], TransformEdge] = {}
    dynamic_edges: dict[tuple[str, str], TransformEdge] = {}

    for record_file in record_files:
        with Record(record_file) as record:
            py_reader = getattr(getattr(record, "_impl", None), "_py_reader", None)
            channels = getattr(py_reader, "channels", None)
            if isinstance(channels, dict) and channels:
                has_tf = any(
                    int(getattr(channels.get(t), "message_number", 0)) > 0
                    for t in ("/tf_static", "/tf")
                )
                if not has_tf:
                    continue
            for topic, msg, timestamp_ns in record.read_messages(
                topics=("/tf_static", "/tf")
            ):
                for transform_stamped in msg.transforms:
                    parent_frame = getattr(transform_stamped.header, "frame_id", "")
                    child_frame = getattr(transform_stamped, "child_frame_id", "")
                    if not parent_frame or not child_frame:
                        continue
                    edge = TransformEdge(
                        parent_frame=parent_frame,
                        child_frame=child_frame,
                        transform=proto_transform_to_matrix(
                            transform_stamped.transform
                        ),
                        source_topic=topic,
                        timestamp_ns=int(timestamp_ns),
                        is_static=(topic == "/tf_static"),
                    )
                    key = (parent_frame, child_frame)
                    if edge.is_static:
                        static_edges[key] = edge
                    else:
                        dynamic_edges[key] = edge

    edges = list(static_edges.values())
    edges.extend(dynamic_edges.values())
    edges.sort(
        key=lambda item: (item.parent_frame, item.child_frame, item.source_topic)
    )
    return edges


def load_transform_edges_from_dir(conf_dir: str | None) -> list[TransformEdge]:
    from lidar2lidar.extrinsic_io import load_extrinsics_file

    if not conf_dir:
        return []

    directory = Path(conf_dir)
    if not directory.exists() or not directory.is_dir():
        return []

    edges = []
    for file_path in sorted(directory.glob("*_extrinsics.yaml")):
        matrix, parent_frame, child_frame, stamp_ns, _ = load_extrinsics_file(
            str(file_path)
        )
        if not parent_frame or not child_frame:
            continue
        edges.append(
            TransformEdge(
                parent_frame=parent_frame,
                child_frame=child_frame,
                transform=matrix,
                source_topic="conf",
                timestamp_ns=stamp_ns,
                is_static=True,
            )
        )
    return edges


def save_transform_edges_to_dir(
    output_dir: str | Path,
    edges: Iterable[TransformEdge],
    include_dynamic: bool = False,
) -> list[str]:
    from lidar2lidar.extrinsic_io import extrinsics_filename, save_extrinsics_yaml

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for edge in sorted(
        edges, key=lambda item: (item.parent_frame, item.child_frame, item.source_topic)
    ):
        if not include_dynamic and not edge.is_static:
            continue
        file_path = directory / extrinsics_filename(edge.parent_frame, edge.child_frame)
        save_extrinsics_yaml(
            str(file_path),
            parent_frame=edge.parent_frame,
            child_frame=edge.child_frame,
            matrix=edge.transform,
            stamp_ns=edge.timestamp_ns,
            metadata={
                "source_topic": edge.source_topic,
                "is_static": bool(edge.is_static),
            },
        )
        saved_paths.append(str(file_path))
    return saved_paths


def build_transform_graph(
    edges: Iterable[TransformEdge],
) -> dict[str, dict[str, np.ndarray]]:
    graph: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for edge in edges:
        # Apollo tf stores the child pose in the parent frame, so the matrix maps
        # points from child coordinates into parent coordinates.
        graph[edge.child_frame][edge.parent_frame] = edge.transform
        graph[edge.parent_frame][edge.child_frame] = np.linalg.inv(edge.transform)
    return graph


def merge_transform_edges(
    primary_edges: Iterable[TransformEdge], secondary_edges: Iterable[TransformEdge]
) -> list[TransformEdge]:
    merged: dict[tuple[str, str], TransformEdge] = {}
    for edge in secondary_edges:
        merged[(edge.parent_frame, edge.child_frame)] = edge
    for edge in primary_edges:
        merged[(edge.parent_frame, edge.child_frame)] = edge
    return sorted(
        merged.values(),
        key=lambda item: (item.parent_frame, item.child_frame, item.source_topic),
    )


def lookup_transform(
    graph: dict[str, dict[str, np.ndarray]], source_frame: str, target_frame: str
) -> np.ndarray | None:
    if source_frame == target_frame:
        return np.eye(4, dtype=float)
    if source_frame not in graph or target_frame not in graph:
        return None

    visited = {source_frame}
    queue = deque([(source_frame, np.eye(4, dtype=float))])
    while queue:
        current_frame, current_transform = queue.popleft()
        for next_frame, step_transform in graph[current_frame].items():
            if next_frame in visited:
                continue
            next_transform = step_transform @ current_transform
            if next_frame == target_frame:
                return next_transform
            visited.add(next_frame)
            queue.append((next_frame, next_transform))
    return None


def render_tf_tree(edges: Iterable[TransformEdge]) -> str:
    lines = ["TF edges found in record:"]
    for edge in sorted(
        edges, key=lambda item: (item.parent_frame, item.child_frame, item.source_topic)
    ):
        kind = "static" if edge.is_static else "dynamic"
        lines.append(
            f"- [{kind}] {edge.parent_frame} -> "
            f"{edge.child_frame} ({edge.source_topic})"
        )
    return "\n".join(lines)


def tf_tree_payload(edges: Iterable[TransformEdge]) -> dict:
    return {
        "edges": [
            {
                "parent_frame": edge.parent_frame,
                "child_frame": edge.child_frame,
                "source_topic": edge.source_topic,
                "timestamp_ns": edge.timestamp_ns,
                "is_static": bool(edge.is_static),
            }
            for edge in sorted(
                edges,
                key=lambda item: (
                    item.parent_frame,
                    item.child_frame,
                    item.source_topic,
                ),
            )
        ]
    }


def analyze_pointcloud_roots(
    pointcloud_frames: Iterable[str], edges: Iterable[TransformEdge]
) -> dict:
    frames = sorted({frame for frame in pointcloud_frames if frame})
    indegree = {frame: 0 for frame in frames}
    adjacency = {frame: set() for frame in frames}

    for edge in edges:
        if not edge.is_static:
            continue
        if edge.parent_frame in indegree and edge.child_frame in indegree:
            indegree[edge.child_frame] += 1
            adjacency[edge.parent_frame].add(edge.child_frame)
            adjacency[edge.child_frame].add(edge.parent_frame)

    root_frames = sorted(frame for frame, degree in indegree.items() if degree == 0)
    disconnected_frames = sorted(
        frame for frame, neighbors in adjacency.items() if not neighbors
    )
    preferred_root_frame = root_frames[0] if len(root_frames) == 1 else None

    return {
        "pointcloud_frames": frames,
        "root_frames": root_frames,
        "preferred_root_frame": preferred_root_frame,
        "disconnected_frames": disconnected_frames,
        "has_unique_root": preferred_root_frame is not None,
    }


def find_missing_transform_frames(
    graph: dict[str, dict[str, np.ndarray]],
    base_frame: str,
    pointcloud_frames: Iterable[str],
) -> list[str]:
    missing = []
    for frame in sorted(
        {frame for frame in pointcloud_frames if frame and frame != base_frame}
    ):
        if lookup_transform(graph, frame, base_frame) is None:
            missing.append(frame)
    return missing


def voxel_overlap_ratio(
    source_cloud: o3d.geometry.PointCloud,
    target_cloud: o3d.geometry.PointCloud,
    source_to_target: np.ndarray,
    voxel_size: float,
) -> float:
    _require_open3d()
    if len(source_cloud.points) == 0 or len(target_cloud.points) == 0:
        return 0.0

    source_copy = copy.deepcopy(source_cloud)
    source_copy.transform(source_to_target)
    source_copy = source_copy.voxel_down_sample(voxel_size)
    target_copy = target_cloud.voxel_down_sample(voxel_size)

    source_points = np.asarray(source_copy.points)
    target_points = np.asarray(target_copy.points)
    if source_points.size == 0 or target_points.size == 0:
        return 0.0

    source_voxels = np.unique(
        np.floor(source_points / voxel_size).astype(np.int64), axis=0
    )
    target_voxels = np.unique(
        np.floor(target_points / voxel_size).astype(np.int64), axis=0
    )
    source_set = {tuple(item) for item in source_voxels.tolist()}
    target_set = {tuple(item) for item in target_voxels.tolist()}
    if not source_set or not target_set:
        return 0.0

    return len(source_set & target_set) / min(len(source_set), len(target_set))


def distance_overlap_ratio(
    source_cloud: o3d.geometry.PointCloud,
    target_cloud: o3d.geometry.PointCloud,
    source_to_target: np.ndarray,
    distance_threshold_m: float,
    voxel_size: float = 0.25,
) -> float:
    """Compute distance-based overlap fraction free of voxel boundary quantization."""
    _require_open3d()
    if len(source_cloud.points) == 0 or len(target_cloud.points) == 0:
        return 0.0
    from scipy.spatial import cKDTree

    source_down = source_cloud.voxel_down_sample(voxel_size)
    target_down = target_cloud.voxel_down_sample(voxel_size)
    src_pts = np.asarray(source_down.points, dtype=np.float64)
    tgt_pts = np.asarray(target_down.points, dtype=np.float64)
    if len(src_pts) == 0 or len(tgt_pts) == 0:
        return 0.0
    src_in_tgt = src_pts @ source_to_target[:3, :3].T + source_to_target[:3, 3]
    d_st, _ = cKDTree(tgt_pts).query(src_in_tgt, k=1)
    d_ts, _ = cKDTree(src_in_tgt).query(tgt_pts, k=1)
    fit_st = float(np.mean(d_st <= distance_threshold_m))
    fit_ts = float(np.mean(d_ts <= distance_threshold_m))
    return float(max(fit_st, fit_ts))


def select_se3_medoid_index(transforms: list[np.ndarray]) -> int:
    """Pick the transform with minimum total SE(3) distance to all others."""
    if len(transforms) <= 1:
        return 0
    count = len(transforms)
    dists = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(i + 1, count):
            d = transform_delta_metrics(transforms[i], transforms[j])
            val = d["translation_norm_m"] / 0.1 + d["rotation_deg"] / 1.0
            dists[i, j] = dists[j, i] = val
    return int(np.argmin(np.sum(dists, axis=1)))


def compute_scene_observability(
    source_cloud: o3d.geometry.PointCloud,
    target_cloud: o3d.geometry.PointCloud,
    transformation: np.ndarray,
    *,
    eval_voxel_size: float = 0.15,
    eval_distance_m: float = 0.35,
    ground_margin_m: float = 0.22,
) -> dict:
    """Compute unified overlap, non-ground support, and XY directional metrics."""
    _require_open3d()
    from scipy.spatial import cKDTree

    from lidar2lidar.semantic_registration import _fit_dominant_ground

    src_down = source_cloud.voxel_down_sample(eval_voxel_size)
    tgt_down = target_cloud.voxel_down_sample(eval_voxel_size)
    src_pts = np.asarray(src_down.points, dtype=np.float64)
    tgt_pts = np.asarray(tgt_down.points, dtype=np.float64)
    if len(src_pts) == 0 or len(tgt_pts) == 0:
        return {
            "eval_fitness": 0.0,
            "eval_rmse_m": None,
            "matched_count": 0,
            "non_ground_matched_count": 0,
            "non_ground_fitness": 0.0,
            "non_ground_rmse_m": None,
            "horizontal_normal_ratio": 0.0,
            "wall_direction_bins": 0,
            "feature_status": "insufficient",
            "recapture_advice": "点云为空，请检查采集数据。",
        }

    ev = o3d.pipelines.registration.evaluate_registration(
        src_down, tgt_down, eval_distance_m, transformation
    )
    matched_count = int(len(ev.correspondence_set))

    # Separate ground from non-ground structures in target & transformed source
    src_in_tgt = src_pts @ transformation[:3, :3].T + transformation[:3, 3]
    g_tgt_mask, n_tgt_gnd = _fit_dominant_ground(tgt_pts, dist_thresh_m=ground_margin_m)
    if np.any(g_tgt_mask):
        z_gnd = float(np.median(tgt_pts[g_tgt_mask, 2]))
        tgt_ng_mask = ~g_tgt_mask & (tgt_pts[:, 2] > z_gnd + 0.12)
        src_ng_mask = (
            np.abs((src_in_tgt - tgt_pts[g_tgt_mask].mean(axis=0)) @ n_tgt_gnd)
            > ground_margin_m
        )
        src_ng_mask &= src_in_tgt[:, 2] > z_gnd + 0.12
    else:
        tgt_ng_mask = np.ones(len(tgt_pts), dtype=bool)
        src_ng_mask = np.ones(len(src_in_tgt), dtype=bool)

    tgt_ng = tgt_pts[tgt_ng_mask]
    src_ng = src_in_tgt[src_ng_mask]
    ng_matched = 0
    ng_fitness = 0.0
    ng_rmse = None
    horiz_ratio = 0.0
    wall_bins = 0

    if len(src_ng) >= 5 and len(tgt_ng) >= 5:
        d_ng, nn_ng = cKDTree(tgt_ng).query(src_ng, k=1)
        inliers = d_ng <= eval_distance_m
        ng_matched = int(np.sum(inliers))
        ng_fitness = float(np.mean(inliers))
        if ng_matched > 0:
            ng_rmse = float(np.sqrt(np.mean(d_ng[inliers] ** 2)))
            tgt_ng_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt_ng))
            tgt_ng_cloud.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=20)
            )
            matched_normals = np.asarray(tgt_ng_cloud.normals)[
                np.unique(nn_ng[inliers])
            ]
            vertical_wall = matched_normals[np.abs(matched_normals[:, 2]) < 0.45]
            if len(vertical_wall) >= 3:
                nxy = vertical_wall[:, :2]
                norms = np.linalg.norm(nxy, axis=1, keepdims=True)
                nxy = nxy[norms[:, 0] > 1e-6] / norms[norms[:, 0] > 1e-6]
                if len(nxy) >= 3:
                    scatter = (nxy.T @ nxy) / float(len(nxy))
                    eigs = np.linalg.eigvalsh(scatter)
                    horiz_ratio = float(max(eigs[0], 0.0) / max(eigs[-1], 1e-9))
                    ang = np.degrees(np.arctan2(nxy[:, 1], nxy[:, 0])) % 180.0
                    wall_bins = int(len(set(np.floor(ang / 15.0).astype(int).tolist())))

    advice = []
    if ng_matched < 80:
        advice.append(
            f"有效非地面重叠结构点偏少({ng_matched}点<80)，"
            "建议靠近建筑墙角/集装箱/立柱重新采集"
        )
    if wall_bins < 2 or horiz_ratio < 0.02:
        advice.append(
            f"水平立面法向方向单一(方向bin={wall_bins}, λ_min/λ_max={horiz_ratio:.3f})，"
            "缺少正交墙面或立柱约束，建议增加转角结构"
        )
    status = "healthy" if not advice else "weak_features"
    return {
        "eval_fitness": float(ev.fitness),
        "eval_rmse_m": float(ev.inlier_rmse) if matched_count > 0 else None,
        "matched_count": matched_count,
        "non_ground_matched_count": ng_matched,
        "non_ground_fitness": ng_fitness,
        "non_ground_rmse_m": ng_rmse,
        "horizontal_normal_ratio": horiz_ratio,
        "wall_direction_bins": wall_bins,
        "feature_status": status,
        "recapture_advice": "; ".join(advice) if advice else "特征充足",
    }


def rotation_angle_degrees(rotation_matrix: np.ndarray) -> float:
    trace = np.clip((np.trace(rotation_matrix) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def transform_delta_metrics(
    initial_transform: np.ndarray, refined_transform: np.ndarray
) -> dict[str, float]:
    delta = refined_transform @ np.linalg.inv(initial_transform)
    return {
        "translation_norm_m": float(np.linalg.norm(delta[:3, 3])),
        "rotation_deg": rotation_angle_degrees(delta[:3, :3]),
    }


def compute_information_metrics(
    source_cloud: o3d.geometry.PointCloud,
    target_cloud: o3d.geometry.PointCloud,
    transformation: np.ndarray,
    max_correspondence_distance: float,
    downsample_voxel_size: float,
) -> dict:
    _require_open3d()
    source_eval = source_cloud.voxel_down_sample(downsample_voxel_size)
    target_eval = target_cloud.voxel_down_sample(downsample_voxel_size)
    info_matrix = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source_eval,
        target_eval,
        max_correspondence_distance,
        transformation,
    )
    eigenvalues = np.linalg.eigvalsh(info_matrix)
    positive = eigenvalues[eigenvalues > 1e-9]
    if len(positive) >= 2:
        condition_number = float(positive[-1] / positive[0])
    else:
        condition_number = float("inf")

    degenerate = bool(len(positive) < 6 or condition_number > 1e6)
    return {
        "matrix": info_matrix.tolist(),
        "eigenvalues": [float(value) for value in eigenvalues.tolist()],
        "condition_number": condition_number,
        "degenerate": degenerate,
    }


def compute_anisotropic_information_matrix(
    source_cloud: o3d.geometry.PointCloud,
    target_cloud: o3d.geometry.PointCloud,
    transformation: np.ndarray,
    *,
    max_correspondence_distance: float = 0.35,
    downsample_voxel_size: float = 0.16,
) -> np.ndarray | None:
    """Compute point-to-plane 6x6 Fisher info in right-source [rot, trans] tangent."""
    _require_open3d()
    from scipy.spatial import cKDTree

    src_down = source_cloud.voxel_down_sample(downsample_voxel_size)
    tgt_down = target_cloud.voxel_down_sample(downsample_voxel_size)
    src_pts = np.asarray(src_down.points, dtype=np.float64)
    tgt_pts = np.asarray(tgt_down.points, dtype=np.float64)
    if len(src_pts) < 10 or len(tgt_pts) < 10:
        return None
    tgt_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(downsample_voxel_size * 2.5, 0.5), max_nn=25
        )
    )
    tgt_normals = np.asarray(tgt_down.normals, dtype=np.float64)
    rot = np.asarray(transformation[:3, :3], dtype=np.float64)
    trans = np.asarray(transformation[:3, 3], dtype=np.float64)
    src_in_tgt = src_pts @ rot.T + trans
    dists, nn_idx = cKDTree(tgt_pts).query(src_in_tgt, k=1)
    inliers = dists <= max_correspondence_distance
    if int(np.sum(inliers)) < 12:
        return None
    p_sel = src_pts[inliers]
    n_sel = tgt_normals[nn_idx[inliers]]
    n_rot = n_sel @ rot
    j_rot = np.cross(p_sel, n_rot)
    jac = np.hstack([j_rot, n_rot])
    H = jac.T @ jac
    reg_scale = 0.02 * float(len(p_sel))
    H += reg_scale * np.diag([0.05, 0.05, 0.05, 1.0, 1.0, 1.0])
    return 0.5 * (H + H.T)
