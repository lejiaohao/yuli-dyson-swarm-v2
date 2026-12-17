"""Check exported mesh indices, metre scaling and the representative ray law."""

import json
import math
import struct

import numpy as np

from .far import build_system
from .nodegen import build_near
from .package_geometry import SCENE_FILENAMES


def reflected(incoming, normal):
    incoming = np.asarray(incoming, dtype=float)
    normal = np.asarray(normal, dtype=float)
    return incoming - 2 * np.dot(incoming, normal) * normal


def check_rays():
    near = build_near().meta
    normal = np.array(near["optical_face_normal"])
    incoming = np.array(near["central_incident"])
    expected = np.array(near["central_reflected"])
    np.testing.assert_allclose(reflected(incoming, normal), expected, atol=1e-12)
    angle = math.degrees(math.acos(float(np.dot(incoming, expected))))
    np.testing.assert_allclose(angle, near["turn_deg"], atol=1e-12)

    system = build_system().meta
    for sample in system["shown_ray_bundles"]:
        node = np.asarray(sample["node_au"])
        target = np.asarray(sample["field_au"])
        normal = np.asarray(sample["normal"])
        incident = node / np.linalg.norm(node)
        outgoing = (target - node) / np.linalg.norm(target - node)
        np.testing.assert_allclose(reflected(incident, normal), outgoing, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(node), 0.05, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(target), 1.0, atol=1e-12)
    print("Ray check passed: near chief ray and both system chief rays")


def read_glb(path):
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw)
    if magic != b"glTF" or version != 2 or length != len(raw):
        raise ValueError(f"Invalid GLB header: {path.name}")
    json_length, json_type = struct.unpack_from("<I4s", raw, 12)
    if json_type != b"JSON" or json_length % 4:
        raise ValueError(f"Invalid GLB JSON chunk: {path.name}")
    document = json.loads(raw[20:20 + json_length])
    binary_header = 20 + json_length
    binary_length, binary_type = struct.unpack_from("<I4s", raw, binary_header)
    binary_data = raw[binary_header + 8:]
    if binary_type != b"BIN\0" or len(binary_data) != binary_length:
        raise ValueError(f"Invalid GLB binary chunk: {path.name}")
    return document, binary_data


def accessor_array(document, binary_data, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    components = {"SCALAR": 1, "VEC3": 3}[accessor["type"]]
    dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    array = np.frombuffer(
        binary_data, dtype=dtype, offset=offset,
        count=accessor["count"] * components,
    )
    return array.reshape(accessor["count"], components)


def check_glb(path):
    document, binary_data = read_glb(path)
    vertices = []
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            positions = accessor_array(document, binary_data, primitive["attributes"]["POSITION"])
            normals = accessor_array(document, binary_data, primitive["attributes"]["NORMAL"])
            indices = accessor_array(document, binary_data, primitive["indices"]).ravel()
            if not len(indices) or len(indices) % 3 or indices.max() >= len(positions):
                raise ValueError(f"Invalid triangle indices: {path.name}")
            if not np.isfinite(positions).all():
                raise ValueError(f"Nonfinite position: {path.name}")
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=2e-4)
            vertices.append(positions)
    roots = [node for node in document["nodes"] if "scale" in node]
    expected_scale = 149597870700.0 if "Orbit" in path.name else 1000.0
    for node in roots:
        np.testing.assert_allclose(node["scale"], [expected_scale] * 3, atol=0)
    if len(document["scenes"]) != 2 or not document["cameras"]:
        raise ValueError(f"Missing inspection scene/camera: {path.name}")
    bounds = np.ptp(np.concatenate(vertices), axis=0) * expected_scale
    print(f"{path.name}: valid glTF, all-layer bounds in m = {bounds.round(1).tolist()}")


def check_bundle(output):
    check_rays()
    for filename in SCENE_FILENAMES.values():
        check_glb(output / (filename + ".glb"))
    viewer = (output / "Yuli_Observatory.html").read_text(encoding="utf-8")
    if "__MODEL__" in viewer:
        raise ValueError("Incomplete viewer assembly")
    if "Yuli Dyson Swarm" not in viewer:
        raise ValueError("Missing bundle title")
    print("Standalone viewer is assembled with embedded geometry")
