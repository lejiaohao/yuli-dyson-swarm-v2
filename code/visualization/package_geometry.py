"""Export mesh groups to metre-based glTF and the standalone browser viewer."""

import base64
import gzip
import json
import struct
from pathlib import Path

import numpy as np

from .geo import materials

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parents[1] / "results" / "visualization"
BUILD = ROOT / "build"
AU_METRES = 149597870700.0
GROUP_LABELS = {
    "optics": "Optical assembly",
    "frame": "Primary structure",
    "thermal": "Heat rejection",
    "service": "Service and utilities",
    "rays": "Optical ray diagram",
}
SCENE_FILENAMES = {
    "near": "01_Reflector",
    "far": "02_Converter",
    "system": "03_Orbit_fields",
}


def compact_json(value):
    return json.dumps(
        value, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def srgb_to_linear(value):
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def export_glb(scene, destination):
    """Preserve triangle positions and normals, indexing duplicate vertices."""
    scale = AU_METRES if scene.name == "system" else 1000.0
    document = {
        "asset": {
            "version": "2.0",
            "generator": "Yuli Dyson Swarm System v2",
            "extras": {
                "coordinateConvention": "right-handed, Y up; glTF world units in metres"
            },
        },
        "scene": 0,
        "scenes": [],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [{}],
    }
    binary_data = bytearray()

    def add_node(node):
        index = len(document["nodes"])
        document["nodes"].append(node)
        return index

    def add_accessor(array, target, shape, component_type, include_bounds=False):
        byte_offset = len(binary_data)
        raw = array.tobytes()
        binary_data.extend(raw)
        binary_data.extend(b"\0" * (-len(binary_data) % 4))
        view_index = len(document["bufferViews"])
        document["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": byte_offset,
                "byteLength": len(raw),
                "target": target,
            }
        )
        accessor = {
            "bufferView": view_index,
            "componentType": component_type,
            "count": len(array),
            "type": shape,
        }
        if include_bounds:
            accessor.update(
                min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist()
            )
        index = len(document["accessors"])
        document["accessors"].append(accessor)
        return index

    material_indices = {}
    groups = {}
    for (group, material_name), packed in scene.data.items():
        style = materials[material_name]
        if material_name not in material_indices:
            material_indices[material_name] = len(document["materials"])
            color = [srgb_to_linear(value) for value in style["color"]]
            document["materials"].append(
                {
                    "name": material_name,
                    "doubleSided": True,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": color + [1.0],
                        "metallicFactor": style["metal"],
                        "roughnessFactor": style["rough"],
                    },
                    "emissiveFactor": [value * style["emit"] for value in color],
                }
            )
        vertices = np.asarray(packed, dtype="<f4").reshape(-1, 6)
        if len(vertices) % 3 or not np.isfinite(vertices).all():
            raise ValueError(f"Invalid triangle array in {group}/{material_name}")
        if np.max(np.abs(np.linalg.norm(vertices[:, 3:], axis=1) - 1)) > 2e-4:
            raise ValueError(f"Invalid surface normal in {group}/{material_name}")
        unique_vertices, indices = np.unique(vertices, axis=0, return_inverse=True)
        positions = add_accessor(
            np.ascontiguousarray(unique_vertices[:, :3], dtype="<f4"),
            34962, "VEC3", 5126, include_bounds=True,
        )
        normals = add_accessor(
            np.ascontiguousarray(unique_vertices[:, 3:], dtype="<f4"),
            34962, "VEC3", 5126,
        )
        short_indices = len(unique_vertices) < 65536
        index_accessor = add_accessor(
            indices.flatten().astype("<u2" if short_indices else "<u4"),
            34963, "SCALAR", 5123 if short_indices else 5125,
        )
        mesh_index = len(document["meshes"])
        document["meshes"].append(
            {
                "name": group + " / " + material_name,
                "primitives": [{
                    "attributes": {"POSITION": positions, "NORMAL": normals},
                    "indices": index_accessor,
                    "material": material_indices[material_name],
                    "mode": 4,
                }],
            }
        )
        groups.setdefault(group, []).append(
            add_node({"name": material_name, "mesh": mesh_index})
        )

    # Independent root groups can be shared between glTF scenes. Scale at the
    # roots keeps mesh coordinates in their original, well-conditioned units.
    assemblies = {
        group: add_node({
            "name": GROUP_LABELS[group],
            "children": nodes,
            "scale": [scale] * 3,
        })
        for group, nodes in groups.items()
    }
    direction = np.array(scene.meta["camera"], dtype=float)
    direction /= np.linalg.norm(direction)
    target = np.array(scene.meta["target"], dtype=float)
    span = float(scene.meta["span"])
    right = np.cross((0.0, 1.0, 0.0), direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray([right, up, direction]).T
    matrix[:3, 3] = (target + direction * span * 1.8) * scale
    camera = add_node({
        "name": "Engineering orbit view",
        "camera": 0,
        "matrix": matrix.flatten(order="F").tolist(),
    })
    document["cameras"] = [{
        "name": "Inspection",
        "type": "perspective",
        "perspective": {
            "yfov": 0.6458,
            "znear": scale * span * 0.0005,
            "zfar": scale * span * 8,
        },
    }]
    assembly_nodes = [node for group, node in assemblies.items() if group != "rays"]
    assembly_nodes.append(camera)
    document["scenes"].append({
        "name": SCENE_FILENAMES[scene.name] + " / assembly",
        "nodes": assembly_nodes,
        "extras": scene.meta,
    })
    if "rays" in assemblies:
        document["scenes"].append({
            "name": SCENE_FILENAMES[scene.name] + " / optical paths",
            "nodes": assembly_nodes + [assemblies["rays"]],
        })

    document["buffers"][0]["byteLength"] = len(binary_data)
    json_data = compact_json(document)
    json_data += b" " * (-len(json_data) % 4)
    result = (
        struct.pack("<4sII", b"glTF", 2, 28 + len(json_data) + len(binary_data))
        + struct.pack("<I4s", len(json_data), b"JSON") + json_data
        + struct.pack("<I4s", len(binary_data), b"BIN\0") + binary_data
    )
    if len(result) != struct.unpack_from("<I", result, 8)[0]:
        raise ValueError("Inconsistent GLB file length")
    path = destination / (SCENE_FILENAMES[scene.name] + ".glb")
    path.write_bytes(result)
    return path


def export_geometry(destination=ASSETS):
    from .far import build_far, build_system
    from .nodegen import build_near

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    model = {"materials": materials, "scenes": {}}
    for builder in (build_near, build_far, build_system):
        scene = builder()
        parts = []
        for (group, material_name), packed in scene.data.items():
            raw = np.asarray(packed, dtype="<f4").tobytes()
            parts.append({
                "group": group,
                "material": material_name,
                "count": len(packed) // 6,
                "data": base64.b64encode(raw).decode("ascii"),
            })
        model["scenes"][scene.name] = {"meta": scene.meta, "parts": parts}
        path = export_glb(scene, destination)
        (BUILD / (scene.name + ".json")).write_bytes(compact_json(scene.meta))
        triangles = sum(len(values) // 18 for values in scene.data.values())
        print(f"{scene.name}: {triangles:,} triangles, {path.name}")
    compressed = gzip.compress(compact_json(model), compresslevel=6, mtime=0)
    (BUILD / "geometry.gz").write_bytes(compressed)
    return compressed


def assemble_viewer(compressed, destination=ASSETS):
    """Embed the entire model; the result opens directly over file://."""
    template = (ROOT / "viewer.html").read_text(encoding="utf-8")
    if template.count("__MODEL__") != 1:
        raise ValueError("Viewer template needs exactly one __MODEL__ marker")
    encoded = base64.b64encode(compressed).decode("ascii")
    decoder = (
        "await (async () => {"
        f"const bytes = Uint8Array.from(atob('{encoded}'), c => c.charCodeAt(0));"
        "const input = new Blob([bytes]).stream();"
        "const json = input.pipeThrough(new DecompressionStream('gzip'));"
        "return new Response(json).json();"
        "})()"
    )
    path = Path(destination) / "Yuli_Observatory.html"
    mit = (ROOT.parent / "LICENSE.md").read_text(encoding="utf-8").strip()
    notice = (
        "<!--\nViewer software\n\n" + mit +
        "\n\nEmbedded scientific model data and geometry\n"
        "Copyright (c) 2026 MegastructureCourier, Yuli Dyson Swarm v2\n"
        "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International\n"
        "SPDX-License-Identifier: CC-BY-NC-SA-4.0\n"
        "https://creativecommons.org/licenses/by-nc-sa/4.0/\n"
        "https://github.com/lejiaohao/yuli-dyson-swarm-v2\n-->"
    )
    page = template.replace("__MODEL__", decoder)
    path.write_text(page.replace("<!doctype html>", "<!doctype html>\n" + notice, 1),
                    encoding="utf-8")
    print(f"Offline viewer: {path.name}")
    return path
