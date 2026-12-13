"""Compare fixed and learned fitting on copies of one QuadriFlow mesh."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_dataset import load_package, open_scene, write_json


def compare(addon, core, source_obj, args, layers):
    from importlib import import_module

    quad = import_module(f"{addon.__name__}.quad_retopo")
    context = bpy.context
    original = addon.read_mesh_buffers(source_obj.data)
    settings = context.scene.ai_retopo_settings
    settings.quad_target = args.budget
    start = perf_counter()
    baseline, source = quad.create_quadriflow_base(core, context, source_obj, settings,
                                                    suffix="QuadriFlow", voxel_fraction=args.voxel_fraction)
    base_seconds = perf_counter() - start
    quads = addon.read_mesh_buffers(baseline.data)
    triangles = addon.read_mesh_buffers(baseline.data, triangulate=True)
    objects = {"QuadriFlow": baseline}
    scales = {}
    fit_seconds = {}
    # Record both guarded candidates, without selectively reverting a worse fit.
    for label, model in (("Fixed", None), ("GNN", layers)):
        start = perf_counter()
        fitted, scales[label] = quad.fit_positions(core, source, quads, triangles, model)
        fit_seconds[label] = perf_counter() - start
        result = baseline.copy()
        result.data = baseline.data.copy()
        result.name = f"{source_obj.name}_{label}"
        context.collection.objects.link(result)
        result.data.vertices.foreach_set("co", fitted)
        result.data.update()
        objects[label] = result

    lods = {}
    for label, obj in objects.items():
        pos, corners, offsets = addon.read_mesh_buffers(obj.data)
        if (corners, offsets) != quads[1:] or obj.matrix_world != source_obj.matrix_world:
            raise RuntimeError("The quad layouts or placement differ")
        # Fix the tessellation across methods so surface metrics measure only
        # vertex displacements, even when Blender switches a quad diagonal.
        lods[label] = (pos, triangles[1], triangles[2])
    if addon.read_mesh_buffers(source_obj.data) != original:
        raise RuntimeError("The source mesh changed")

    coordinates = [source[0], *(mesh[0] for mesh in lods.values())]
    frame = [extreme(extreme(pos[axis::3]) for pos in coordinates)
             for extreme in (min, max) for axis in range(3)]
    methods = {}
    for label, mesh in lods.items():
        rms, p95, maximum = core.compare_surfaces(source, mesh, args.samples)
        _, views, _, diagonal = core.compare_silhouettes(source, mesh, 1024, [], frame)
        moved = sum(any(mesh[0][i + j] != quads[0][i + j] for j in range(3))
                    for i in range(0, len(quads[0]), 3))
        entry = dict(rms=rms, p95=p95, maximum=maximum, silhouette=[v[0] for _, v in views] + [diagonal],
                     fit_seconds=fit_seconds.get(label, 0.0), edge_counts=core.topology_counts(mesh),
                     guard_scale=scales.get(label), moved_vertices=moved)
        methods[label] = entry
        obj = objects[label]
        obj["surface_rms_percent"] = rms
        obj["surface_p95_percent"] = p95
        obj.show_wire = True
        obj.show_all_edges = True

    return dict(source_triangles=len(source[2]) - 1, base_seconds=base_seconds,
                quads=len(quads[2]) - 1, triangles=len(triangles[2]) - 1, methods=methods), objects


def save_scene(source, objects, result, path):
    context = bpy.context
    bpy.ops.object.select_all(action="DESELECT")
    source.hide_set(True)
    source.hide_render = True
    for label, obj in objects.items():
        obj.hide_set(label != "GNN")
        obj.hide_render = label != "GNN"
    active = objects["GNN"]
    context.view_layer.objects.active = active
    active.select_set(True)
    center = active.matrix_world @ (sum((Vector(c) for c in active.bound_box), Vector()) / 8)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "SOLID"
                area.spaces.active.region_3d.view_location = center
                area.spaces.active.region_3d.view_distance = max(active.dimensions) * 1.6
    bpy.data.texts.new("Quad comparison").write(json.dumps(result, indent=2))
    bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip", type=Path, default=ROOT / "ai_retopo_bridge-linux-x64.zip")
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--samples", type=int, default=25000)
    parser.add_argument("--voxel-fraction", type=float, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--scene", help="Save a comparison scene for this object")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.voxel_fraction is not None and not 0.001 <= args.voxel_fraction <= 0.1:
        parser.error("--voxel-fraction must be between 0.001 and 0.1")
    names = json.loads((ROOT / "benchmarks/blend_split.json").read_text(encoding="utf-8"))[args.split]
    if args.scene is not None and args.scene not in names:
        parser.error("--scene must name an object from the selected split")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        package = Path(tmp)
        addon, core = load_package(args.zip, package)
        if core.MESH_API_VERSION != addon._MESH_API_VERSION:
            raise RuntimeError("Wrong extension wheel")
        model_bytes = (package / "gnn_model.json").read_bytes()
        artifact = json.loads(model_bytes)
        if set(names) & set(artifact["training"]):
            raise ValueError("Training and test assets overlap")
        layers = [(layer["w"], layer["b"]) for layer in artifact["models"]["gnn"]["layers"]]
        report = dict(split=args.split, model_sha256=sha256(model_bytes).hexdigest(),
                      package_sha256=sha256(args.zip.read_bytes()).hexdigest(),
                      epochs=artifact["epochs"], target_quads=args.budget, samples_per_direction=args.samples,
                      voxel_fraction=args.voxel_fraction, blender=bpy.app.version_string,
                      silhouette_views=["XY", "XZ", "YZ", "diagonal"], assets=[])
        for name in names:
            source, = open_scene(ROOT / "blend" / f"{name}.blend")
            addon.register()
            try:
                result, objects = compare(addon, core, source, args, layers)
                row = dict(asset=name, **result)
                if name == args.scene:
                    save_scene(source, objects, row, args.output / f"{name}-quad-comparison.blend")
            except ValueError as exc:
                row = dict(asset=name, error=str(exc))
            finally:
                addon.unregister()
            report["assets"].append(row)
            write_json(args.output / "quad-comparison.json", report)
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
