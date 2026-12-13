"""Run inside Blender: see benchmarks/README.md."""

import argparse
from array import array
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import bpy
from mathutils import Vector


# Fixed XY masks in normalized bounds of the Grab3D full-quality humpback.
HUMPBACK_REGIONS = {
    "negative_x_flipper": (0, (0.0, 0.28, 0.32, 0.46)),
    "positive_x_flipper": (0, (0.68, 0.28, 1.0, 0.46)),
    "tail": (0, (0.0, 0.91, 1.0, 1.0)),
}


def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def triangle_count(mesh):
    mesh.calc_loop_triangles()
    return len(mesh.loop_triangles)


def decimate(source, ratio):
    modifier = source.modifiers.new("Benchmark Collapse", "DECIMATE")
    try:
        modifier.ratio = ratio
        modifier.use_collapse_triangulate = True
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(source.evaluated_get(depsgraph), depsgraph=depsgraph)
    finally:
        source.modifiers.remove(modifier)
    obj = bpy.data.objects.new("Decimate LOD", mesh)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = source.matrix_world.copy()
    return obj


def remove(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)


def timed(make):
    start = perf_counter()
    obj = make()
    bpy.context.view_layer.update()
    return obj, perf_counter() - start


def match_ratio(source, target, original):
    lo, hi = 0.0, 1.0
    ratio = target / original
    best = (math.inf, ratio)
    for _ in range(18):
        obj = decimate(source, ratio)
        count = triangle_count(obj.data)
        remove(obj)
        best = min(best, (abs(count - target), ratio))
        if count == target:
            break
        if count < target:
            lo = ratio
        else:
            hi = ratio
        ratio = (lo + hi) / 2
    return best[1]


def render_views(objects, output):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1100
    scene.render.resolution_y = 760
    scene.render.resolution_percentage = 100
    shading = scene.display.shading
    shading.color_type = "SINGLE"
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    original = objects["original"]
    bounds = [original.matrix_world @ Vector(v) for v in original.bound_box]
    center = sum(bounds, Vector()) / len(bounds)
    diagonal = max((a - b).length for a in bounds for b in bounds)
    camera = bpy.data.objects.new("Comparison camera", bpy.data.cameras.new("Comparison camera"))
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = diagonal * 1.22
    camera.data.clip_end = diagonal * 10
    scene.camera = camera
    try:
        views = [("side", (1, 0, 0)), ("front", (0, -1, 0)), ("top", (0, 0, 1))]
        for label, axis in views:
            direction = Vector(axis)
            camera.location = center + direction * diagonal * 2
            camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
            for name, obj in objects.items():
                for other in objects.values():
                    other.hide_render = other != obj
                scene.render.filepath = str(output / f"{label}-{name}.png")
                bpy.ops.render.render(write_still=True)
    finally:
        for obj in objects.values():
            obj.hide_render = False


def benchmark_chain(addon, core, source, settings, args, output):
    context = bpy.context
    budgets = addon.parse_lod_budgets(args.chain_budgets)
    original = addon.read_mesh_buffers(source.data, triangulate=True)
    report = {"budgets": budgets, "source_triangles": triangle_count(source.data)}

    def run_chain():
        return addon.create_lod_chain(core, context, source, settings, budgets)

    def run_separate():
        levels = []
        for budget in budgets:
            settings.target_face_count = budget
            obj, _, _ = addon.create_triangle_lod(core, context, source, settings)
            levels.append(obj)
        return None, levels

    for mode in ("ordinary", "surface_priority"):
        settings.refine_surface = mode == "surface_priority"
        methods = [("chain", run_chain), ("separate", run_separate)]
        measurements = {name: [] for name, _ in methods}
        geometry = {}
        for i in range(args.runs + 1):  # First pass is a warm-up.
            for name, run in methods if i % 2 == 0 else reversed(methods):
                (collection, objects), seconds = timed(run)
                if i:
                    measurements[name].append(seconds)
                if i == args.runs:
                    geometry[name] = [addon.read_mesh_buffers(obj.data, triangulate=True) for obj in objects]
                for obj in objects:
                    remove(obj)
                if collection is not None:
                    bpy.data.collections.remove(collection)
        report[mode] = {
            "median_seconds": {name: median(values) for name, values in measurements.items()},
            "levels": [
                {
                    "budget": budget,
                    "identical_buffers": chain == separate,
                    **{name: {
                        "triangles": len(mesh[2]) - 1,
                        "rms_percent_bbox": core.compare_surfaces(original, mesh, args.samples)[0],
                    } for name, mesh in (("chain", chain), ("separate", separate))},
                }
                for budget, chain, separate in zip(budgets, geometry["chain"], geometry["separate"], strict=True)
            ],
        }
    text = json.dumps(report, indent=2)
    (output / "chain-metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def pilot_patches(core, addon, source, args, output):
    # Asset-specific boxes in normalized original local coordinates, frozen before the sweep.
    patches = {
        "body": (0.32, 0.25, 0.0, 0.68, 0.65, 1.0),
        "flipper_negative_x": (0.0, 0.28, 0.0, 0.32, 0.46, 1.0),
        "flipper_positive_x": (0.68, 0.28, 0.0, 1.0, 0.46, 1.0),
        "tail": (0.0, 0.91, 0.0, 1.0, 1.0, 1.0),
    }
    budgets = [40000, 20000, 10000]
    weights = (0.5, 2.0, 4.0)
    seeds = (10, 23)
    original = addon.read_mesh_buffers(source.data, triangulate=True)
    source_count = len(original[2]) - 1
    if source_count != 219982:
        raise ValueError("The humpback pilot expects the Full Quality 219982-triangle GLB")
    baseline = core.simplify_lod_chain(
        *original, {"target_face_count": budgets[0], "face_type": "TRIANGLES",
                    "symmetry_axis": "NONE", "preserve_boundary": True,
                    "preserve_sharp": True, "sharp_angle_degrees": 45.0}, budgets,
    )
    limits = [[extreme(p[i] for p in source.bound_box) for i in range(3)] for extreme in (min, max)]
    rows = []
    for name, box in patches.items():
        bounds = [limits[0][i % 3] + t * (limits[1][i % 3] - limits[0][i % 3]) for i, t in enumerate(box)]
        by_budget = {budget: [] for budget in budgets}
        for weight in weights:
            start = perf_counter()
            levels, edges, means = core.simplify_patch(original, budgets, bounds, weight)
            elapsed = perf_counter() - start
            if weight == 2.0 and levels != baseline:
                raise RuntimeError("Neutral patch weight does not reproduce the fixed-weight baseline")
            for budget, mesh in zip(budgets, levels, strict=True):
                # PyO3 returns Python lists; adapt to the existing buffer API.
                result = tuple(array(kind, values) for kind, values in zip("fii", mesh, strict=True))
                trials = []
                for seed in seeds:
                    values = core.compare_patch(original, result, bounds, args.samples, seed)
                    trials.append({group: {"samples": n, "rms": rms if n else None, "p95": p95 if n else None}
                                   for group, (n, rms, p95) in zip(("local", "outside", "whole"), values, strict=True)})
                rms, p95, maximum = core.compare_surfaces(original, result, args.samples)
                _, views, _, diagonal = core.compare_silhouettes(original, result, args.silhouette_resolution, [])
                by_budget[budget].append({
                    "weight": weight, "triangles": len(mesh[2]) - 1, "chain_seconds": elapsed,
                    "trials": trials, "whole_bidirectional": {"rms": rms, "p95": p95, "max": maximum},
                    "silhouette_pair_frame_percent": {**{"XYZ"[u] + "XYZ"[v]: stats[0] for (u, v), stats in views}, "diagonal": diagonal},
                })
        for budget, candidates in by_budget.items():
            winners = []
            matched = all(candidate["triangles"] == budget for candidate in candidates)
            if matched:
                for i in range(len(seeds)):
                    scores = [(c["trials"][i]["local"]["rms"], c["weight"]) for c in candidates
                              if c["trials"][i]["local"]["samples"] >= 200]
                    if len(scores) == len(weights):
                        (first, best), (second, _) = sorted(scores)[:2]
                        if second > 0.0 and (second - first) / second >= 0.01:
                            winners.append(best)
            stable = winners[0] if len(winners) == len(seeds) and len(set(winners)) == 1 else None
            rows.append({
                "patch": name, "bounds": bounds, "budget": budget, "target_ratio": budget / source_count,
                "contour_edges": edges, "mean_features": dict(zip(("bend", "roughness", "relative_area"), means, strict=True)),
                "matched_budget": matched, "stable_local_rms_winner": stable, "candidates": candidates,
            })
    with args.asset.open("rb") as asset:
        asset_digest = file_digest(asset, "sha256").hexdigest()
    report = {
        "schema_version": 1, "asset": args.asset.name,
        "asset_sha256": asset_digest, "source_triangles": source_count,
        "mesh_api_version": core.MESH_API_VERSION, "blender": bpy.app.version_string,
        "seeds": seeds, "samples_per_seed": args.samples, "rows": rows,
    }
    (output / "patch-dataset.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['patch']:23s} {row['budget']:5d}: {row['stable_local_rms_winner']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parents[1] / "ai_retopo_bridge-linux-x64.zip")
    parser.add_argument("--target", type=int, default=20_000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--samples", type=int, default=25_000, help="Samples per surface direction")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--no-scene", action="store_true", help="Write metrics without saving a .blend file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--humpback-patch-pilot", action="store_true", help="Generate local-weight training examples for the full-quality Grab3D humpback")
    mode.add_argument("--chain-budgets", help="Compare a LOD chain against separate runs, e.g. 40000,20000,10000")
    parser.add_argument("--strategies", nargs="+", choices=("baseline", "cached", "optimal", "area", "curvature", "contour-light", "contour", "contour-strong", "refined-area", "adaptive"), default=("contour-strong", "refined-area"))
    parser.add_argument("--silhouette-resolution", type=int, default=1024)
    parser.add_argument("--humpback-regions", action="store_true", help="Measure fixed top-view regions for the Grab3D humpback")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if min(args.runs, args.samples, args.target) < 1:
        parser.error("--runs, --samples and --target must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Test the packaged wheel and Python wrapper, isolated from the Blender profile.
    temporary_package = TemporaryDirectory()
    package = Path(temporary_package.name)
    with ZipFile(args.zip) as archive:
        archive.extractall(package)
        wheels = [path for path in archive.namelist() if path.endswith(".whl")]
    if len(wheels) != 1:
        raise RuntimeError("Expected a single platform wheel")
    with ZipFile(package / wheels[0]) as wheel:
        wheel.extractall(package / "native")
    sys.path.insert(0, str(package / "native"))
    spec = spec_from_file_location("_whale_benchmark_addon", package / "__init__.py")
    addon = module_from_spec(spec)
    sys.modules[spec.name] = addon
    spec.loader.exec_module(addon)
    import ai_retopo_core as core
    addon.register()
    if args.asset.suffix.lower() == ".blend":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from blend_dataset import open_scene

        source, = open_scene(args.asset.resolve())
    else:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()
        bpy.ops.import_scene.gltf(filepath=str(args.asset.resolve()), merge_vertices=True)
        source, = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    source.name = "Whale original"
    activate(source)
    original_count = triangle_count(source.data)
    settings = bpy.context.scene.ai_retopo_settings
    settings.target_face_count = args.target
    if args.humpback_patch_pilot:
        pilot_patches(core, addon, source, args, output)
        return
    if args.chain_budgets is not None:
        benchmark_chain(addon, core, source, settings, args, output)
        return

    def rust(strategy):
        obj, _, profile = addon.create_triangle_lod(core, bpy.context, source, settings, strategy=strategy)
        return obj, profile

    methods = {}
    ratios = {}
    for strategy in dict.fromkeys(args.strategies):
        obj, _ = rust(strategy)
        count = triangle_count(obj.data)
        print(f"Warm-up: {strategy}, {count}/{args.target} triangles", flush=True)
        remove(obj)
        methods[strategy] = lambda s=strategy: rust(s)
        if count not in ratios:
            ratio = match_ratio(source, count, original_count)
            ratios[count] = ratio
            remove(decimate(source, ratio))
            methods[f"decimate_{count}"] = lambda r=ratio: (decimate(source, r), None)

    times = {name: [] for name in methods}
    profiles = {name: [] for name in methods}
    objects = {}
    for i in range(args.runs):
        ordered = list(methods)
        offset = i % len(ordered)
        for name in ordered[offset:] + ordered[:offset]:
            (obj, profile), elapsed = timed(methods[name])
            times[name].append(elapsed)
            if profile is not None:
                profiles[name].append(profile)
            if i + 1 == args.runs:
                obj.name = name
                objects[name] = obj
            else:
                remove(obj)

    original = addon.read_mesh_buffers(source.data, triangulate=True)
    bounds = [corner for obj in [source, *objects.values()] for corner in obj.bound_box]
    frame = tuple(extreme(p[i] for p in bounds) for extreme in (min, max) for i in range(3))
    regions = HUMPBACK_REGIONS if args.humpback_regions else {}
    report = {
        "blender": bpy.app.version_string,
        "asset": args.asset.name,
        "source_triangles": original_count,
        "source_vertices": len(source.data.vertices),
        "target_triangles": args.target,
        "samples_per_direction": args.samples,
        "decimate_ratios_by_budget": ratios,
    }
    for name, obj in objects.items():
        result = addon.read_mesh_buffers(obj.data, triangulate=True)
        rms, p95, maximum = core.compare_surfaces(original, result, args.samples)
        axis, views, regional_errors, diagonal = core.compare_silhouettes(
            original, result, args.silhouette_resolution, list(regions.values()), frame,
        )
        axes = "XYZ"
        report[name] = {
            "triangles": triangle_count(obj.data),
            "median_seconds": median(times[name]),
            "seconds": times[name],
            "rms_percent_bbox": rms,
            "p95_percent_bbox": p95,
            "sample_max_percent_bbox": maximum,
            "silhouette": {
                "resolution": args.silhouette_resolution,
                "diagonal_difference_percent": diagonal,
                "long_axis": axes[axis],
                "views": {axes[u] + axes[v]: {"difference_percent": values[0], "bands_percent": values[1:]}
                          for (u, v), values in views},
                "regions_percent": dict(zip(regions, regional_errors, strict=True)),
            },
        }
        if profiles[name]:
            report[name]["profile_medians"] = {
                key: median(p[key] for p in profiles[name]) for key in profiles[name][0]
            }
    text = json.dumps(report, indent=2)
    (output / "metrics.json").write_text(text + "\n")
    print(text, flush=True)
    if args.render:
        compared = {"original": source, **objects}
        for obj in compared.values():
            obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        render_views(compared, output)
    # Keep meshes aligned for side-by-side inspection by toggling Outliner visibility.
    for obj in objects.values():
        obj.hide_set(True)
        obj.hide_render = True
    activate(source)
    if not args.no_scene:
        bpy.ops.wm.save_as_mainfile(filepath=str(output / "whale-comparison.blend"))


if __name__ == "__main__":
    main()
