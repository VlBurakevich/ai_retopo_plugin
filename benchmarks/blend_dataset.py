"""Inventory local .blend assets and generate the regional-weight pilot inside Blender."""

import argparse
from array import array
from hashlib import file_digest, sha256 as hash_bytes
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import bpy

SCHEMA_VERSION = 2
WEIGHTS = (0.5, 2.0, 4.0)
SEEDS = (10, 23)


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False, load_ui=False)
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and not obj.hide_render]


def inspect(path):
    meshes = []
    for obj in open_scene(path):
        obj.data.calc_loop_triangles()
        meshes.append({"name": obj.name, "triangles": len(obj.data.loop_triangles)})
    return {"file": path.name, "meshes": sorted(meshes, key=lambda x: (-x["triangles"], x["name"]))}


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_package(archive, directory):
    with ZipFile(archive) as package:
        package.extractall(directory)
        wheel, = [name for name in package.namelist() if name.endswith(".whl")]
    native = directory / "native"
    with ZipFile(directory / wheel) as binary:
        binary.extractall(native)
    sys.path.insert(0, str(native))
    spec = spec_from_file_location("_dataset_addon", directory / "__init__.py")
    addon = module_from_spec(spec)
    sys.modules[spec.name] = addon
    spec.loader.exec_module(addon)
    import ai_retopo_core
    return addon, ai_retopo_core


def preferred_weight(candidates, budget):
    if any(c["triangles"] != budget for c in candidates):
        return None
    baseline = next(c for c in candidates if c["weight"] == 2.0)
    safe = []
    for candidate in candidates:
        if candidate is baseline:
            continue
        if all(
            local[0] >= 200 and local[1] < ref_local[1] and local[1] <= 0.99 * ref_local[1]
            and local[2] <= 1.01 * ref_local[2]
            and outside[1] <= 1.01 * ref_outside[1]
            and whole[1] <= 1.01 * ref_whole[1]
            for (local, outside, whole), (ref_local, ref_outside, ref_whole)
            in zip(candidate["probes"], baseline["probes"], strict=True)
        ) and candidate["surface"][0] <= 1.01 * baseline["surface"][0] and candidate["surface"][1] <= 1.01 * baseline["surface"][1]:
            safe.append(candidate)
    if not safe:
        return None
    # Do not assign a winner if the best eligible action changes with the probe seed.
    def score(candidate, seed_index):
        return candidate["probes"][seed_index][0][1]

    first = min(safe, key=lambda c: score(c, 0))
    if any(
        not score(first, i) < score(other, i) or score(first, i) > 0.99 * score(other, i)
        for other in safe if other is not first for i in range(len(first["probes"]))
    ):
        return None
    return first["weight"]


def mesh_input(path, addon, core):
    meshes = open_scene(path)
    if len(meshes) != 1:
        raise ValueError(f"{path.name}: expected exactly one renderable mesh, found {len(meshes)}")
    raw = addon.read_mesh_buffers(meshes[0].data, triangulate=True)
    original = tuple(array(kind, data) for kind, data in zip("fii", core.weld_positions(raw), strict=True))
    source_vertices = len(raw[0]) // 3
    return original, source_vertices


def target_budgets(count):
    # Match source parity for closed manifold inputs; record actual counts regardless.
    return [2 * (count * percentage // 200) + count % 2 for percentage in (20, 10, 5)]


def generate_asset(path, addon, core, metadata):
    samples = metadata["samples"]
    original, source_vertices = mesh_input(path, addon, core)
    count = len(original[2]) - 1
    budgets = target_budgets(count)
    rows = []
    skipped = []
    baseline_surfaces = {}
    baseline_hashes = {}
    for index, bounds in enumerate(core.select_patches(original)):
        levels = [[] for _ in budgets]
        for weight in WEIGHTS:
            try:
                results, edges, features = core.simplify_patch(original, budgets, bounds, weight)
            except ValueError as exc:
                if weight != WEIGHTS[0] or str(exc) != "В области нет контурных рёбер для эксперимента.":
                    raise
                skipped.append({"patch": index, "reason": "no_contour_edges"})
                break
            for budget, candidates, mesh in zip(budgets, levels, results, strict=True):
                buffers = tuple(array(kind, data) for kind, data in zip("fii", mesh, strict=True))
                if weight == 2.0:
                    # The neutral action is the same whole-mesh solve for every box.
                    fingerprint = tuple(hash_bytes(buffer).digest() for buffer in buffers)
                    if baseline_hashes.setdefault(budget, fingerprint) != fingerprint:
                        raise RuntimeError(f"Neutral result changed across patches: {path.name}, {budget}")
                    if budget not in baseline_surfaces:
                        baseline_surfaces[budget] = core.compare_surfaces(original, buffers, samples)
                    surface = baseline_surfaces[budget]
                else:
                    surface = core.compare_surfaces(original, buffers, samples)
                candidates.append({
                    "weight": weight, "triangles": len(mesh[2]) - 1,
                    "probes": [core.compare_patch(original, buffers, bounds, samples, seed) for seed in SEEDS],
                    "surface": surface,
                })
            del results
        else:
            for budget, candidates in zip(budgets, levels, strict=True):
                rows.append({
                    "patch": index, "bounds": bounds, "budget": budget, "target_ratio": budget / count,
                    "contour_edges": edges,
                    "mean_features": dict(zip(("bend", "roughness", "relative_area"), features, strict=True)),
                    "matched_budget": all(c["triangles"] == budget for c in candidates),
                    "preferred_weight": preferred_weight(candidates, budget), "candidates": candidates,
                })
    return {**metadata,
            "source_triangles": count, "source_vertices": source_vertices,
            "welded_vertices": len(original[0]) // 3, "rows": rows, "skipped_patches": skipped}


def compare_algorithms(path, addon, core, args):
    original, source_vertices = mesh_input(path, addon, core)
    count = len(original[2]) - 1
    options = dict(face_type="TRIANGLES", symmetry_axis="NONE", preserve_boundary=True,
                   preserve_sharp=True, sharp_angle_degrees=45.0)
    rows = []
    for ratio in (0.20, 0.10, 0.05):
        target = 2 * (int(count * ratio) // 2) + count % 2
        methods = {}
        measured = []
        experiments = (
            ("qem", lambda: core.profile_simplify_mesh(*original, options={**options, "target_face_count": target}, strategy="contour-strong")),
        )
        if args.compare_priority:
            experiments += tuple(
                (name, lambda p=policy, f=flexible: core.simplify_regional_lod(original, target, p, flexible=f))
                for name, policy, flexible in (
                    ("regional_seams", "seams", False),
                    ("regional_detail_flex", "detail", True),
                    ("regional_soft", "soft", False),
                    ("regional_soft_strong", "soft-strong", False),
                )
            )
        elif args.compare_regional:
            experiments += tuple(
                (f"regional_{policy}{'_flex' if flexible else ''}",
                 lambda p=policy, f=flexible: core.simplify_regional_lod(original, target, p, flexible=f))
                for policy in ("uniform", "detail") for flexible in (False, True)
            )
        else:
            experiments += (
                ("qem_soft_sharp", lambda: core.profile_simplify_mesh(*original, options={**options, "target_face_count": target}, strategy="soft-sharp")),
                ("cluster", lambda: (core.cluster_mesh(original, target), None)),
                ("cluster_boundary", lambda: (core.cluster_mesh(original, target, preserve_boundary=True), None)),
            )
        for name, run in experiments:
            times = []
            for _ in range(args.repeats):
                start = perf_counter()
                mesh, profile = run()
                times.append(perf_counter() - start)
            result = tuple(array(kind, data) for kind, data in zip("fii", mesh, strict=True))
            triangles = len(mesh[2]) - 1
            measured.append((name, result, triangles, median(times), profile))
        coordinates = [original[0], *(entry[1][0] for entry in measured)]
        frame = tuple(extreme(extreme(p[i::3]) for p in coordinates)
                      for extreme in (min, max) for i in range(3))
        for name, result, triangles, seconds, profile in measured:
            rms, p95, maximum = core.compare_surfaces(original, result, args.samples)
            _, views, _, diagonal = core.compare_silhouettes(original, result, 1024, [], frame)
            methods[name] = dict(triangles=triangles, seconds=seconds, rms=rms, p95=p95,
                                 sample_max=maximum, silhouette=[v[0] for _, v in views] + [diagonal],
                                 edge_counts=core.topology_counts(result), profile=profile,
                                 within_one_percent=abs(triangles - target) * 100 <= target)
            if name.startswith("regional_"):
                del methods[name]["profile"]
                methods[name]["regions"] = [dict(source=n, budget=b, actual=a, detail=d) for n, b, a, d in profile]
        def comparable(a, b):
            return (a["within_one_percent"] and b["within_one_percent"]
                    and abs(a["triangles"] - b["triangles"]) * 100 <= target)

        if args.compare_regional or args.compare_priority:
            rows.append(dict(target=target, methods=methods, comparable_to_qem={
                name: comparable(methods["qem"], result) for name, result in methods.items()
                if name.startswith("regional_")
            }))
        else:
            rows.append(dict(target=target, matched_within_one_percent=comparable(methods["qem"], methods["cluster"]),
                             guarded_matched_within_one_percent=comparable(methods["qem"], methods["cluster_boundary"]), **methods))
    return dict(asset=path.stem, split=args.split, source_triangles=count, source_vertices=source_vertices,
                welded_vertices=len(original[0]) // 3, samples=args.samples, repeats=args.repeats,
                source_edge_counts=core.topology_counts(original), rows=rows)


def evaluate_policy(path, addon, core, args, predictions):
    original, _ = mesh_input(path, addon, core)
    count = len(original[2]) - 1
    budgets = target_budgets(count)
    boxes = core.select_patches(original)
    features = core.patch_features(original, boxes)
    if set(predictions) != {str(budget) for budget in budgets}:
        raise ValueError(f"{path.name}: expected predictions for budgets {budgets}")
    rows = []
    for budget in budgets:
        weights = predictions[str(budget)]
        if len(weights) != len(boxes) or any(type(w) not in (int, float) or w not in WEIGHTS for w in weights):
            raise ValueError(f"{path.name}: expected one allowed weight per box, in Rust order")
        if any(feature is None and weight != 2.0 for feature, weight in zip(features, weights, strict=True)):
            raise ValueError(f"{path.name}: boxes without contour features require neutral weight 2.0")
        options = dict(target_face_count=budget, face_type="TRIANGLES", symmetry_axis="NONE",
                       preserve_boundary=True, preserve_sharp=True, sharp_angle_degrees=45.0)
        measured = {}
        for name in ("contour", "contour-strong", "contour-4", "adaptive", "policy"):
            timings = []
            for _ in range(args.repeats):
                start = perf_counter()
                if name == "policy":
                    mesh = core.simplify_regions(original, budget, list(zip(boxes, weights, strict=True)))
                else:
                    mesh, _ = core.profile_simplify_mesh(*original, options=options, strategy=name)
                timings.append(perf_counter() - start)
            measured[name] = (tuple(array(kind, data) for kind, data in zip("fii", mesh, strict=True)), median(timings))
        coordinates = [original[0], *(mesh[0][0] for mesh in measured.values())]
        frame = tuple(extreme(extreme(p[i::3]) for p in coordinates)
                      for extreme in (min, max) for i in range(3))
        methods = {}
        for name, (mesh, seconds) in measured.items():
            actual = len(mesh[2]) - 1
            _, views, _, diagonal = core.compare_silhouettes(original, mesh, 1024, [], frame)
            methods[name] = dict(triangles=actual, reached_budget=actual == budget, seconds=seconds,
                                 surface=core.compare_surfaces(original, mesh, args.samples),
                                 edge_counts=core.topology_counts(mesh),
                                 silhouette=[values[0] for _, values in views] + [diagonal])
        rows.append(dict(budget=budget, weights=weights, methods=methods))
    return dict(boxes=boxes, features=features, source_triangles=count, rows=rows)


def generate(args, addon, core):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    files = {path.stem: path for path in args.assets.glob("*.blend")}
    names = [name for split in ("train", "validation", "test") for name in manifest[split]]
    if len(set(names)) != len(names) or set(names) != set(files):
        raise ValueError("Manifest must assign every .blend file exactly once")
    selected = args.asset or manifest[args.split]
    if len(set(selected)) != len(selected) or not set(selected).issubset(manifest[args.split]):
        raise ValueError("Selected assets must be unique and belong to the requested split")
    summary = []
    provenance = {
        "schema_version": SCHEMA_VERSION, "split": args.split, "samples": args.samples,
        "seeds": list(SEEDS), "weights": list(WEIGHTS), "mesh_api_version": core.MESH_API_VERSION,
        "blender": bpy.app.version_string, "package_sha256": sha256(args.zip),
        "manifest_sha256": sha256(args.manifest), "generator_sha256": sha256(Path(__file__)),
    }
    digests = {name: sha256(files[name]) for name in names}
    ownership = {}
    for split, assets in manifest.items():
        for name in assets:
            previous = ownership.setdefault(digests[name], split)
            if previous != split:
                raise ValueError(f"Identical .blend content across splits: {name}")
    policy = json.loads(args.policy.read_text(encoding="utf-8")) if args.policy else None
    if policy is not None and set(policy) != set(selected):
        raise ValueError("Policy must contain exactly the requested assets")
    for name in selected:
        if args.export_features:
            original, _ = mesh_input(files[name], addon, core)
            boxes = core.select_patches(original)
            count = len(original[2]) - 1
            features = core.patch_features(original, boxes)
            write_json(args.output / f"{name}-features.json", {
                **provenance, "asset": name, "asset_sha256": digests[name],
                "source_triangles": count, "budgets": target_budgets(count),
                "patches": [dict(bounds=box, contour_edges=feat[0],
                                 mean_features=dict(zip(("bend", "roughness", "relative_area"), feat[1], strict=True)))
                            if feat is not None else None
                            for box, feat in zip(boxes, features, strict=True)],
            })
            continue
        if policy is not None:
            data = evaluate_policy(files[name], addon, core, args, policy[name])
            write_json(args.output / f"{name}-policy.json", {
                **provenance, "asset": name, "asset_sha256": digests[name],
                "policy_sha256": sha256(args.policy), **data,
            })
            print(f"Validated policy on {name}", flush=True)
            continue
        if args.compare_algorithms or args.compare_regional or args.compare_priority:
            data = compare_algorithms(files[name], addon, core, args)
            suffix = "priority" if args.compare_priority else "regional" if args.compare_regional else "algorithms"
            write_json(args.output / f"{name}-{suffix}.json", {**provenance, "asset_sha256": digests[name], **data})
            print(f"Measured {suffix} on {name}", flush=True)
            continue
        metadata = {**provenance, "asset": name, "asset_sha256": digests[name]}
        destination = args.output / f"{name}.json"
        if destination.exists():
            data = json.loads(destination.read_text(encoding="utf-8"))
            if any(data.get(key) != value for key, value in metadata.items()):
                raise ValueError(f"Incompatible existing dataset: {destination}. Use a fresh output directory.")
        else:
            data = generate_asset(files[name], addon, core, metadata)
            write_json(destination, data)
        rows = [r for r in data["rows"] if r["matched_budget"]]
        record = {
            "asset": name, "rows": len(data["rows"]), "matched": len(rows),
            "preferred": sum(r["preferred_weight"] is not None for r in rows),
            "weight_counts": {str(w): sum(r["preferred_weight"] == w for r in rows) for w in WEIGHTS if w != 2.0},
            "mean_baseline_rms": mean(r["candidates"][1]["surface"][0] for r in rows) if rows else None,
        }
        summary.append(record)
        print(json.dumps(record), flush=True)
    if not (args.compare_algorithms or args.compare_regional or args.compare_priority or args.export_features or policy is not None):
        write_json(args.output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--asset", action="append", help="Limit the pilot to a named asset in the requested split; repeatable")
    parser.add_argument("--samples", type=int, default=25000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-algorithms", action="store_true", help="Compare QEM and grid clustering on whole meshes")
    mode.add_argument("--compare-regional", action="store_true", help="Compare global QEM with two connected-region budget policies")
    mode.add_argument("--compare-priority", action="store_true", help="Compare global QEM, pinned seams and soft regional priorities")
    mode.add_argument("--policy", type=Path, help="Evaluate simultaneous patch predictions from JSON")
    mode.add_argument("--export-features", action="store_true", help="Export inputs for predictions without simplifying meshes")
    parser.add_argument("--repeats", type=int, default=1, help="Timed repeats per algorithm and budget")
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parents[1] / "ai_retopo_bridge-linux-x64.zip")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not 200 <= args.samples <= 1_000_000:
        parser.error("--samples must be between 200 and 1000000")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.manifest is None:
        if args.compare_algorithms or args.compare_regional or args.compare_priority or args.policy or args.export_features:
            parser.error("Experiment modes require --manifest")
        assets = sorted(args.assets.glob("*.blend"))
        if not assets:
            parser.error("No .blend files found")
        write_json(args.output / "inventory.json", [inspect(path) for path in assets])
        return
    with TemporaryDirectory() as directory:
        generate(args, *load_package(args.zip, Path(directory)))


if __name__ == "__main__":
    main()
