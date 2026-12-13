"""Measure strong LOD pipelines and test trained quality predictors by asset."""

import argparse
from array import array
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("contour", "refined-area", "refined-contour", "refined-contour-strong")
FEATURES = ("log_faces", "retained_fraction", "mean_bend", "max_bend", "mean_seam", "area_concentration")
SCHEMA = 2


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def buffers(mesh):
    return tuple(array(kind, values) for kind, values in zip("fii", mesh, strict=True))


def mesh_features(core, source, budgets):
    count = len(source[2]) - 1
    patches = core.LodPlanner(source).features()
    mean = lambda i: sum(p[0] * p[i] for p in patches) / count
    return {b: [math.log(count), b / count, mean(2), max(p[2] for p in patches),
                mean(3), sum(p[1] ** 2 for p in patches)] for b in budgets}


def collect(args, manifest):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blend_dataset import load_package, mesh_input, sha256, target_budgets, write_json
    from whale_lod import decimate, remove, triangle_count
    import bpy
    from mathutils import Matrix

    assets = args.asset or manifest[args.split]
    if len(set(assets)) != len(assets) or not set(assets) <= set(manifest[args.split]):
        raise ValueError("Invalid asset selection")
    protocol = dict(schema=SCHEMA, methods=list(METHODS), features=list(FEATURES),
                    samples=args.samples, package=sha256(args.zip), split=sha256(args.manifest))
    with TemporaryDirectory() as tmp:
        addon, core = load_package(args.zip, Path(tmp))
        for asset in assets:
            path = args.assets / f"{asset}.blend"
            welded, _ = mesh_input(path, addon, core)
            original = buffers(core.clean_triangles(welded))
            count = len(original[2]) - 1
            budgets = target_budgets(count)[:2]
            raw_edges = core.topology_counts(original)
            rows = {b: dict(budget=b, x=x, methods={}) for b, x in mesh_features(core, original, budgets).items()}

            def measure(mesh):
                return dict(triangles=len(mesh[2])-1, error=core.compare_surfaces(original, mesh, args.samples),
                            edges=core.topology_counts(mesh))

            for name in METHODS:
                levels = core.quality_lods(original, budgets, name)
                for budget, mesh in zip(budgets, levels, strict=True):
                    rows[budget]["methods"][name] = measure(buffers(mesh))
            if args.split == "validation":
                try:
                    obj = addon.create_result_object(bpy.context.collection, "Decimate input", Matrix.Identity(4), original)
                except ValueError as exc:
                    # Preserve the input protocol instead of silently letting only
                    # Decimate see a repaired mesh.
                    obj = None
                    for row in rows.values():
                        row["decimate_skip"] = str(exc)
            if args.split == "validation" and obj is not None:
                for budget, row in rows.items():
                    # Measure Decimate only when a comparable actual budget is found.
                    target = row["methods"]["contour"]["triangles"]
                    if abs(target - budget) > 1:
                        target = budget
                    lower, upper = 0., 1.
                    ratio = target / count
                    best = None
                    for _ in range(10):
                        lod = decimate(obj, ratio)
                        actual = triangle_count(lod.data)
                        delta = abs(actual - target)
                        if actual > 0 and (best is None or delta < best[0]):
                            best = (delta, addon.read_mesh_buffers(lod.data, triangulate=True))
                        remove(lod)
                        if delta <= 1:
                            break
                        if actual > target:
                            upper = ratio
                        else:
                            lower = ratio
                        ratio = (lower + upper) * 0.5
                    if best:
                        row["methods"]["decimate"] = measure(best[1])
                remove(obj)
            write_json(args.output / f"{asset}-quality.json", dict(asset=asset, split=args.split,
                       removed_faces=len(welded[2]) - len(original[2]),
                       protocol=protocol, asset_hash=sha256(path), source_edges=raw_edges, rows=list(rows.values())))
            print(f"Measured {asset}", flush=True)


def eligible(row, method, source_edges):
    return abs(method["triangles"] - row["budget"]) <= 1 and all(
        a <= b for a, b in zip(method["edges"], source_edges, strict=True))


def fit_evaluate(args, manifest):
    import numpy as np
    import sklearn
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    reports = [read(p) for p in sorted(args.data.glob("*-quality.json"))]
    if not reports:
        raise ValueError("Missing measurements")
    protocol = reports[0]["protocol"]
    if (protocol["schema"] != SCHEMA or tuple(protocol["methods"]) != METHODS
            or tuple(protocol["features"]) != FEATURES
            or protocol["split"] != sha256(args.manifest.read_bytes()).hexdigest()
            or any(r["protocol"] != protocol or r["split"] not in ("train", "validation")
            or r["asset"] not in manifest[r["split"]] for r in reports)
            or len({r["asset"] for r in reports}) != len(reports)
            or len({r["asset_hash"] for r in reports}) != len(reports)):
        raise ValueError("Mixed protocol, duplicates, or invalid splits")
    if not any(r["split"] == "validation" for r in reports):
        raise ValueError("Validation reports are required")
    x, y = [], []
    # Keep one shared regressor per model family: each row predicts all experts.
    for r in reports:
        if r["split"] != "train":
            continue
        for row in r["rows"]:
            if not all(eligible(row, row["methods"][name], r["source_edges"]) for name in METHODS):
                continue
            x.append(row["x"])
            ref = row["methods"]["contour"]["error"]
            y.append([math.log(max(v, 1e-12)/max(b, 1e-12)) for name in METHODS
                      for v, b in zip(row["methods"][name]["error"][:2], ref[:2], strict=True)])
    if len(x) < 6:
        raise ValueError("Not enough jointly feasible training rows")
    models = {
        "trees": ExtraTreesRegressor(n_estimators=64, max_depth=3, min_samples_leaf=2, random_state=0),
        "mlp": TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(12, 8), solver="adam",
                                         alpha=0.02, max_iter=3000, tol=1e-4, n_iter_no_change=50, random_state=0)),
            transformer=StandardScaler(),
        ),
    }
    best_fixed = METHODS[int(np.asarray(y).reshape(-1, len(METHODS), 2).mean(axis=(0, 2)).argmin())]
    for model in models.values():
        model.fit(x, y)
    # Portable weights, suitable for inference without pickle or sklearn.
    fitted = models["mlp"]
    net = fitted.regressor_.steps[1][1]
    scaler = fitted.regressor_.steps[0][1]
    target = fitted.transformer_
    layers = [dict(weights=w.tolist(), bias=b.tolist()) for w, b in zip(net.coefs_, net.intercepts_, strict=True)]
    layers[-1] = dict(weights=(net.coefs_[-1] * target.scale_).tolist(),
                      bias=(net.intercepts_[-1] * target.scale_ + target.mean_).tolist())
    artifacts = dict(mlp=dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                        layers=layers),
                     trees=[dict(left=t.tree_.children_left.tolist(), right=t.tree_.children_right.tolist(),
                                 feature=t.tree_.feature.tolist(), threshold=t.tree_.threshold.tolist(),
                                 value=t.tree_.value[:, :, 0].tolist()) for t in models["trees"].estimators_])
    comparisons = []
    for r in reports:
        if r["split"] != "validation":
            continue
        for row in r["rows"]:
            selected = {name: METHODS[int(model.predict([row["x"]]).reshape(-1, 2).mean(axis=1).argmin())]
                        for name, model in models.items()}
            comparisons.append(dict(asset=r["asset"], budget=row["budget"], selected=selected,
                                    decimate_skip=row.get("decimate_skip"), **{
                name: dict(result, eligible=eligible(row, result, r["source_edges"]))
                for name, result in row["methods"].items()
            }))
    def paired(model, reference):
        pairs = []
        for row in comparisons:
            name = row["selected"][model]
            a, b = row[name], row.get(reference)
            if b and a["eligible"] and b["eligible"] and a["triangles"] == b["triangles"]:
                gains = [1 - av / max(bv, 1e-12) for av, bv in zip(a["error"][:2], b["error"][:2], strict=True)]
                pairs.append(dict(asset=row["asset"], budget=row["budget"], rms_gain=gains[0], p95_gain=gains[1]))
        return pairs

    oracle = []
    for row in comparisons:
        reference = row[best_fixed]
        if not reference["eligible"]:
            continue
        losses = {
            name: sum(v / max(b, 1e-12) for v, b in zip(row[name]["error"][:2], reference["error"][:2], strict=True)) / 2
            for name in METHODS if row[name]["eligible"] and row[name]["triangles"] == reference["triangles"]
        }
        winner = min(losses, key=losses.get)
        oracle.append(dict(asset=row["asset"], budget=row["budget"], winner=winner, gain=1 - losses[winner]))

    result = dict(protocol=protocol, training_rows=len(x), best_fixed=best_fixed, comparisons=comparisons,
                  oracle=oracle,
                  paired={model: {reference: paired(model, reference) for reference in (best_fixed, "contour", "decimate")}
                          for model in models})
    fixtures = [dict(x=row["x"], scores=models["mlp"].predict([row["x"]])[0].tolist())
                for r in reports for row in r["rows"]]
    for name, value in (("quality-model.json", {**protocol, "sklearn": sklearn.__version__,
                                                "training_assets": sorted(r["asset"] for r in reports if r["split"] == "train"),
                                                **artifacts}), ("quality-report.json", result),
                        ("quality-inference-fixtures.json", fixtures)):
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Trained both models on {len(x)} rows; fixed reference: {best_fixed}")


def verify_inference(args, _manifest):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blend_dataset import load_package

    model = read(args.data / "quality-model.json")["mlp"]
    fixtures = read(args.data / "quality-inference-fixtures.json")
    layers = [(layer["weights"], layer["bias"]) for layer in model["layers"]]
    with TemporaryDirectory() as tmp:
        _, core = load_package(args.zip, Path(tmp))
        for fixture in fixtures:
            actual = core.quality_predict(fixture["x"], model["mean"], model["scale"], layers)
            if not all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
                       for a, b in zip(actual, fixture["scores"], strict=True)):
                raise RuntimeError("Rust predictions differ from sklearn")
    print(f"Rust predictions match sklearn on {len(fixtures)} feature vectors")


def apply_mlp(args, manifest):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blend_dataset import load_package, mesh_input, sha256, target_budgets, write_json

    if len(args.asset or ()) != 1 or args.asset[0] not in manifest[args.split]:
        raise ValueError("apply requires one asset from the requested split")
    asset = args.asset[0]
    artifact = read(args.data / "quality-model.json")
    if (artifact["schema"] != SCHEMA or tuple(artifact["methods"]) != METHODS
            or tuple(artifact["features"]) != FEATURES or artifact["package"] != sha256(args.zip)
            or artifact["split"] != sha256(args.manifest)):
        raise ValueError("Model schema or Rust build differs from the training runs")
    net = artifact["mlp"]
    layers = [(layer["weights"], layer["bias"]) for layer in net["layers"]]
    with TemporaryDirectory() as tmp:
        addon, core = load_package(args.zip, Path(tmp))
        welded, _ = mesh_input(args.assets / f"{asset}.blend", addon, core)
        source = buffers(core.clean_triangles(welded))
        budget = target_budgets(len(source[2]) - 1)[args.level]
        x = mesh_features(core, source, [budget])[budget]
        scores = core.quality_predict(x, net["mean"], net["scale"], layers)
        # Mean predicted log-error ratio is the score used during evaluation.
        chosen = min(range(len(METHODS)), key=lambda i: scores[2*i] + scores[2*i+1])
        method = METHODS[chosen]
        mesh, = core.quality_lods(source, [budget], method)
        result = buffers(mesh)
        report = dict(asset=asset, budget=budget, method=method, triangles=len(mesh[2]) - 1,
                      error=core.compare_surfaces(source, result, artifact["samples"]),
                      edges=core.topology_counts(result))
        write_json(args.output / f"{asset}-mlp-lod.json", report)
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "fit", "verify-inference", "apply"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/blend_split.json")
    parser.add_argument("--assets", type=Path, default=ROOT / "blend")
    parser.add_argument("--zip", type=Path, default=ROOT / "ai_retopo_bridge-linux-x64.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--asset", action="append")
    parser.add_argument("--samples", type=int, default=25000)
    parser.add_argument("--level", type=int, choices=(0, 1), default=0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if not 200 <= args.samples <= 1_000_000 or (args.mode != "collect" and args.data is None):
        parser.error("Invalid sample count or missing --data")
    manifest = read(args.manifest)
    names = [name for split in ("train", "validation", "test") for name in manifest[split]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate assets across splits")
    args.output.mkdir(parents=True, exist_ok=True)
    {"collect": collect, "fit": fit_evaluate, "verify-inference": verify_inference,
     "apply": apply_mlp}[args.mode](args, manifest)


if __name__ == "__main__":
    main()
