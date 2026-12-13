"""Collect five regional actions in Blender; fit and evaluate offline with sklearn."""

import argparse
from array import array
import json
from math import log1p
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

BASE = 1
NAMES = ("qem-0.5", "qem-2", "qem-4", "cluster-mild", "cluster-strong")
TOLERANCE = 0.01


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def vector(features, ratio):
    count, area, detail, seam = features
    return [log1p(count), area, detail, seam, ratio]


def run_blender(args, manifest):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blend_dataset import load_package, mesh_input, sha256, target_budgets, write_json

    split = "train" if args.mode == "collect" else "validation"
    names = args.asset or manifest[split]
    if len(set(names)) != len(names) or not set(names) <= set(manifest[split]):
        raise ValueError(f"Select unique assets from {split}")
    package_hash = sha256(args.zip)
    manifest_hash = sha256(args.manifest)
    if args.mode == "evaluate":
        artifact = read(args.model)
        if (package_hash, manifest_hash) != (artifact["package"], artifact["manifest"]):
            raise ValueError("Model was trained with a different ZIP or split")
    with TemporaryDirectory() as tmp:
        addon, core = load_package(args.zip, Path(tmp))
        for name in names:
            source, _ = mesh_input(args.assets / f"{name}.blend", addon, core)
            count = len(source[2]) - 1
            budget = target_budgets(count)[args.level]
            ratio = budget / count
            start = perf_counter()
            planner = core.LodPlanner(source)
            features = planner.features()
            setup = perf_counter() - start
            base_actions = [BASE] * len(features)

            def measure(actions, *, solve=None):
                start = perf_counter()
                mesh, rejected, pre = solve() if solve else planner.solve(budget, actions)
                elapsed = perf_counter() - start
                buffers = tuple(array(kind, data) for kind, data in zip("fii", mesh, strict=True))
                return dict(actual=len(mesh[2]) - 1, seconds=elapsed, rejected=rejected, pre=pre,
                            error=core.compare_surfaces(source, buffers, args.samples),
                            edges=core.topology_counts(buffers), buffers=buffers)

            def public(result):
                return {k: v for k, v in result.items() if k != "buffers"}

            baseline = measure(base_actions)
            report = dict(asset=name, split=split, budget=budget, setup_seconds=setup, samples=args.samples,
                          package=package_hash, manifest=manifest_hash, baseline=public(baseline), rows=[])
            if args.mode == "collect":
                regions = sorted(range(len(features)), key=lambda i: (-features[i][0], i))[:args.regions]
                for region in regions:
                    candidates = []
                    for action in range(len(NAMES)):
                        actions = base_actions.copy()
                        actions[region] = action
                        result = baseline if action == BASE else measure(actions)
                        candidates.append(dict(action=action, **public(result)))
                    report["rows"].append(dict(region=region, x=vector(features[region], ratio), candidates=candidates))
            else:
                def measure_fixed():
                    def solve():
                        mesh, _ = core.profile_simplify_mesh(*source, options=dict(
                            target_face_count=budget, face_type="TRIANGLES", symmetry_axis="NONE",
                            preserve_boundary=True, preserve_sharp=True, sharp_angle_degrees=45.0,
                        ), strategy="contour")
                        return mesh, False, count
                    return measure(None, solve=solve)

                evaluate(core, source, features, ratio, artifact, baseline, measure, measure_fixed, report)
            write_json(args.output / f"{name}-{args.mode}-l{args.level}.json", report)
            print(f"{args.mode}: {name}, requested {budget}, baseline {baseline['actual']}", flush=True)


def comparable(candidate, baseline, budget):
    # Allow identical, near-target parity mismatches, never count a large miss.
    return candidate["actual"] == baseline["actual"] and abs(baseline["actual"] - budget) <= max(1, budget * TOLERANCE)


def outcomes(candidate, baseline, budget):
    valid = (comparable(candidate, baseline, budget) and not candidate["rejected"]
             and all(a <= b for a, b in zip(candidate["edges"], baseline["edges"], strict=True)))
    return [*(a / max(b, 1e-12) - 1 for a, b in zip(candidate["error"][:2], baseline["error"][:2], strict=True)),
            1 - candidate["seconds"] / baseline["seconds"], float(valid)]


def fit(args, manifest):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeRegressor

    data = [read(path) for path in sorted(args.data.glob("*-collect-l*.json"))]
    if not data or any(d["split"] != "train" or d["asset"] not in manifest["train"] for d in data):
        raise ValueError("Expected training reports only")
    for key in ("package", "manifest", "samples"):
        if len({d[key] for d in data}) != 1:
            raise ValueError(f"Mixed experiment versions: {key}")
    if len({d["asset"] for d in data}) < 3:
        raise ValueError("Use at least three distinct training objects")
    model = {k: data[0][k] for k in ("package", "manifest", "samples")}
    model["objects"] = sorted({d["asset"] for d in data})
    model["predictors"] = {}
    for action in (0, 2, 3, 4):
        rows = [(r["x"], outcomes(r["candidates"][action], d["baseline"], d["budget"]))
                for d in data for r in d["rows"] if comparable(d["baseline"], d["baseline"], d["budget"])]
        if not rows:
            raise ValueError("No comparable budgets in training")
        x, y = map(np.asarray, zip(*rows, strict=True))
        # Train performance heads only for geometrically eligible executions.
        eligible = y[:, 3] == 1
        if np.count_nonzero(eligible) < 3:
            continue
        scaler = StandardScaler().fit(x[eligible])
        ridge = Ridge(alpha=4.).fit(scaler.transform(x[eligible]), y[eligible, :3])
        tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=3, random_state=0).fit(x[eligible], y[eligible, :3]).tree_
        guard = DecisionTreeRegressor(max_depth=2, min_samples_leaf=3, random_state=0).fit(x, y[:, 3]).tree_

        def encode(t):
            return {k: getattr(t, k).tolist() for k in ("children_left", "children_right", "feature", "threshold", "value")}

        model["predictors"][str(action)] = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                coefficients=ridge.coef_.tolist(), intercept=ridge.intercept_.tolist(), tree=encode(tree), guard=encode(guard),
                eligible=int(eligible.sum()), evaluated=len(rows))
    (args.output / "planner-model.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({a: [p["eligible"], p["evaluated"]] for a, p in model["predictors"].items()}))


def tree_predict(tree, x):
    node = 0
    while tree["children_left"][node] != -1:
        left = x[tree["feature"][node]] <= tree["threshold"][node]
        node = tree["children_left" if left else "children_right"][node]
    return [v[0] for v in tree["value"][node]]


def choose(artifact, features, ratio, method):
    # Conservative pilot: change at most one region, as in the training trials.
    choices = []
    for region, feature in enumerate(features):
        x = vector(feature, ratio)
        for key, p in artifact["predictors"].items():
            if tree_predict(p["guard"], x)[0] < 0.9:
                continue
            if method == "tree":
                rms, p95, speed = tree_predict(p["tree"], x)
            else:
                z = [(v - m) / s for v, m, s in zip(x, p["mean"], p["scale"], strict=True)]
                rms, p95, speed = [bias + sum(w * v for w, v in zip(coef, z, strict=True))
                                   for coef, bias in zip(p["coefficients"], p["intercept"], strict=True)]
            if max(rms, p95) <= TOLERANCE and (speed >= 0.05 or max(rms, p95) <= -0.02 and speed >= -0.05):
                choices.append(((speed >= 0.05, speed if speed >= 0.05 else -max(rms, p95)), region, int(key)))
    actions = [BASE] * len(features)
    if choices:
        _, region, action = max(choices)
        actions[region] = action
    return actions


def evaluate(core, source, features, ratio, artifact, baseline, measure, measure_fixed, report):
    base = [BASE] * len(features)
    control = base.copy()
    control[min(range(len(features)), key=lambda i: (features[i][2], -features[i][0]))] = 3
    policies = {"heuristic": control, **{name: choose(artifact, features, ratio, name) for name in ("ridge", "tree")}}
    measured = {tuple(base): baseline}
    results = {"qem": dict(baseline, actions=base), "qem_fixed_0.5": measure_fixed()}
    for name, actions in policies.items():
        key = tuple(actions)
        if key not in measured:
            measured[key] = measure(actions)
        results[name] = dict(measured[key], actions=actions)
    points = [source[0], *(r["buffers"][0] for r in results.values())]
    frame = [f(f(p[i::3]) for p in points) for f in (min, max) for i in range(3)]
    for name, row in results.items():
        _, views, _, diagonal = core.compare_silhouettes(source, row.pop("buffers"), 1024, [], frame)
        row["silhouette"] = [v[0] for _, v in views] + [diagonal]
        row["comparable"] = comparable(row, baseline, report["budget"])
    report["methods"] = results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "fit", "evaluate"))
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("blend_split.json"))
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parents[1] / "ai_retopo_bridge-linux-x64.zip")
    parser.add_argument("--assets", type=Path, default=Path("blend"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--asset", action="append")
    parser.add_argument("--regions", type=int, default=2)
    parser.add_argument("--samples", type=int, default=25000)
    parser.add_argument("--level", type=int, choices=range(3), default=0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if args.regions < 1 or not 1 <= args.samples <= 1_000_000:
        parser.error("Invalid --regions or --samples")
    if (args.mode == "fit" and not args.data) or (args.mode == "evaluate" and not args.model):
        parser.error("fit requires --data; evaluate requires --model")
    manifest = read(args.manifest)
    names = [name for split in ("train", "validation", "test") for name in manifest[split]]
    if len(names) != len(set(names)):
        raise ValueError("Objects overlap between splits")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "fit":
        fit(args, manifest)
    else:
        run_blender(args, manifest)


if __name__ == "__main__":
    main()
