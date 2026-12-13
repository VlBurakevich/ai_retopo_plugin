"""Probe QEM decisions, train a pairwise ranker, and validate complete LODs."""

import argparse
from array import array
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
MIN_GAIN = 0.002
FEATURES = ("relative_qem_cost", "normal_dispersion", "valence", "relative_edge_length",
            "relative_displacement", "protected_endpoint", "remaining_face_fraction")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fit(args, split):
    from hashlib import sha256

    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    files = [read(p) for p in sorted(args.data.glob("*-rollouts.json"))]
    if not files or any(d["asset"] not in split["train"] for d in files):
        raise ValueError("Training requires reports belonging to training assets")
    provenance = files[0]["provenance"]
    if any(d["provenance"] != provenance for d in files):
        raise ValueError("Mixed rollout experiments")
    if provenance["schema"] != SCHEMA or provenance["split"] != sha256(args.manifest.read_bytes()).hexdigest():
        raise ValueError("Unexpected rollout schema or split")
    if len({d["asset"] for d in files}) != len(files) or len({d["asset_sha256"] for d in files}) != len(files):
        raise ValueError("Duplicate assets in training reports")
    x, y, groups = [], [], []
    for data in files:
        base = data["baseline"]
        for row in data["events"]:
            for candidate in row["alternatives"]:
                result = candidate["result"]
                if not comparable(data["budget"], base, result) or result["edges"] != base["edges"]:
                    continue
                difference = np.subtract(candidate["features"], row["first_features"])
                # Positive regret is worse. RMS and P95 each contribute equally.
                regret = np.mean([(r - b) / max(b, 1e-12) for r, b in zip(result["error"][:2], base["error"][:2], strict=True)])
                x.append(difference)
                y.append(regret)
                groups.append(data["asset"])
    if len(set(groups)) < 3:
        raise ValueError("Comparable alternatives are required on at least 3 training assets")
    x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups)

    def coefficients(xx, yy, gg):
        samples = np.asarray([1.0 / np.count_nonzero(gg == g) for g in gg])
        samples *= len(samples) / samples.sum()
        scaler = StandardScaler(with_mean=False).fit(xx, sample_weight=samples)
        model = Ridge(alpha=10.0, fit_intercept=False).fit(scaler.transform(xx), yy, sample_weight=samples)
        return model.coef_ / scaler.scale_

    cv = np.empty_like(y)
    for group in sorted(set(groups)):
        held = groups == group
        cv[held] = x[held] @ coefficients(x[~held], y[~held], groups[~held])
    result = dict(
        provenance=provenance, features=FEATURES, min_gain=MIN_GAIN,
        coefficients=coefficients(x, y, groups).tolist(), training_pairs=len(x),
        training_assets=sorted(set(groups)), logo_pair_mae=float(np.mean(np.abs(y - cv))),
        neutral_pair_mae=float(np.mean(np.abs(y))),
        best_observed_pair_gain=float(max(0.0, -min(y))),
        pairs_above_min_gain=int(np.sum(y <= -MIN_GAIN)),
    )
    path = args.output / "rank-model.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def comparable(target, base, candidate):
    return base["triangles"] == candidate["triangles"] and abs(base["triangles"] - target) <= 1


def blender(args, split):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blend_dataset import load_package, mesh_input, sha256, target_budgets, write_json

    group = "train" if args.mode == "collect" else "validation"
    names = args.asset or split[group]
    if len(set(names)) != len(names) or not set(names) <= set(split[group]):
        raise ValueError(f"Expected distinct {group} assets")
    provenance = dict(schema=SCHEMA, samples=args.samples, level=args.level,
                      package=sha256(args.zip), split=sha256(args.manifest))
    artifact = read(args.model) if args.mode == "evaluate" else None
    if artifact and (artifact["provenance"] != provenance or tuple(artifact["features"]) != FEATURES):
        raise ValueError("Ranker requires the same experiment and feature schema")

    with TemporaryDirectory() as directory:
        addon, core = load_package(args.zip, Path(directory))
        for name in names:
            path = args.assets / f"{name}.blend"
            source, _ = mesh_input(path, addon, core)
            count = len(source[2]) - 1
            budget = target_budgets(count)[args.level]
            if budget < 1:
                raise ValueError(f"Empty budget: {name}")
            interval = max(1, (count - budget) // 8)
            options = dict(target_face_count=budget, face_type="TRIANGLES", symmetry_axis="NONE",
                           preserve_boundary=True, preserve_sharp=True, sharp_angle_degrees=45.0)

            def measure(run):
                start = perf_counter()
                mesh, trace = run()
                elapsed = perf_counter() - start
                buffers = tuple(array(k, v) for k, v in zip("fii", mesh, strict=True))
                return dict(triangles=len(mesh[2]) - 1, seconds=elapsed,
                            error=core.compare_surfaces(source, buffers, args.samples),
                            edges=core.topology_counts(buffers)), trace, buffers

            base, _, base_mesh = measure(lambda: (core.simplify_mesh(*source, options=options), []))
            report = dict(asset=name, asset_sha256=sha256(path), budget=budget, baseline=base, provenance=provenance)
            if args.mode == "collect":
                report["events"] = []
                if comparable(budget, base, base):
                    for step in (interval - 1, 2 * interval - 1, 3 * interval - 1):
                        _, trace, neutral = measure(lambda: core.rank_probe(source, budget, step, 0))
                        if neutral != base_mesh:
                            raise RuntimeError(f"Neutral probe changed QEM output: {name} at {step}")
                        if not trace:
                            continue
                        _, _, features = trace[0]
                        alternatives = []
                        for choice in range(1, len(features)):
                            result, branch, _ = measure(lambda: core.rank_probe(source, budget, step, choice))
                            if branch != [(step, choice, features)]:
                                raise RuntimeError(f"Different starting state: {name} at {step}")
                            alternatives.append(dict(choice=choice, features=features[choice], result=result))
                        report["events"].append(dict(step=step, first_features=features[0], alternatives=alternatives))
                suffix = "rollouts"
                print(f"{name}: {sum(len(e['alternatives']) for e in report['events'])} alternatives", flush=True)
            else:
                meshes = {"qem": base_mesh}
                report["methods"] = {"qem": base}
                # Manually prefer even, flat neighborhoods while retaining a cost penalty.
                heuristic = [0.2, 1.0, 0.0, 0.1, 0.1, 0.05, 0.0]
                for method, weights, threshold in (("heuristic", heuristic, 0.0),
                        ("learned", artifact["coefficients"], artifact["min_gain"])):
                    result, trace, meshes[method] = measure(lambda: core.rank_lod(source, budget, weights, threshold, interval))
                    report["methods"][method] = dict(result, changed=sum(i != 0 for _, i, _ in trace),
                                                     decisions=len(trace), comparable=comparable(budget, base, result))
                def fixed_qem():
                    mesh, _ = core.profile_simplify_mesh(*source, options=options, strategy="contour")
                    return mesh, []

                fixed, _, meshes["qem_fixed_0.5"] = measure(fixed_qem)
                report["methods"]["qem_fixed_0.5"] = dict(fixed, comparable=comparable(budget, base, fixed))
                points = [source[0], *(mesh[0] for mesh in meshes.values())]
                frame = [f(f(p[i::3]) for p in points) for f in (min, max) for i in range(3)]
                for method, mesh in meshes.items():
                    _, views, _, diagonal = core.compare_silhouettes(source, mesh, 1024, [], frame)
                    report["methods"][method]["silhouette"] = [v[0] for _, v in views] + [diagonal]
                suffix = "validation"
                print(f"{name}: {report['methods']['learned']['changed']} learned changes", flush=True)
            write_json(args.output / f"{name}-{suffix}.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "fit", "evaluate"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/blend_split.json")
    parser.add_argument("--zip", type=Path, default=ROOT / "ai_retopo_bridge-linux-x64.zip")
    parser.add_argument("--assets", type=Path, default=ROOT / "blend")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", action="append")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--level", type=int, choices=range(3), default=0)
    parser.add_argument("--samples", type=int, default=50000)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if (args.mode == "fit" and not args.data) or (args.mode == "evaluate" and not args.model):
        parser.error("fit requires --data; evaluate requires --model")
    if not 200 <= args.samples <= 1_000_000:
        parser.error("Invalid --samples")
    split = read(args.manifest)
    names = [name for key in ("train", "validation", "test") for name in split[key]]
    if len(names) != len(set(names)):
        raise ValueError("Assets overlap between splits")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "fit":
        fit(args, split)
    else:
        blender(args, split)


if __name__ == "__main__":
    main()
