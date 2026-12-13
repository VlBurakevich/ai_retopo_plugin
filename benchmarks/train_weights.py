"""Train two small regional QEM policies from versioned geometry experiments."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


ACTIONS = (0.5, 4.0)
NEUTRAL = 2.0
MIN_GAIN = 0.01
FEATURES = ("bend", "roughness", "relative_area", "contour_edges_per_triangle", "target_ratio")
PROVENANCE = ("schema_version", "package_sha256", "manifest_sha256", "generator_sha256", "mesh_api_version", "blender", "weights")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def vector(patch, budget, triangles):
    local = patch["mean_features"]
    return [local["bend"], local["roughness"], local["relative_area"],
            patch["contour_edges"] / triangles, budget / triangles]


def score(candidate, baseline):
    """Worst paired local gain, with positive gains vetoed by quality guardrails."""
    gains = []
    safe = all(a <= 1.01 * b for a, b in zip(candidate["surface"][:2], baseline["surface"][:2], strict=True))
    for (local, outside, whole), (ref_local, ref_outside, ref_whole) in zip(
        candidate["probes"], baseline["probes"], strict=True,
    ):
        if local[0] < 200 or ref_local[1] <= 0:
            return None
        gains.append(1.0 - local[1] / ref_local[1])
        safe &= (local[2] <= 1.01 * ref_local[2] and outside[1] <= 1.01 * ref_outside[1]
                 and whole[1] <= 1.01 * ref_whole[1])
    gain = min(gains)
    return max(-1.0, gain if safe else min(0.0, gain))


def train_model(name, x, y, groups):
    counts = Counter(groups)
    weights = np.array([1 / counts[group] for group in groups])
    weights *= len(weights) / weights.sum()
    if name == "ridge":
        scaler = StandardScaler().fit(x, sample_weight=weights)
        model = Ridge(alpha=10.0).fit(scaler.transform(x), y, sample_weight=weights)
        artifact = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                    "coefficients": model.coef_.tolist(), "intercept": model.intercept_.tolist()}
        return lambda x: model.predict(scaler.transform(x)), artifact
    model = DecisionTreeRegressor(max_depth=2, min_samples_leaf=8, random_state=0)
    model.fit(x, y, sample_weight=weights)
    tree = model.tree_
    artifact = {"left": tree.children_left.tolist(), "right": tree.children_right.tolist(),
                "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
                "value": tree.value[:, :, 0].tolist()}
    return model.predict, artifact


def actions(scores):
    return np.where(scores.max(axis=1) >= MIN_GAIN, np.asarray(ACTIONS)[scores.argmax(axis=1)], NEUTRAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("blend_split.json"))
    args = parser.parse_args()
    manifest = read(args.manifest)
    names = [name for split in ("train", "validation", "test") for name in manifest[split]]
    if len(set(names)) != len(names):
        raise ValueError("Asset names overlap between splits")
    metadata = {"manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(), "schema_version": 2,
                "weights": [0.5, 2.0, 4.0]}
    assets = {}
    for split, directory, suffix in (("train", args.train, ".json"), ("validation", args.validation, "-features.json")):
        for name in manifest[split]:
            data = read(directory / f"{name}{suffix}")
            if data["asset"] != name or data["split"] != split:
                raise ValueError(f"Invalid split or asset: {name}")
            for key in PROVENANCE:
                if data[key] != metadata.setdefault(key, data[key]):
                    raise ValueError(f"Mixed experiment versions: {name}, {key}")
            assets[name] = data
    if {assets[n]["asset_sha256"] for n in manifest["train"]} & {assets[n]["asset_sha256"] for n in manifest["validation"]}:
        raise ValueError("Identical asset in train and validation")
    x, y, groups = [], [], []
    for name in manifest["train"]:
        data = assets[name]
        for row in data["rows"]:
            candidates = {c["weight"]: c for c in row["candidates"]}
            if (not row["matched_budget"] or set(candidates) != {NEUTRAL, *ACTIONS}
                    or any(c["triangles"] != row["budget"] for c in candidates.values())):
                continue
            gains = [score(candidates[w], candidates[NEUTRAL]) for w in ACTIONS]
            if None not in gains:
                x.append(vector(row, row["budget"], data["source_triangles"]))
                y.append(gains)
                groups.append(name)
    x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups)
    if len(set(groups)) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Training requires finite features from multiple assets")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"training_rows": len(x), "training_assets": len(set(groups)), "models": {}}
    for name in ("ridge", "tree"):
        cv = np.empty_like(y)
        for train, held in LeaveOneGroupOut().split(x, y, groups):
            predict, _ = train_model(name, x[train], y[train], groups[train])
            cv[held] = predict(x[held])
        chosen = actions(cv)
        realized = np.where(chosen == 0.5, y[:, 0], np.where(chosen == 4.0, y[:, 1], 0))
        predict, fitted = train_model(name, x, y, groups)
        policy = {}
        for asset in manifest["validation"]:
            data = assets[asset]
            policy[asset] = {
                str(budget): [float(actions(predict([vector(p, budget, data["source_triangles"])]))[0]) if p else NEUTRAL
                              for p in data["patches"]]
                for budget in data["budgets"]
            }
        write(args.output / f"{name}-weights.json", policy)
        write(args.output / f"{name}-model.json", dict(kind=name, features=FEATURES, actions=ACTIONS,
              neutral=NEUTRAL, minimum_gain=MIN_GAIN, sklearn=sklearn.__version__, provenance=metadata, **fitted))
        report["models"][name] = dict(
            grouped_cv_mean_gain=float(np.mean([realized[groups == g].mean() for g in sorted(set(groups))])),
            grouped_cv_switches=int(np.count_nonzero(chosen != NEUTRAL)),
            validation_switches=sum(w != NEUTRAL for levels in policy.values() for ws in levels.values() for w in ws),
        )
    write(args.output / "training-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
