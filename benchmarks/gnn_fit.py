"""Collect, train, and evaluate mesh refinement. Run collect/evaluate inside Blender."""

import argparse
from array import array
import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
INPUTS = 7


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    from hashlib import file_digest
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def graph(corners, count):
    t = np.asarray(corners, dtype=np.int64).reshape(-1, 3)
    edges = np.stack((t.ravel(), np.roll(t, -1, axis=1).ravel()), axis=1)
    src, dst = np.unique(np.concatenate((edges, edges[:, ::-1])), axis=0).T.copy()
    degree = np.maximum(1, np.bincount(dst, minlength=count)).astype(np.float32)
    return src, dst, degree


def predict(model, x, edges):
    src, dst, degree = edges
    last = len(model["layers"]) - 1
    for i, layer in enumerate(model["layers"]):
        if model["kind"] == "gnn" and i != last:
            neighbors = np.zeros_like(x)
            np.add.at(neighbors, dst, x[src])
            x = np.concatenate((x, neighbors / degree[:, None]), axis=1)
        x = x @ layer["w"] + layer["b"]
        if i != last:
            x = np.maximum(x, 0)
    return 0.25 + 1.5 / (1.0 + np.exp(-np.clip(x[:, 0], -60, 60)))


def load_models(path, protocol):
    artifact = read(path)
    if artifact["protocol"] != protocol:
        raise ValueError("Model and Blender package/split/budget differ")
    for model in artifact["models"].values():
        for layer in model["layers"]:
            for key in ("w", "b"):
                layer[key] = np.asarray(layer[key], dtype=np.float32)
    return artifact["models"]


def blender(args, manifest, protocol):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blend_dataset import load_package, mesh_input, target_budgets
    from mathutils import Matrix
    from whale_lod import decimate, remove, match_ratio
    import bpy

    def buffers(mesh):
        return tuple(array(kind, values) for kind, values in zip("fii", mesh, strict=True))

    models = load_models(args.run / "model.json", protocol) if args.mode == "evaluate" else None
    with TemporaryDirectory() as tmp:
        addon, core = load_package(args.zip, Path(tmp))
        for name in args.asset or manifest[args.split]:
            path = args.assets / f"{name}.blend"
            meta = dict(protocol=protocol, asset=name, split=args.split, asset_sha256=digest(path))
            directory = args.run / args.split
            directory.mkdir(exist_ok=True)
            destination = directory / f"{name}.json"
            archive = directory / f"{name}.npz"
            if args.mode == "collect" and destination.exists():
                cached = read(destination)
                if cached["meta"] != dict(meta, probes=args.probes):
                    raise ValueError(f"Existing dataset has different inputs: {name}")
                if not cached["comparable"] or archive.exists():
                    print(f"Cached {name}", flush=True)
                    continue
            welded, _ = mesh_input(path, addon, core)
            source = buffers(core.clean_triangles(welded))
            budget = target_budgets(len(source[2]) - 1)[args.level]
            start = perf_counter()
            lod, = core.quality_lods(source, [budget], "contour")
            qem_seconds = perf_counter() - start
            base = buffers(lod)
            actual = len(base[2]) - 1
            summary = dict(meta=meta, budget=budget, actual=actual, comparable=abs(actual - budget) <= 1)
            if not summary["comparable"]:
                summary["reason"] = "budget_miss"
                if args.mode == "collect":
                    save(destination, dict(summary, meta=dict(meta, probes=args.probes)))
                else:
                    save(directory / f"{name}-evaluation.json", summary)
                print(f"Skipped {name}: {actual}/{budget}", flush=True)
                continue
            start = perf_counter()
            edges = graph(base[1], len(base[0]) // 3)
            graph_seconds = perf_counter() - start
            if args.mode == "collect":
                steps = []

                def capture(rows, probes):
                    vertices = np.asarray(rows, dtype=np.float32)
                    if not probes:
                        raise ValueError("No sampled correspondences")
                    ids, bary, residual, weight = zip(*probes, strict=True)
                    steps.append((vertices, np.asarray(ids, dtype=np.int64), np.asarray(bary, dtype=np.float32),
                                  np.asarray(residual, dtype=np.float32), np.asarray(weight, dtype=np.float32)))
                    # Traverse a mix of standard and analytic update states.
                    return vertices[:, 14].tolist() if len(steps) % 2 == 0 else [1.0] * len(rows)

                core.fit_lod_steps(source, base, args.probes, capture)
                temporary = archive.with_suffix(".tmp.npz")
                payload = {f"{key}{i}": values for i, step in enumerate(steps)
                           for key, values in zip(("v", "ids", "b", "r", "w"), step, strict=True)}
                np.savez(temporary, src=edges[0], dst=edges[1], degree=edges[2], **payload)
                temporary.replace(archive)
                save(destination, dict(summary, meta=dict(meta, probes=args.probes), steps=len(steps)))
            else:
                results = {"qem": (base, 0.0)}
                for kind in ("fixed", "analytic", "mlp", "gnn"):
                    def policy(rows, _probes):
                        if kind == "fixed":
                            return [1.0] * len(rows)
                        data = np.asarray(rows, dtype=np.float32)
                        if kind == "analytic":
                            return data[:, 14].tolist()
                        return predict(models[kind], data[:, :INPUTS], edges).tolist()

                    start = perf_counter()
                    fitted = buffers(core.fit_lod_steps(source, base, 0, policy))
                    results[kind] = (fitted, perf_counter() - start)
                    if fitted[1:] != base[1:]:
                        raise RuntimeError("Refinement changed LOD connectivity")
                obj = None
                try:
                    obj = addon.create_result_object(bpy.context.collection, "Decimate input", Matrix.Identity(4), source)
                except ValueError as exc:
                    summary["decimate_skip"] = str(exc)
                if obj is not None:
                    try:
                        ratio = match_ratio(obj, actual, len(source[2]) - 1)
                        start = perf_counter()
                        candidate = decimate(obj, ratio)
                        seconds = perf_counter() - start
                        try:
                            mesh = addon.read_mesh_buffers(candidate.data, triangulate=True)
                            summary["decimate_actual"] = len(mesh[2]) - 1
                            if summary["decimate_actual"] == actual:
                                results["decimate"] = (mesh, seconds)
                        finally:
                            remove(candidate)
                    finally:
                        remove(obj)
                positions = [source[0], *(mesh[0] for mesh, _ in results.values())]
                frame = [f(f(p[i::3]) for p in positions) for f in (min, max) for i in range(3)]
                methods = {}
                for kind, (mesh, elapsed) in results.items():
                    _, views, _, diagonal = core.compare_silhouettes(source, mesh, 1024, [], frame)
                    rms, p95, maximum = core.compare_surfaces(source, mesh, args.metric_samples)
                    total = elapsed if kind == "decimate" else qem_seconds + elapsed
                    if kind == "gnn":
                        total += graph_seconds
                    methods[kind] = dict(rms=rms, p95=p95, maximum=maximum, seconds=total,
                                         silhouette=[values[0] for _, values in views] + [diagonal],
                                         edge_counts=core.topology_counts(mesh))
                save(directory / f"{name}-evaluation.json", dict(summary, methods=methods,
                     metric_samples=args.metric_samples, model_sha256=digest(args.run / "model.json")))
            print(f"{args.mode}: {name} ({actual} triangles)", flush=True)


def train(args, manifest, protocol):
    import torch
    from torch import nn

    torch.manual_seed(7)
    torch.set_num_threads(args.threads)
    directory = args.run / "train"
    records = []
    for name in args.asset or manifest["train"]:
        meta = read(directory / f"{name}.json")
        if meta["meta"]["protocol"] != protocol or (meta["meta"]["asset"], meta["meta"]["split"], meta["meta"]["asset_sha256"]) != (name, "train", digest(args.assets / f"{name}.blend")):
            raise ValueError(f"Different collection protocol: {name}")
        if meta["comparable"]:
            records.append((directory / f"{name}.npz", meta["steps"], meta["meta"]["probes"]))
    if len(records) < 2 or len({r[2] for r in records}) != 1:
        raise ValueError("Need at least two comparable training objects with the same probe count")

    class Network(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.kind = kind
            expansion = 2 if kind == "gnn" else 1
            self.layers = nn.ModuleList([nn.Linear(INPUTS * expansion, 32), nn.Linear(32 * expansion, 32), nn.Linear(32, 1)])
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

        def forward(self, x, edges):
            src, dst, degree = edges
            for layer in self.layers[:-1]:
                if self.kind == "gnn":
                    neighbors = torch.zeros_like(x).index_add(0, dst, x[src]) / degree[:, None]
                    x = torch.cat((x, neighbors), dim=1)
                x = layer(x).relu()
            return 0.25 + 1.5 * self.layers[-1](x).sigmoid()

    def objective(x, gains, ids, bary, residual, weights):
        old = x[:, 10:13]
        proposed = old + gains * x[:, 7:10]
        scale = (x[:, 13:14] / proposed.norm(dim=1, keepdim=True).clamp_min(1e-20)).clamp(max=1.0)
        movement = (proposed * scale - old) * x[:, 6:7]
        error = (movement[ids] * bary[:, :, None]).sum(dim=1) - residual
        denominator = (weights * residual.square().sum(dim=1)).sum().clamp_min(1e-20)
        return (weights * error.square().sum(dim=1)).sum() / denominator

    models = {kind: Network(kind) for kind in ("mlp", "gnn")}
    optimizers = {kind: torch.optim.AdamW(net.parameters(), lr=0.002) for kind, net in models.items()}
    fingerprint = [digest(path) for path, _, _ in records]
    checkpoint = args.run / "checkpoint.pt"
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["protocol"], state["data"]) != (protocol, fingerprint):
            raise ValueError("Checkpoint belongs to another dataset")
        start = state["epoch"]
        if start > args.epochs:
            raise ValueError("Requested epoch count is below the checkpoint epoch")
        for kind in models:
            models[kind].load_state_dict(state["models"][kind])
            optimizers[kind].load_state_dict(state["optimizers"][kind])
    for epoch in range(start, args.epochs):
        totals = dict(mlp=0.0, gnn=0.0)
        for idx in np.random.default_rng(7 + epoch).permutation(len(records)):
            path, steps, _ = records[idx]
            with np.load(path, allow_pickle=False) as data:
                edges = [torch.from_numpy(data[key]) for key in ("src", "dst", "degree")]
                for step in range(steps):
                    x, ids, bary, residual, weights = [torch.from_numpy(data[f"{k}{step}"]) for k in ("v", "ids", "b", "r", "w")]
                    for kind, net in models.items():
                        optimizer = optimizers[kind]
                        optimizer.zero_grad()
                        gains = net(x[:, :INPUTS], edges)
                        loss = objective(x, gains, ids, bary, residual, weights) + 0.001 * (gains - 1).square().mean()
                        if not loss.isfinite():
                            raise ValueError(f"Non-finite training loss: {path.name}")
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        optimizer.step()
                        totals[kind] += loss.item() / (len(records) * steps)
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(dict(protocol=protocol, data=fingerprint, epoch=epoch + 1,
                        models={k: net.state_dict() for k, net in models.items()},
                        optimizers={k: opt.state_dict() for k, opt in optimizers.items()}), temporary)
        temporary.replace(checkpoint)
        print(f"Epoch {epoch + 1}: {totals}", flush=True)
    exported = {kind: dict(kind=kind, layers=[dict(w=l.weight.detach().T.tolist(), b=l.bias.detach().tolist())
                                               for l in net.layers]) for kind, net in models.items()}
    for kind, net in models.items():
        net.eval()
        model = {"kind": kind, "layers": [{k: np.asarray(v, dtype=np.float32) for k, v in layer.items()}
                                             for layer in exported[kind]["layers"]]}
        with np.load(records[0][0], allow_pickle=False) as data, torch.no_grad():
            x = data["v0"][:, :INPUTS]
            edges = tuple(data[key] for key in ("src", "dst", "degree"))
            expected = net(torch.from_numpy(x), [torch.from_numpy(e) for e in edges]).numpy()[:, 0]
            np.testing.assert_allclose(predict(model, x, edges), expected, atol=2e-6, rtol=2e-6)
    save(args.run / "model.json", dict(protocol=protocol, training=[p.stem for p, _, _ in records],
                                      epochs=args.epochs, models=exported))


def report(args, manifest, protocol):
    names = args.asset or manifest[args.split]
    rows = []
    gains = []
    artifact_hash = digest(args.run / "model.json")
    for name in names:
        row = read(args.run / args.split / f"{name}-evaluation.json")
        if (row["meta"]["protocol"] != protocol or row["meta"]["asset"] != name or row["meta"]["split"] != args.split
                or row["meta"]["asset_sha256"] != digest(args.assets / f"{name}.blend")):
            raise ValueError("Mixed evaluation reports")
        if row["comparable"] and row["model_sha256"] != artifact_hash:
            raise ValueError("Re-evaluate after changing the model")
        rows.append(row)
        if not row["comparable"]:
            continue
        methods = row["methods"]
        candidate = methods["gnn"]
        reference = {key: min(methods[control][key] for control in ("qem", "fixed", "analytic", "mlp"))
                     for key in ("rms", "p95")}
        rms = 100 * (1 - candidate["rms"] / max(reference["rms"], 1e-30)) if reference["rms"] else 0.0
        p95 = 100 * (1 - candidate["p95"] / max(reference["p95"], 1e-30)) if reference["p95"] else 0.0
        silhouette_ok = all(a is None if b is None else a is not None and a <= b + 0.05
                            for a, b in zip(candidate["silhouette"], methods["fixed"]["silhouette"], strict=True))
        topology_ok = candidate["edge_counts"] == methods["qem"]["edge_counts"]
        decimate = methods.get("decimate")
        gains.append(dict(asset=name, rms_gain_percent=rms, p95_gain_percent=p95,
                          silhouette_ok=silhouette_ok, topology_counts_ok=topology_ok,
                          beats_decimate=all(candidate[k] < decimate[k] for k in ("rms", "p95")) if decimate else None,
                          passes=rms >= 2.0 and p95 >= -1.0 and silhouette_ok and topology_ok))
    counts = {row["metric_samples"] for row in rows if row["comparable"]}
    if len(counts) > 1:
        raise ValueError("Mixed evaluation sample counts")
    passed = sum(row["passes"] for row in gains)
    decimate_pairs = [row for row in gains if row["beats_decimate"] is not None]
    decimate_wins = sum(row["beats_decimate"] for row in decimate_pairs)
    summary = dict(split=args.split, comparable=len(gains), total=len(rows), gains=gains, passed=passed,
                   passes_pilot_gate=len(gains) >= 3 and passed * 3 >= 2 * len(gains),
                   decimate_pairs=len(decimate_pairs), decimate_wins=decimate_wins,
                   passes_decimate_gate=len(decimate_pairs) >= 3 and decimate_wins * 3 >= 2 * len(decimate_pairs))
    save(args.run / args.split / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "train", "evaluate", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ROOT / "blend")
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/blend_split.json")
    parser.add_argument("--zip", type=Path, default=ROOT / "ai_retopo_bridge-linux-x64.zip")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--asset", action="append")
    parser.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--probes", type=int, default=32768)
    parser.add_argument("--metric-samples", type=int, default=50000)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if min(args.epochs, args.threads) < 1 or not 1 <= args.probes <= 1_000_000 or not 1 <= args.metric_samples <= 1_000_000:
        parser.error("Invalid epochs, threads or sample count")
    if args.mode in ("collect", "train") and args.split != "train":
        parser.error("Collect/train use only the training split")
    manifest = read(args.manifest)
    names = [name for key in ("train", "validation", "test") for name in manifest[key]]
    if len(names) != len(set(names)) or (args.asset and (len(args.asset) != len(set(args.asset)) or not set(args.asset) <= set(manifest[args.split]))):
        parser.error("Duplicate assets or an asset outside the requested split")
    protocol = dict(schema=SCHEMA, level=args.level, package=digest(args.zip), split=digest(args.manifest),
                    code=sha256(Path(__file__).read_bytes()).hexdigest())
    args.run.mkdir(parents=True, exist_ok=True)
    {"train": train, "report": report}.get(args.mode, blender)(args, manifest, protocol)


if __name__ == "__main__":
    main()
