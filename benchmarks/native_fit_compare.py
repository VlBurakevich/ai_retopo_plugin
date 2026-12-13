"""Compare packaged Rust triangle fits on identical QEM topology."""

import argparse
from importlib import import_module
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_dataset import load_package, mesh_input, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--zip", type=Path, default=ROOT / "ai_retopo_bridge-linux-x64.zip")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.runs < 1:
        parser.error("--runs must be positive")
    with TemporaryDirectory() as tmp:
        addon, core = load_package(args.zip, Path(tmp))
        if addon._MESH_API_VERSION != core.MESH_API_VERSION:
            raise RuntimeError("Wrong extension wheel")
        epochs, layers = import_module(f"{addon.__name__}.model").load_layers()
        report = dict(epochs=epochs, samples_per_direction=50000, runs=args.runs, assets=[])
        for asset, budget in (("humpback-whale", 20000), ("seal", 28230)):
            welded, _ = mesh_input(ROOT / "blend" / f"{asset}.blend", addon, core)
            source = addon.as_mesh_buffers(core.clean_triangles(welded))
            start = perf_counter()
            lod, = core.quality_lods(source, [budget], "contour")
            qem_time = perf_counter() - start
            base = addon.as_mesh_buffers(lod)
            actual = len(base[2]) - 1
            if actual != budget:
                raise RuntimeError(f"{asset}: expected {budget} triangles, got {actual}")
            meshes = {"QEM": base}
            times = {"Fixed": [], "GNN": []}
            methods = [("Fixed", None), ("GNN", layers)]
            for i in range(-1, args.runs):  # First pass warms up both implementations.
                for label, model in methods if i % 2 == 0 else reversed(methods):
                    start = perf_counter()
                    fitted = core.fit_demo_lod(source, base, model)
                    seconds = perf_counter() - start
                    meshes[label] = addon.as_mesh_buffers(fitted)
                    if meshes[label][1:] != base[1:]:
                        raise RuntimeError("Refinement changed LOD connectivity")
                    if i >= 0:
                        times[label].append(seconds)
            row = dict(asset=asset, triangles=actual, qem_seconds=qem_time, methods={})
            all_meshes = [source, *meshes.values()]
            frame = [f(f(mesh[0][i::3]) for mesh in all_meshes) for f in (min, max) for i in range(3)]
            for label, mesh in meshes.items():
                rms, p95, maximum = core.compare_surfaces(source, mesh, report["samples_per_direction"])
                _, views, _, diagonal = core.compare_silhouettes(source, mesh, 1024, [], frame)
                elapsed = times.get(label, [0.0])
                row["methods"][label] = dict(rms=rms, p95=p95, maximum=maximum, fit_seconds=elapsed,
                                             median_fit_seconds=median(elapsed), edge_counts=core.topology_counts(mesh),
                                             silhouette=[v[0] for _, v in views] + [diagonal])
            report["assets"].append(row)
            write_json(args.output, report)
            print(row, flush=True)


if __name__ == "__main__":
    main()
