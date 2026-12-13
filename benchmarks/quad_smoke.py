"""Check quad generation from the original mesh and from a generated LOD."""

import json
from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_dataset import load_package, open_scene, write_json


def main(output):
    source, = open_scene(ROOT / "blend/humpback-whale.blend")
    with TemporaryDirectory() as directory:
        addon, core = load_package(ROOT / "ai_retopo_bridge-linux-x64.zip", Path(directory))
        addon.register()
        settings = bpy.context.scene.ai_retopo_settings
        settings.quad_target = 2500
        settings.target_face_count = 20000
        quad = import_module(f"{addon.__name__}.quad_retopo")

        def run(obj):
            original = addon.read_mesh_buffers(obj.data)
            bpy.context.view_layer.objects.active = obj
            if bpy.ops.object.ai_retopo_quad_ai() != {"FINISHED"}:
                raise RuntimeError(f"Quad operator failed for {obj.name}")
            result = bpy.data.objects[f"{obj.name}_Quad_AI"]
            assert addon.read_mesh_buffers(obj.data) == original
            assert result.data.polygons and all(p.loop_total == 4 for p in result.data.polygons)
            assert result["surface_rms_percent"] <= result["quadriflow_rms_percent"]
            assert result["surface_p95_percent"] <= result["quadriflow_p95_percent"]
            return result

        first = run(source)
        assert bpy.ops.object.ai_retopo_simplify() == {"FINISHED"}
        lod = bpy.data.objects[f"{source.name}_LOD"]
        second = run(lod)
        with patch.object(quad, "fit_positions", side_effect=ValueError("Simulated fitting failure")):
            # Use a distinct input object so the generated name is unambiguous.
            original_name = source.name
            source.name = f"{original_name}_Fallback_Input"
            fallback = run(source)
            source.name = original_name
        assert fallback["selected_method"] == "QuadriFlow" and fallback.get("gnn_fit_error")
        settings.mixed_output = False
        assert bpy.ops.object.ai_retopo_demo(method="GNN") == {"FINISHED"}
        triangles = bpy.data.objects[f"{source.name}_GNN"]
        assert triangles["method"] == "GNN" and triangles["quads"] == 0
        assert len(triangles.data.polygons) == triangles["triangles"] > 0
        assert all(p.loop_total == 3 for p in triangles.data.polygons)
        report = {name: dict(result.items()) for name, result in (
            ("original_humpback", first), ("humpback_lod_20000", second), ("simulated_fit_failure", fallback),
        )}
        write_json(output, report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))
