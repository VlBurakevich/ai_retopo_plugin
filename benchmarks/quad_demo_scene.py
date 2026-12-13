"""Verify the packaged quad operator and save a standalone demo scene."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_dataset import load_package, open_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parents[1] / "ai_retopo_bridge-linux-x64.zip")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    source, = open_scene(args.asset.resolve())
    with TemporaryDirectory() as tmp:
        addon, core = load_package(args.zip, Path(tmp))
        addon.register()
        context = bpy.context
        bpy.ops.object.select_all(action="DESELECT")
        source.select_set(True)
        context.view_layer.objects.active = source
        original = addon.read_mesh_buffers(source.data)
        transform = source.matrix_world.copy()
        context.scene.ai_retopo_settings.quad_target = args.budget
        if bpy.ops.object.ai_retopo_quad_ai() != {"FINISHED"}:
            raise RuntimeError("Quad AI operator did not finish")
        result = bpy.data.objects[f"{source.name}_Quad_AI"]
        if not result.data.polygons or any(p.loop_total != 4 for p in result.data.polygons):
            raise RuntimeError("Expected an all-quad mesh")
        if result.matrix_world != transform or addon.read_mesh_buffers(source.data) != original:
            raise RuntimeError("Source mesh or result placement changed")
        if not result["gnn_applied"] or result["surface_rms_percent"] >= result["quadriflow_rms_percent"]:
            raise RuntimeError("The demo asset did not demonstrate a measurable GNN update")
        summary = dict(result.items())
        bpy.data.texts.new("Quad AI results").write(json.dumps(summary, indent=2))
        source.select_set(False)
        source.hide_set(True)
        source.hide_render = True
        result.select_set(True)
        context.view_layer.objects.active = result
        center = result.matrix_world @ (sum((Vector(corner) for corner in result.bound_box), Vector()) / 8)
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    space = area.spaces.active
                    space.shading.type = "SOLID"
                    space.region_3d.view_location = center
                    space.region_3d.view_distance = max(result.dimensions) * 1.6
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
