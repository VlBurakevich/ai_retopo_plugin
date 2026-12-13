"""Build a portable coursework scene from the packaged Blender extension."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_dataset import load_package, open_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parents[1] / "ai_retopo_bridge-linux-x64.zip")
    parser.add_argument("--budget", type=int, default=20000)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    source, = open_scene(args.asset.resolve())
    with TemporaryDirectory() as tmp:
        addon, core = load_package(args.zip, Path(tmp))
        addon.register()
        if core.MESH_API_VERSION != addon._MESH_API_VERSION:
            raise RuntimeError("Wrong extension wheel")
        context = bpy.context
        bpy.ops.object.select_all(action="DESELECT")
        source.select_set(True)
        context.view_layer.objects.active = source
        settings = context.scene.ai_retopo_settings
        settings.target_face_count = args.budget
        settings.mixed_output = True
        if bpy.ops.object.ai_retopo_demo() != {"FINISHED"}:
            raise RuntimeError("Comparison operator failed")
        collection = bpy.data.collections[f"{source.name}_LOD_Demo"]
        objects = {obj["method"]: obj for obj in collection.objects}
        if set(objects) != {"QEM", "Fixed", "GNN"} or len({o["triangles"] for o in objects.values()}) != 1:
            raise RuntimeError("Inconsistent comparison collection")
        if not any(o["quads"] for o in objects.values()):
            raise RuntimeError("No mixed topology to demonstrate")
        if addon.read_mesh_buffers(objects["Fixed"].data)[0] == addon.read_mesh_buffers(objects["GNN"].data)[0]:
            raise RuntimeError("GNN produced no visible coordinate changes on this asset")
        summary = {k: {p: o[p] for p in ("triangles", "quads", "surface_rms_percent", "surface_p95_percent")}
                   for k, o in objects.items()}
        bpy.data.texts.new("LOD comparison").write(
            "QEM / Fixed / GNN: toggle visibility in the Outliner.\n"
            "RMS and P95 are percentages of the cleaned source bounding-box diagonal.\n\n"
            + json.dumps(summary, indent=2)
        )
        source.select_set(False)
        source.hide_set(True)
        source.hide_render = True
        objects["GNN"].select_set(True)
        context.view_layer.objects.active = objects["GNN"]
        # Show the mesh fitting demo immediately when the .blend is opened.
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    space = area.spaces.active
                    space.shading.type = "SOLID"
                    space.overlay.show_wireframes = True
                    space.region_3d.view_location = objects["GNN"].matrix_world.translation
                    space.region_3d.view_distance = max(objects["GNN"].dimensions) * 1.6
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
