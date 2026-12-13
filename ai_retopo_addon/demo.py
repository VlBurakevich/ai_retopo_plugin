"""One-mesh comparison using the packaged 30-epoch GNN and fixed-step control."""

import bpy

from .mesh_io import as_mesh_buffers, create_result_object, read_fit_source, read_mesh_buffers, remove_result
from .model import load_layers


def create_comparison(core, context, obj, settings, *, method="ALL"):
    source, transform = read_fit_source(core, context, obj, settings.use_modifiers)
    budget = settings.target_face_count
    lod, = core.quality_lods(source, [budget], "contour")
    base = as_mesh_buffers(lod)
    actual = len(base[2]) - 1
    # Match the trained pipeline: weight 0.5 and open-edge/45° protection.
    variants = {"QEM": lod} if method == "ALL" else {}
    if method in {"ALL", "FIXED"}:
        variants["Fixed"] = core.fit_demo_lod(source, base)
    if method in {"ALL", "GNN"}:
        epochs, layers = load_layers()
        variants["GNN"] = core.fit_demo_lod(source, base, layers)
    suffix = {"ALL": "Demo", "FIXED": "QEM", "GNN": "GNN"}[method]
    collection = bpy.data.collections.new(f"{obj.name}_LOD_{suffix}")
    created = []
    metrics = {}
    try:
        context.collection.children.link(collection)
        for label, mesh in variants.items():
            if settings.mixed_output:
                mesh = core.merge_quads(as_mesh_buffers(mesh))
            result = create_result_object(collection, f"{obj.name}_{label}", transform, mesh)
            created.append(result)
            triangulated = read_mesh_buffers(result.data, triangulate=True)
            count = len(triangulated[2]) - 1
            if count != actual:
                raise ValueError("Триангуляция результата изменила бюджет LOD.")
            rms, p95, _ = core.compare_surfaces(source, triangulated, 25000)
            quads = sum(p.loop_total == 4 for p in result.data.polygons)
            result["triangles"] = count
            result["quads"] = quads
            result["surface_rms_percent"] = rms
            result["surface_p95_percent"] = p95
            result["method"] = label
            if label == "GNN":
                result["training_epochs"] = epochs
            hidden = method == "ALL" and label != "GNN"
            result.hide_set(hidden, view_layer=context.view_layer)
            result.hide_render = hidden
            metrics[label] = (rms, p95)
        collection["triangle_budget"] = budget
        collection["actual_triangles"] = actual
        collection["metrics_units"] = "Percent of source bounding-box diagonal"
    except Exception:
        for result in created:
            remove_result(result)
        bpy.data.collections.remove(collection)
        raise
    return collection, actual, metrics
