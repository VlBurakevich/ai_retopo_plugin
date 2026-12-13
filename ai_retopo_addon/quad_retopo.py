"""QuadriFlow topology followed by the packaged Rust GNN surface fit."""

from array import array

import bpy

from .model import load_layers
from .mesh_io import create_result_object, read_fit_source, read_mesh_buffers, remove_result


def create_quadriflow_base(core, context, source_obj, settings, *, suffix="Quad_AI", voxel_fraction=None):
    source, transform = read_fit_source(core, context, source_obj, settings.use_modifiers)
    result = create_result_object(context.collection, f"{source_obj.name}_{suffix}", transform, source)
    original_mesh_name = result.data.name
    try:
        # QuadriFlow operates on the active object. Only the generated copy is editable here.
        with context.temp_override(object=result, active_object=result,
                                   selected_objects=[result], selected_editable_objects=[result]):
            if voxel_fraction is not None:
                # Optional benchmark preparation. The reference stays the original surface.
                extent = max(max(source[0][i::3]) - min(source[0][i::3]) for i in range(3))
                result.data.remesh_voxel_size = extent * voxel_fraction
                if bpy.ops.object.voxel_remesh() != {"FINISHED"}:
                    raise ValueError("Не удалось подготовить сетку для QuadriFlow.")
                import bmesh
                mesh = bmesh.new()
                try:
                    mesh.from_mesh(result.data)
                    bmesh.ops.remove_doubles(mesh, verts=list(mesh.verts), dist=extent * 1e-7)
                    # Discard detached voxel fragments; measure any lost detail
                    # against the same original reference in every arm.
                    unseen = set(mesh.verts)
                    largest = []
                    for vertex in mesh.verts:
                        if vertex not in unseen:
                            continue
                        unseen.remove(vertex)
                        component = [vertex]
                        for item in component:
                            for edge in item.link_edges:
                                neighbor = edge.other_vert(item)
                                if neighbor in unseen:
                                    unseen.remove(neighbor)
                                    component.append(neighbor)
                        if len(component) > len(largest):
                            largest = component
                    keep = set(largest)
                    bmesh.ops.delete(mesh, geom=[v for v in mesh.verts if v not in keep], context="VERTS")
                    bmesh.ops.triangulate(mesh, faces=list(mesh.faces))
                    bmesh.ops.recalc_face_normals(mesh, faces=list(mesh.faces))
                    mesh.to_mesh(result.data)
                    result.data.update()
                finally:
                    mesh.free()
            status = bpy.ops.object.quadriflow_remesh(
                mode="FACES", target_faces=settings.quad_target,
                use_mesh_symmetry=False, use_preserve_sharp=settings.preserve_sharp and voxel_fraction is None,
                use_preserve_boundary=settings.preserve_boundary, preserve_attributes=False,
                smooth_normals=True, seed=0,
            )
        if status != {"FINISHED"} or not result.data.polygons or any(p.loop_total != 4 for p in result.data.polygons):
            raise ValueError("QuadriFlow не построил quad-сетку. Проверьте связность и ориентацию граней исходника.")
        return result, source
    except Exception:
        remove_result(result)
        raise
    finally:
        original_mesh = bpy.data.meshes.get(original_mesh_name)
        if original_mesh is not None and original_mesh.users == 0:
            bpy.data.meshes.remove(original_mesh)


def fit_positions(core, source, quads, triangles, layers=None):
    return core.fit_quad_positions(source, quads, triangles, layers)


def create_quad_retopology(core, context, source_obj, settings):
    voxel = 0.02 if settings.quad_voxel else None
    result, source = create_quadriflow_base(core, context, source_obj, settings, voxel_fraction=voxel)
    try:
        quads = read_mesh_buffers(result.data)
        # Use the same diagonals for every candidate, without mutating the Blender mesh.
        _, corners, offsets = read_mesh_buffers(result.data, triangulate=True)
        before = (quads[0], corners, offsets)
        rms_before, before_p95, _ = core.compare_surfaces(source, before, 25000)
        best = ("QuadriFlow", quads[0], rms_before, before_p95, 0.0)
        for label in ("Fixed", "GNN"):
            try:
                layers = None
                if label == "GNN":
                    epochs, layers = load_layers()
                    result["training_epochs"] = epochs
                fitted, scale = fit_positions(core, source, quads, before, layers)
                coords = array("f", fitted)
                rms, p95, _ = core.compare_surfaces(source, (coords, corners, offsets), 25000)
                key = label.lower()
                result[f"{key}_candidate_rms_percent"] = rms
                result[f"{key}_candidate_p95_percent"] = p95
                if scale > 0 and rms <= best[2] and p95 <= best[3] and (rms < best[2] or p95 < best[3]):
                    best = (label, coords, rms, p95, scale)
            except ValueError as exc:
                result[f"{label.lower()}_fit_error"] = str(exc)
        method, coords, rms, p95, scale = best
        if method != "QuadriFlow":
            result.data.vertices.foreach_set("co", coords)
            result.data.update()
        result["quads"] = len(result.data.polygons)
        result["target_quads"] = settings.quad_target
        result["selected_method"] = method
        result["voxel_prepared"] = voxel is not None
        result["gnn_applied"] = method == "GNN"
        result["gnn_scale"] = scale if method == "GNN" else 0.0
        result["quadriflow_rms_percent"] = rms_before
        result["quadriflow_p95_percent"] = before_p95
        result["surface_rms_percent"] = rms
        result["surface_p95_percent"] = p95
        result.show_wire = True
        result.show_all_edges = True
        return result
    except Exception:
        remove_result(result)
        raise
