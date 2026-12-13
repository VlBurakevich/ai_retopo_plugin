"""Blender mesh objects and the flat buffers consumed by the Rust core."""

from array import array

import bpy


def read_mesh_buffers(mesh, *, triangulate=False):
    positions = array("f", [0.0]) * (3 * len(mesh.vertices))
    if positions:
        mesh.vertices.foreach_get("co", positions)

    if triangulate:
        mesh.calc_loop_triangles()
        corner_count = 3 * len(mesh.loop_triangles)
        corners = array("i", [0]) * corner_count
        if corners:
            mesh.loop_triangles.foreach_get("vertices", corners)
        return positions, corners, array("i", range(0, corner_count + 1, 3))

    corners = array("i", [0]) * len(mesh.loops)
    offsets = array("i", [0]) * len(mesh.polygons)
    if corners:
        mesh.loops.foreach_get("vertex_index", corners)
    if offsets:
        mesh.polygons.foreach_get("loop_start", offsets)
    offsets.append(len(corners))
    return positions, corners, offsets


def read_input_mesh(context, obj, use_modifiers, *, triangulate=False):
    if not use_modifiers:
        return read_mesh_buffers(obj.data, triangulate=triangulate), obj.matrix_world.copy()

    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        return read_mesh_buffers(mesh, triangulate=triangulate), evaluated.matrix_world.copy()
    finally:
        evaluated.to_mesh_clear()


def as_mesh_buffers(mesh):
    return tuple(array(kind, values) for kind, values in zip("fii", mesh, strict=True))


def read_fit_source(core, context, obj, use_modifiers):
    raw, transform = read_input_mesh(context, obj, use_modifiers, triangulate=True)
    welded = as_mesh_buffers(core.weld_positions(raw))
    return as_mesh_buffers(core.clean_triangles(welded)), transform


def create_result_object(collection, name, matrix_world, buffers):
    positions, corners, offsets = buffers
    coords = iter(positions)
    vertices = list(zip(coords, coords, coords, strict=True))
    faces = [corners[start:end] for start, end in zip(offsets, offsets[1:])]

    mesh = bpy.data.meshes.new(name)
    result = None
    try:
        mesh.from_pydata(vertices, [], faces)
        if mesh.validate(verbose=False):
            raise ValueError("Blender обнаружил некорректную геометрию в ответе Rust.")
        result = bpy.data.objects.new(name, mesh)
        result.matrix_world = matrix_world
        collection.objects.link(result)
        return result
    except Exception:
        if result is not None:
            bpy.data.objects.remove(result, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise


def remove_result(result):
    mesh = result.data
    bpy.data.objects.remove(result, do_unlink=True)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
