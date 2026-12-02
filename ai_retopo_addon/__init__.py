import logging
import platform
import sys
from array import array

import bpy


_LOG = logging.getLogger(__name__)
_MESH_API_VERSION = 3


class AI_RETOPO_PG_settings(bpy.types.PropertyGroup):
    use_modifiers: bpy.props.BoolProperty(
        name="Учитывать модификаторы",
        description="Анализировать вычисленную сетку, не применяя модификаторы к объекту",
        default=False,
    )
    target_face_count: bpy.props.IntProperty(
        name="Целевое число граней",
        default=5000,
        min=1,
        max=2_000_000,
        soft_max=100_000,
    )
    face_type: bpy.props.EnumProperty(
        name="Тип граней",
        items=[
            ("QUADS", "Преимущественно квадраты", ""),
            ("TRIANGLES", "Треугольники", ""),
            ("MIXED", "Смешанная сетка", ""),
        ],
        default="QUADS",
    )
    symmetry_axis: bpy.props.EnumProperty(
        name="Симметрия",
        description="Ось симметрии в локальных координатах объекта",
        items=[
            ("NONE", "Выкл.", ""),
            ("X", "X", ""),
            ("Y", "Y", ""),
            ("Z", "Z", ""),
        ],
        default="NONE",
    )
    preserve_boundary: bpy.props.BoolProperty(
        name="Сохранять открытые границы",
        default=True,
    )
    preserve_sharp: bpy.props.BoolProperty(
        name="Сохранять резкие перегибы",
        default=True,
    )
    sharp_angle_degrees: bpy.props.FloatProperty(
        name="Порог резкости (°)",
        default=45.0,
        min=0.0,
        max=180.0,
        precision=1,
    )


def read_mesh_buffers(mesh):
    """Скопировать исходную поверхность Blender в плоские буферы."""
    positions = array("f", [0.0]) * (3 * len(mesh.vertices))
    corner_vertices = array("i", [0]) * len(mesh.loops)
    face_offsets = array("i", [0]) * len(mesh.polygons)

    if positions:
        mesh.vertices.foreach_get("co", positions)
    if corner_vertices:
        mesh.loops.foreach_get("vertex_index", corner_vertices)
    if face_offsets:
        mesh.polygons.foreach_get("loop_start", face_offsets)

    face_offsets.append(len(corner_vertices))
    return positions, corner_vertices, face_offsets


def read_input_mesh(context, obj, use_modifiers):
    if not use_modifiers:
        return read_mesh_buffers(obj.data), obj.matrix_world.copy()

    depsgraph = context.evaluated_depsgraph_get()
    evaluated_obj = obj.evaluated_get(depsgraph)
    evaluated_mesh = evaluated_obj.to_mesh()
    try:
        return read_mesh_buffers(evaluated_mesh), evaluated_obj.matrix_world.copy()
    finally:
        evaluated_obj.to_mesh_clear()


def create_result_object(collection, name, matrix_world, buffers):
    positions, corner_vertices, face_offsets = buffers

    # Rust вернул плоский XYZ-массив. Blender ждёт список троек.
    coords = iter(positions)
    vertices = list(zip(coords, coords, coords, strict=True))

    # Каждый диапазон смещений задаёт одну грань произвольного размера.
    faces = [
        corner_vertices[start:end]
        for start, end in zip(face_offsets, face_offsets[1:])
    ]

    mesh = bpy.data.meshes.new(name)
    result = None
    try:
        # Blender сам построит рёбра по граням.
        mesh.from_pydata(vertices, [], faces)

        # validate() возвращает True, если Blender исправил данные.
        # Для сквозного теста не принимаем молча изменённую геометрию.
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


def poll_mesh(operator_cls, context):
    obj = context.active_object
    if obj is None or obj.type != "MESH" or context.mode != "OBJECT":
        operator_cls.poll_message_set("Выберите объект типа Mesh в Object Mode")
        return False
    return True


def run_mesh_bridge(operator: bpy.types.Operator, context: bpy.types.Context,
                    *, create_copy: bool) -> set[str]:
    try:
        import ai_retopo_core
    except (ImportError, OSError) as exc:
        _LOG.exception("Не удалось загрузить ai_retopo_core")
        operator.report(
            {"ERROR"},
            f"Не удалось загрузить Rust-ядро "
            f"(Python {sys.version_info.major}.{sys.version_info.minor}, "
            f"{platform.system()} {platform.machine()}): {exc}",
        )
        return {"CANCELLED"}

    actual_version = getattr(ai_retopo_core, "MESH_API_VERSION", None)
    if actual_version != _MESH_API_VERSION:
        _LOG.error(
            "Ожидался API %s, получен %s. Модуль: %s",
            _MESH_API_VERSION,
            actual_version,
            getattr(ai_retopo_core, "__file__", None),
        )
        operator.report(
            {"ERROR"},
            f"Ожидался API Rust {_MESH_API_VERSION}, получен {actual_version}. "
            "Установите свежий ZIP и перезапустите Blender.",
        )
        return {"CANCELLED"}

    obj = context.active_object
    settings = context.scene.ai_retopo_settings

    try:
        buffers, matrix_world = read_input_mesh(context, obj, settings.use_modifiers)
        positions, corner_vertices, face_offsets = buffers
        options = {
            "target_face_count": settings.target_face_count,
            "face_type": settings.face_type,
            "symmetry_axis": settings.symmetry_axis,
            "preserve_boundary": settings.preserve_boundary,
            "preserve_sharp": settings.preserve_sharp,
            "sharp_angle_degrees": settings.sharp_angle_degrees,
        }

        if create_copy:
            result_buffers = ai_retopo_core.roundtrip_mesh(
                positions, corner_vertices, face_offsets, options=options,
            )

            result = create_result_object(
                context.collection,
                f"{obj.name}_RustCopy",
                matrix_world,
                result_buffers,
            )
            message = (
                f"Создан «{result.name}»: "
                f"{len(result.data.vertices)} вершин, "
                f"{len(result.data.polygons)} граней."
            )
        else:
            message = ai_retopo_core.inspect_mesh(
                obj.name, positions, corner_vertices, face_offsets, options=options,
            )
    except ValueError as exc:
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    except Exception:
        _LOG.exception("Ошибка при обмене сеткой между Blender и Rust")
        operator.report({"ERROR"}, "Ошибка обработки сетки. Подробности в консоли.")
        return {"CANCELLED"}

    operator.report({"INFO"}, message)
    return {"FINISHED"}


class AI_RETOPO_OT_run(bpy.types.Operator):
    bl_idname = "object.ai_retopo_run"
    bl_label = "Проверить сетку и параметры"
    bl_description = "Передать геометрию и настройки в Rust и показать статистику"

    @classmethod
    def poll(cls, context):
        return poll_mesh(cls, context)

    def execute(self, context):
        return run_mesh_bridge(self, context, create_copy=False)


class AI_RETOPO_OT_roundtrip(bpy.types.Operator):
    bl_idname = "object.ai_retopo_roundtrip"
    bl_label = "Создать тестовую копию"
    bl_description = "Пропустить сетку через Rust и создать из ответа новый объект"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return poll_mesh(cls, context)

    def execute(self, context):
        return run_mesh_bridge(self, context, create_copy=True)


class AI_RETOPO_PT_panel(bpy.types.Panel):
    bl_label = "AI Ретопология"
    bl_idname = "AI_RETOPO_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AI Retopo"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.ai_retopo_settings

        source = layout.box()
        source.label(text="Источник")
        source.prop(settings, "use_modifiers")

        topology = layout.box()
        topology.label(text="Топология")
        topology.prop(settings, "target_face_count")
        topology.prop(settings, "face_type")
        topology.prop(settings, "symmetry_axis", expand=True)

        features = layout.box()
        features.label(text="Сохранение формы")
        features.prop(settings, "preserve_boundary")
        features.prop(settings, "preserve_sharp")
        angle = features.row()
        angle.enabled = settings.preserve_sharp
        angle.prop(settings, "sharp_angle_degrees")

        layout.label(text="Тестовая копия не меняет топологию")
        layout.operator(AI_RETOPO_OT_run.bl_idname)
        layout.operator(AI_RETOPO_OT_roundtrip.bl_idname)


_CLASSES = (
    AI_RETOPO_PG_settings,
    AI_RETOPO_OT_run,
    AI_RETOPO_OT_roundtrip,
    AI_RETOPO_PT_panel,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.ai_retopo_settings = bpy.props.PointerProperty(
        type=AI_RETOPO_PG_settings
    )


def unregister():
    del bpy.types.Scene.ai_retopo_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)