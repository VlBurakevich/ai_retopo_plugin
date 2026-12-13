import logging
import platform
import sys
from .mesh_io import as_mesh_buffers, create_result_object, read_input_mesh, read_mesh_buffers, remove_result
from time import perf_counter

import bpy


_LOG = logging.getLogger(__name__)
_MESH_API_VERSION = 15


class AI_RETOPO_PG_settings(bpy.types.PropertyGroup):
    quad_voxel: bpy.props.BoolProperty(
        name="Воксельная подготовка копии",
        description="Для проблемных мешей: может убрать тонкие детали и отдельные компоненты",
        default=False,
    )
    quad_target: bpy.props.IntProperty(
        name="Цель по квадам",
        description="Приблизительное число четырёхугольников для QuadriFlow",
        default=5000, min=32, max=200_000, soft_max=20_000,
    )
    mixed_output: bpy.props.BoolProperty(
        name="Смешанная сетка (квады + треугольники)",
        description="Объединять почти плоские пары треугольников без изменения бюджета после триангуляции",
        default=False,
    )
    adaptive: bpy.props.BoolProperty(
        name="Адаптивное упрощение (эксперимент)",
        description="Менять защиту контура по локальной форме и плотности сетки; доступно без приоритета поверхности",
        default=False,
    )
    lod_budgets: bpy.props.StringProperty(
        name="Бюджеты LOD",
        description="До восьми бюджетов треугольников через запятую, от большего к меньшему",
        default="40000, 20000, 10000",
    )
    refine_surface: bpy.props.BoolProperty(
        name="Приоритет поверхности",
        description="Дольше строит LOD и улучшает приближение поверхности; силуэт может измениться",
        default=False,
    )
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


def poll_mesh(operator_cls, context):
    obj = context.active_object
    if obj is None or obj.type != "MESH" or context.mode != "OBJECT":
        operator_cls.poll_message_set("Выберите объект типа Mesh в Object Mode")
        return False
    return True


def triangle_options(settings):
    return {
        "target_face_count": settings.target_face_count,
        "face_type": "TRIANGLES",
        "symmetry_axis": "NONE",
        "preserve_boundary": settings.preserve_boundary,
        "preserve_sharp": settings.preserve_sharp,
        "sharp_angle_degrees": settings.sharp_angle_degrees,
    }


def output_mesh(core, mesh, settings):
    if not settings.mixed_output:
        return mesh
    return core.merge_quads(as_mesh_buffers(mesh))


def lod_counts(mesh):
    mesh.calc_loop_triangles()
    return len(mesh.loop_triangles), sum(p.loop_total == 4 for p in mesh.polygons)


def create_triangle_lod(core, context, obj, settings, *, strategy=None):
    start = perf_counter()
    buffers, matrix_world = read_input_mesh(
        context, obj, settings.use_modifiers, triangulate=True,
    )
    read_ms = (perf_counter() - start) * 1000
    options = triangle_options(settings)
    start = perf_counter()
    if strategy is None:
        result_buffers = core.simplify_mesh(
            *buffers, options=options, refine_surface=settings.refine_surface,
            adaptive=settings.adaptive and not settings.refine_surface,
        )
        stats = None
    else:
        result_buffers, stats = core.profile_simplify_mesh(*buffers, options=options, strategy=strategy)
        stats.update(blender_read_ms=read_ms, native_call_ms=(perf_counter() - start) * 1000)
    start = perf_counter()
    if strategy is None:
        result_buffers = output_mesh(core, result_buffers, settings)
    result = create_result_object(context.collection, f"{obj.name}_LOD", matrix_world, result_buffers)
    if stats is not None:
        stats["blender_create_ms"] = (perf_counter() - start) * 1000
    return result, len(buffers[2]) - 1, stats


def parse_lod_budgets(text):
    fields = [part.strip() for part in text.split(",")]
    if not 1 <= len(fields) <= 8 or any(
        not (1 <= len(part) <= 7 and part.isascii() and part.isdecimal()) for part in fields
    ):
        raise ValueError("Укажите от 1 до 8 целых бюджетов через запятую, например 40000, 20000, 10000.")
    budgets = [int(part) for part in fields]
    if any(not 1 <= n <= 2_000_000 for n in budgets) or any(
        a <= b for a, b in zip(budgets, budgets[1:])
    ):
        raise ValueError("Бюджеты должны строго убывать и быть от 1 до 2 000 000.")
    return budgets


def create_lod_chain(core, context, obj, settings, budgets):
    buffers, matrix_world = read_input_mesh(context, obj, settings.use_modifiers, triangulate=True)
    levels = core.simplify_lod_chain(
        *buffers, options=triangle_options(settings), budgets=budgets,
        refine_surface=settings.refine_surface,
        adaptive=settings.adaptive and not settings.refine_surface,
    )
    collection = bpy.data.collections.new(f"{obj.name}_LODs")
    created = []
    try:
        context.collection.children.link(collection)
        for index, (budget, mesh) in enumerate(zip(budgets, levels, strict=True)):
            lod = create_result_object(collection, f"{obj.name}_LOD{index}", matrix_world, output_mesh(core, mesh, settings))
            created.append(lod)
            lod["lod_level"] = index
            lod["target_triangles"] = budget
            if index > 0:
                lod.hide_render = True
                lod.hide_set(True, view_layer=context.view_layer)
    except Exception:
        for lod in created:
            remove_result(lod)
        bpy.data.collections.remove(collection)
        raise
    return collection, created


def run_mesh_bridge(operator: bpy.types.Operator, context: bpy.types.Context,
                    *, operation: str) -> set[str]:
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
        if operation == "quad_ai":
            from .quad_retopo import create_quad_retopology
            result = create_quad_retopology(ai_retopo_core, context, obj, settings)
            failed = result.get("gnn_fit_error")
            state = f"Выбран {result['selected_method']}. RMS {result['surface_rms_percent']:.5f}%."
            if failed:
                state += f" GNN пропущена: {failed}"
            operator.report({"WARNING" if failed else "INFO"}, f"{result.name}: {result['quads']} квадов. {state}")
            return {"FINISHED"}
        if operation == "demo":
            from .demo import create_comparison
            collection, count, metrics = create_comparison(
                ai_retopo_core, context, obj, settings, method=operator.method,
            )
            errors = "; ".join(f"{name} {rms:.5f}%" for name, (rms, _) in metrics.items())
            warning = count > settings.target_face_count
            operator.report({"WARNING" if warning else "INFO"},
                            f"{collection.name}: {count}/{settings.target_face_count} треуг. RMS: {errors}")
            return {"FINISHED"}
        if operation == "chain":
            budgets = parse_lod_budgets(settings.lod_budgets)
            collection, levels = create_lod_chain(ai_retopo_core, context, obj, settings, budgets)
            counts = [lod_counts(lod.data)[0] for lod in levels]
            summary = ", ".join(f"LOD{i}: {count}/{budget}" for i, (count, budget) in enumerate(zip(counts, budgets, strict=True)))
            warning = any(count > budget for count, budget in zip(counts, budgets, strict=True))
            operator.report({"WARNING" if warning else "INFO"}, f"«{collection.name}»: {summary} (факт / бюджет).")
            return {"FINISHED"}
        if operation == "simplify":
            result, source_count, _ = create_triangle_lod(ai_retopo_core, context, obj, settings)
            target = settings.target_face_count
            count, quads = lod_counts(result.data)
            message = f"«{result.name}»: {source_count} → {count} треугольников (цель ≤{target}), квадов: {quads}."
            if count > target:
                operator.report({"WARNING"}, message + " Дальнейшее безопасное упрощение недоступно.")
            else:
                operator.report({"INFO"}, message)
            return {"FINISHED"}
        buffers, matrix_world = read_input_mesh(
            context, obj, settings.use_modifiers,
        )
        positions, corner_vertices, face_offsets = buffers
        options = {
            "target_face_count": settings.target_face_count,
            "face_type": settings.face_type,
            "symmetry_axis": settings.symmetry_axis,
            "preserve_boundary": settings.preserve_boundary,
            "preserve_sharp": settings.preserve_sharp,
            "sharp_angle_degrees": settings.sharp_angle_degrees,
        }

        if operation == "copy":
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
        return run_mesh_bridge(self, context, operation="inspect")


class AI_RETOPO_OT_roundtrip(bpy.types.Operator):
    bl_idname = "object.ai_retopo_roundtrip"
    bl_label = "Создать тестовую копию"
    bl_description = "Пропустить сетку через Rust и создать из ответа новый объект"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return poll_mesh(cls, context)

    def execute(self, context):
        return run_mesh_bridge(self, context, operation="copy")


class AI_RETOPO_OT_simplify(bpy.types.Operator):
    bl_idname = "object.ai_retopo_simplify"
    bl_label = "Создать LOD"
    bl_description = "Упростить сетку до целевого числа треугольников; без симметрии и переноса UV"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return poll_mesh(cls, context)

    def execute(self, context):
        return run_mesh_bridge(self, context, operation="simplify")


class AI_RETOPO_OT_lod_chain(bpy.types.Operator):
    bl_idname = "object.ai_retopo_lod_chain"
    bl_label = "Создать цепочку LOD"
    bl_description = "Создать уровни детализации по заданным бюджетам за один запуск"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return poll_mesh(cls, context)

    def execute(self, context):
        return run_mesh_bridge(self, context, operation="chain")


class AI_RETOPO_OT_demo(bpy.types.Operator):
    bl_idname = "object.ai_retopo_demo"
    bl_label = "Подгонка LOD"
    bl_options = {"UNDO"}

    method: bpy.props.EnumProperty(
        items=[("ALL", "Сравнение", ""), ("FIXED", "QEM", ""), ("GNN", "GNN", "")],
        default="ALL",
        options={"HIDDEN", "SKIP_SAVE"},
    )

    @classmethod
    def description(cls, context, properties):
        return {
            "FIXED": "Создать LOD: QEM и подгонка с фиксированным шагом без ИИ",
            "GNN": "Создать LOD: QEM и подгонка с шагом, выбранным нейросетью",
        }.get(properties.method, "Создать результаты для сравнения методов")

    @classmethod
    def poll(cls, context):
        return poll_mesh(cls, context)

    def execute(self, context):
        return run_mesh_bridge(self, context, operation="demo")


class AI_RETOPO_OT_quad_ai(bpy.types.Operator):
    bl_idname = "object.ai_retopo_quad_ai"
    bl_label = "Quad-ретопология с ИИ"
    bl_description = "Построить четырёхугольную сетку QuadriFlow и проверить нейросетевую подгонку"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return poll_mesh(cls, context)

    def execute(self, context):
        return run_mesh_bridge(self, context, operation="quad_ai")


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

        quad = layout.box()
        quad.prop(settings, "quad_target")
        quad.prop(settings, "quad_voxel")
        quad.operator(AI_RETOPO_OT_quad_ai.bl_idname)

        topology = layout.box()
        topology.label(text="Уровни детализации")
        topology.prop(settings, "target_face_count", text="Бюджет треугольников")
        topology.prop(settings, "mixed_output")
        topology.prop(settings, "refine_surface")
        adaptive = topology.row()
        adaptive.enabled = not settings.refine_surface
        adaptive.prop(settings, "adaptive")

        features = layout.box()
        features.label(text="Сохранение формы")
        features.prop(settings, "preserve_boundary")
        features.prop(settings, "preserve_sharp")
        angle = features.row()
        angle.enabled = settings.preserve_sharp
        angle.prop(settings, "sharp_angle_degrees")

        layout.operator(AI_RETOPO_OT_simplify.bl_idname)
        chain = layout.box()
        chain.prop(settings, "lod_budgets")
        chain.operator(AI_RETOPO_OT_lod_chain.bl_idname)
        demo = layout.box()
        demo.label(text="Эксперимент: подгонка поверхности")
        methods = demo.row(align=True)
        methods.operator(AI_RETOPO_OT_demo.bl_idname, text="QEM").method = "FIXED"
        methods.operator(AI_RETOPO_OT_demo.bl_idname, text="GNN").method = "GNN"
        debug = layout.box()
        debug.label(text="Диагностика параметров")
        debug.prop(settings, "face_type")
        debug.prop(settings, "symmetry_axis", expand=True)
        debug.operator(AI_RETOPO_OT_run.bl_idname)
        debug.operator(AI_RETOPO_OT_roundtrip.bl_idname)


_CLASSES = (
    AI_RETOPO_PG_settings,
    AI_RETOPO_OT_run,
    AI_RETOPO_OT_roundtrip,
    AI_RETOPO_OT_simplify,
    AI_RETOPO_OT_lod_chain,
    AI_RETOPO_OT_demo,
    AI_RETOPO_OT_quad_ai,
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
