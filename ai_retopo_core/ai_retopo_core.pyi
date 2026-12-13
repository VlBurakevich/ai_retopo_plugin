from collections.abc import Buffer, Callable
from typing import Final, Literal, TypedDict


MESH_API_VERSION: Final[int]

_MeshInput = tuple[Buffer, Buffer, Buffer]
_Bounds = tuple[float, float, float, float, float, float]

def fit_quad_positions(source: _MeshInput, quads: _MeshInput, triangles: _MeshInput, layers: list[tuple[list[list[float]], list[float]]] | None = None) -> tuple[list[float], float]: ...

def guard_quad_fit(quads: _MeshInput, fitted: Buffer) -> tuple[list[float], float]: ...

def merge_quads(source: _MeshInput) -> tuple[list[float], list[int], list[int]]: ...

def fit_demo_lod(source: _MeshInput, lod: _MeshInput, layers: list[tuple[list[list[float]], list[float]]] | None = None) -> tuple[list[float], list[int], list[int]]: ...

def fit_lod_steps(source: _MeshInput, lod: _MeshInput, samples: int, policy: Callable[..., list[float]]) -> tuple[list[float], list[int], list[int]]: ...

def clean_triangles(source: _MeshInput) -> tuple[list[float], list[int], list[int]]: ...

def quality_lods(source: _MeshInput, budgets: list[int], method: Literal["contour", "refined-area", "refined-contour", "refined-contour-strong"]) -> list[tuple[list[float], list[int], list[int]]]: ...

def quality_predict(features: list[float], mean: list[float], scale: list[float], layers: list[tuple[list[list[float]], list[float]]]) -> list[float]: ...

_RankResult = tuple[tuple[list[float], list[int], list[int]], list[tuple[int, int, list[list[float]]]]]

def rank_probe(source: _MeshInput, budget: int, checkpoint: int, choice: int) -> _RankResult: ...
def rank_lod(source: _MeshInput, budget: int, coefficients: list[float], min_gain: float, interval: int) -> _RankResult: ...


class LodPlanner:
    def __init__(self, source: _MeshInput) -> None: ...
    def features(self) -> list[list[float]]: ...
    def solve(self, budget: int, actions: list[int]) -> tuple[tuple[list[float], list[int], list[int]], bool, int]: ...

def simplify_regional_lod(
        source: _MeshInput, budget: int, policy: Literal["uniform", "detail", "seams", "soft", "soft-strong"],
        *, flexible: bool = False,
) -> tuple[tuple[list[float], list[int], list[int]], list[tuple[int, int | None, int, float]]]: ...

def patch_features(source: _MeshInput, bounds: list[_Bounds]) -> list[tuple[int, list[float]] | None]: ...

def simplify_regions(source: _MeshInput, budget: int, regions: list[tuple[_Bounds, float]]) -> tuple[list[float], list[int], list[int]]: ...


def cluster_mesh(source: _MeshInput, target: int, *, preserve_boundary: bool = False) -> tuple[list[float], list[int], list[int]]: ...


def topology_counts(source: _MeshInput) -> tuple[int, int, int]: ...

def select_patches(source: _MeshInput) -> list[list[float]]: ...


def weld_positions(source: _MeshInput) -> tuple[list[float], list[int], list[int]]: ...


def simplify_patch(
        source: _MeshInput, budgets: list[int], bounds: _Bounds, weight: float,
) -> tuple[list[tuple[list[float], list[int], list[int]]], int, list[float]]: ...


def compare_patch(
        source: _MeshInput, result: _MeshInput, bounds: _Bounds, samples: int, seed: int,
) -> list[tuple[int, float, float]]: ...


class RetopoOptions(TypedDict):
    target_face_count: int
    face_type: Literal["QUADS", "TRIANGLES", "MIXED"]
    symmetry_axis: Literal["NONE", "X", "Y", "Z"]
    preserve_boundary: bool
    preserve_sharp: bool
    sharp_angle_degrees: float


def inspect_mesh(
        name: str,
        positions: Buffer,
        corner_vertices: Buffer,
        face_offsets: Buffer,
        options: RetopoOptions,
) -> str: ...


def roundtrip_mesh(
    positions: Buffer,
    corner_vertices: Buffer,
    face_offsets: Buffer,
    options: RetopoOptions,
) -> tuple[list[float], list[int], list[int]]: ...


def simplify_mesh(
        positions: Buffer,
        corner_vertices: Buffer,
        face_offsets: Buffer,
        options: RetopoOptions,
        *,
        refine_surface: bool = False,
        adaptive: bool = False,
) -> tuple[list[float], list[int], list[int]]: ...


def profile_simplify_mesh(
        positions: Buffer,
        corner_vertices: Buffer,
        face_offsets: Buffer,
        options: RetopoOptions,
        strategy: Literal["baseline", "cached", "optimal", "area", "curvature", "contour-light", "contour", "contour-strong", "contour-4", "refined-area", "adaptive", "soft-sharp"],
) -> tuple[tuple[list[float], list[int], list[int]], dict[str, int | float]]: ...


def simplify_lod_chain(
        positions: Buffer,
        corner_vertices: Buffer,
        face_offsets: Buffer,
        options: RetopoOptions,
        budgets: list[int],
        *,
        refine_surface: bool = False,
        adaptive: bool = False,
) -> list[tuple[list[float], list[int], list[int]]]: ...


def compare_surfaces(
        source: tuple[Buffer, Buffer, Buffer],
        result: tuple[Buffer, Buffer, Buffer],
        samples: int,
) -> tuple[float, float, float]: ...

def compare_silhouettes(
        source: tuple[Buffer, Buffer, Buffer],
        result: tuple[Buffer, Buffer, Buffer],
        resolution: int,
        regions: list[tuple[int, tuple[float, float, float, float]]],
        frame: tuple[float, float, float, float, float, float] | None = None,
) -> tuple[int, list[tuple[list[int], list[float | None]]], list[float | None], float | None]: ...
