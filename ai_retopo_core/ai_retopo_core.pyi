from collections.abc import Buffer
from typing import Final, Literal, TypedDict


MESH_API_VERSION: Final[int]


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