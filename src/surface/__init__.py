from typing import Union

from .mesh_exporter import GSMeshExporter
from .tsdf_gs import TsdfGs, TsdfGsCfgWrapper


MESHES = {TsdfGsCfgWrapper: TsdfGs}
MeshCfgWrapper = Union[TsdfGsCfgWrapper]


def get_mesh(cfg: MeshCfgWrapper | None) -> GSMeshExporter | None:
    if cfg is None:
        return None
    return MESHES[type(cfg)](cfg)
