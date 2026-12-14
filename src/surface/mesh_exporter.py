from abc import ABC, abstractmethod
from dataclasses import fields
from typing import Generic, TypeVar

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians


TConfig = TypeVar("TConfig")
TWrapper = TypeVar("TWrapper")


class GSMeshExporter(ABC, Generic[TConfig, TWrapper]):
    cfg: TConfig
    name: str

    def __init__(self, cfg: TWrapper) -> None:
        super().__init__()
        (field,) = fields(type(cfg))
        self.cfg = getattr(cfg, field.name)
        self.name = field.name

    @abstractmethod
    def main(
        self,
        prediction_train: DecoderOutput,
        prediction_val: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        output: str,
    ) -> str:
        pass
