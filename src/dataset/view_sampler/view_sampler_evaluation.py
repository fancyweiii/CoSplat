import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from dacite import Config, from_dict
from jaxtyping import Float, Int64
from torch import Tensor

from ...evaluation.evaluation_index_generator import IndexEntry
from ...misc.step_tracker import StepTracker
from ..types import Stage
from .view_sampler import ViewSampler


@dataclass
class ViewSamplerEvaluationCfg:
    name: Literal["evaluation"]
    index_path: Path
    num_context_views: int


class ViewSamplerEvaluation(ViewSampler[ViewSamplerEvaluationCfg]):
    index: dict[str, tuple[IndexEntry, ...] | None]

    def __init__(
        self,
        cfg: ViewSamplerEvaluationCfg,
        stage: Stage,
        is_overfitting: bool,
        cameras_are_circular: bool,
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__(cfg, stage, is_overfitting, cameras_are_circular, step_tracker)

        dacite_config = Config(cast=[tuple])
        with cfg.index_path.open("r") as f:
            raw_index = json.load(f)

        self.index = {}
        for scene, raw_entry in raw_index.items():
            if raw_entry is None:
                self.index[scene] = None
            elif isinstance(raw_entry, list):
                self.index[scene] = tuple(
                    from_dict(IndexEntry, entry, dacite_config)
                    for entry in raw_entry
                )
            else:
                # Keep the original one-entry-per-scene index format working.
                self.index[scene] = (
                    from_dict(IndexEntry, raw_entry, dacite_config),
                )

    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
        device: torch.device = torch.device("cpu"),
        **kwargs,
    ) -> tuple[
        Int64[Tensor, " context_view"],  # indices for context views
        Int64[Tensor, " target_view"],  # indices for target views
    ]:
        entries = self.index.get(scene)
        if not entries:
            raise ValueError(f"No indices available for scene {scene}.")
        repeat_index = kwargs.get("repeat_index")
        entry_index = 0 if repeat_index is None else int(repeat_index) % len(entries)
        entry = entries[entry_index]
        if len(entry.context) != self.cfg.num_context_views:
            raise ValueError(
                f"Evaluation entry {entry_index} for {scene} has "
                f"{len(entry.context)} context views, expected "
                f"{self.cfg.num_context_views}."
            )
        context_indices = torch.tensor(entry.context, dtype=torch.int64, device=device)
        target_indices = torch.tensor(entry.target, dtype=torch.int64, device=device)
        return context_indices, target_indices

    @property
    def num_context_views(self) -> int:
        return self.cfg.num_context_views

    @property
    def num_target_views(self) -> int:
        return 0
