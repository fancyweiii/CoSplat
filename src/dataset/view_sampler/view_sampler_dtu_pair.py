from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from jaxtyping import Float, Int64
from torch import Tensor

from ...misc.step_tracker import StepTracker
from ..types import Stage
from .view_sampler import ViewSampler


@dataclass
class ViewSamplerDTUPairCfg:
    name: Literal["dtu_pair"]
    pair_path: Path
    num_context_views: int
    num_target_views: int


def resolve_pair_path(path: Path) -> Path:
    if path.is_absolute():
        return path

    project_root = Path(__file__).resolve().parents[3]
    project_path = project_root / path
    if project_path.is_file():
        return project_path

    return path


def load_dtu_pairs(path: Path) -> dict[int, list[int]]:
    """Read DTU pair.txt while preserving its source-view ranking."""
    with path.open("r") as file:
        first_line = file.readline()
        if not first_line:
            raise ValueError(f"Empty DTU pair file: {path}")
        num_references = int(first_line.strip())

        pairs: dict[int, list[int]] = {}
        for _ in range(num_references):
            reference_line = file.readline()
            pair_line = file.readline()
            if not reference_line or not pair_line:
                raise ValueError(f"Truncated DTU pair file: {path}")

            reference = int(reference_line.strip())
            values = pair_line.split()
            num_sources = int(values[0])
            expected_values = 1 + 2 * num_sources
            if len(values) != expected_values:
                raise ValueError(
                    f"Malformed pair entry for reference {reference} in {path}: "
                    f"expected {expected_values} values, got {len(values)}."
                )

            # pair.txt stores (source index, score) pairs in descending score order.
            sources = [int(values[index]) for index in range(1, len(values), 2)]
            if reference in pairs:
                raise ValueError(f"Duplicate reference {reference} in {path}.")
            if reference in sources:
                raise ValueError(
                    f"Reference {reference} appears in its own source list in {path}."
                )
            pairs[reference] = sources

    if len(pairs) != num_references:
        raise ValueError(
            f"Expected {num_references} references in {path}, got {len(pairs)}."
        )
    return pairs


class ViewSamplerDTUPair(ViewSampler[ViewSamplerDTUPairCfg]):
    """Sample one DTU reference target and its top-ranked source views."""

    pairs: dict[int, list[int]]
    reference_views: tuple[int, ...]

    def __init__(
        self,
        cfg: ViewSamplerDTUPairCfg,
        stage: Stage,
        is_overfitting: bool,
        cameras_are_circular: bool,
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__(cfg, stage, is_overfitting, cameras_are_circular, step_tracker)

        if not 2 <= cfg.num_context_views <= 4:
            raise ValueError(
                "dtu_pair.num_context_views must be between 2 and 4, got "
                f"{cfg.num_context_views}."
            )
        if cfg.num_target_views != 1:
            raise ValueError(
                "dtu_pair uses exactly one reference target, got "
                f"num_target_views={cfg.num_target_views}."
            )

        pair_path = resolve_pair_path(cfg.pair_path)
        if not pair_path.is_file():
            raise FileNotFoundError(f"DTU pair file does not exist: {pair_path}")
        self.pairs = load_dtu_pairs(pair_path)
        self.reference_views = tuple(sorted(self.pairs))

        insufficient = {
            reference: len(sources)
            for reference, sources in self.pairs.items()
            if len(sources) < cfg.num_context_views
        }
        if insufficient:
            raise ValueError(
                f"DTU pair file {pair_path} lacks enough ranked sources for "
                f"num_context_views={cfg.num_context_views}: {insufficient}."
            )

    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
        device: torch.device = torch.device("cpu"),
        repeat_index: int | None = None,
        **kwargs,
    ) -> tuple[
        Int64[Tensor, " context_view"],
        Int64[Tensor, " target_view"],
    ]:
        del scene, intrinsics, kwargs
        num_views = extrinsics.shape[0]
        valid_references = tuple(
            reference
            for reference in self.reference_views
            if reference < num_views
            and all(
                source < num_views
                for source in self.pairs[reference][: self.cfg.num_context_views]
            )
        )
        if not valid_references:
            raise ValueError(
                f"No DTU pair entries are valid for an example with {num_views} views."
            )

        if repeat_index is None:
            reference_offset = torch.randint(
                len(valid_references), size=tuple(), device=device
            ).item()
        else:
            reference_offset = repeat_index % len(valid_references)
        reference = valid_references[reference_offset]

        context_indices = torch.tensor(
            self.pairs[reference][: self.cfg.num_context_views],
            dtype=torch.int64,
            device=device,
        )
        target_indices = torch.tensor(
            [reference], dtype=torch.int64, device=device
        )
        return context_indices, target_indices

    @property
    def num_context_views(self) -> int:
        return self.cfg.num_context_views

    @property
    def num_target_views(self) -> int:
        return 1
