import os
from pathlib import Path
import warnings
import copy

import hydra
import torch
import wandb
from colorama import Fore
from jaxtyping import install_import_hook
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers.wandb import WandbLogger
from torch import nn

from pytorch_lightning.plugins.environments import LightningEnvironment


# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.misc.wandb_tools import update_checkpoint_path
    from src.misc.resume_ckpt import find_latest_ckpt
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper
    from src.surface import get_mesh


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


class RestartOneCycleLROnExtension(Callback):
    """Restart an exhausted OneCycleLR while preserving the resumed fit state."""

    def on_train_start(self, trainer: Trainer, pl_module: ModelWrapper) -> None:
        if trainer.global_step <= 0 or trainer.max_steps < 0:
            return

        remaining_fit_steps = trainer.max_steps - trainer.global_step
        if remaining_fit_steps <= 0:
            return

        for scheduler_config in trainer.lr_scheduler_configs:
            scheduler = scheduler_config.scheduler
            scheduler_total_steps = getattr(scheduler, "total_steps", None)
            scheduler_last_epoch = getattr(scheduler, "last_epoch", None)
            if scheduler_total_steps is None or scheduler_last_epoch is None:
                continue

            remaining_scheduler_steps = scheduler_total_steps - scheduler_last_epoch
            if remaining_scheduler_steps >= remaining_fit_steps:
                continue

            if not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                raise TypeError(
                    "checkpointing.restart_lr_scheduler_on_extension only supports "
                    f"OneCycleLR, but found {type(scheduler).__name__}."
                )

            optimizer = scheduler.optimizer
            max_lrs = []
            for index, parameter_group in enumerate(optimizer.param_groups):
                max_lr = parameter_group.get("max_lr")
                if max_lr is None:
                    max_lr = scheduler.base_lrs[index] * 25.0
                max_lrs.append(max_lr)

            # The optimizer object and its state (including Adam moments) are
            # retained. Only the exhausted scheduler is replaced. The extra 10
            # steps match configure_optimizers and leave a small resume margin.
            restarted_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lrs,
                remaining_fit_steps + 10,
                pct_start=0.01,
                cycle_momentum=False,
                anneal_strategy="cos",
            )
            scheduler_config.scheduler = restarted_scheduler

            if trainer.is_global_zero:
                print(
                    cyan(
                        "Restarted exhausted OneCycleLR after full-state resume: "
                        f"global_step={trainer.global_step}, "
                        f"target_max_steps={trainer.max_steps}, "
                        f"old_scheduler={scheduler_last_epoch}/{scheduler_total_steps}, "
                        f"new_scheduler_steps={remaining_fit_steps + 10}."
                    )
                )


def normalize_module_path(module_path: str) -> str:
    module_path = module_path.strip().strip(".")
    for prefix in ("model_wrapper.", "module."):
        if module_path.startswith(prefix):
            module_path = module_path[len(prefix):]
    if not module_path:
        raise ValueError("Module path must not be empty.")
    return module_path


def get_module_by_path(model_wrapper: ModelWrapper, module_path: str) -> nn.Module:
    normalized_path = normalize_module_path(module_path)
    current_module: nn.Module = model_wrapper
    traversed = []
    for part in normalized_path.split("."):
        traversed.append(part)
        if not hasattr(current_module, part):
            raise ValueError(
                f"Module path '{module_path}' is invalid at '{'.'.join(traversed)}'."
            )
        current_module = getattr(current_module, part)
    if not isinstance(current_module, nn.Module):
        raise ValueError(f"'{module_path}' does not resolve to an nn.Module.")
    return current_module


def load_modules_from_checkpoint(
    model_wrapper: ModelWrapper,
    checkpoint_path: str | Path,
    module_paths: list[str],
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = model_wrapper.migrate_legacy_state_dict(state_dict)
    target_state = model_wrapper.state_dict()

    selected_state = {}
    skipped_shapes = []
    for module_path in module_paths:
        normalized_path = normalize_module_path(module_path)
        get_module_by_path(model_wrapper, normalized_path)
        prefix = f"{normalized_path}."
        matching_keys = [key for key in state_dict if key.startswith(prefix)]
        if not matching_keys:
            raise ValueError(
                f"No parameters with prefix '{prefix}' were found in {checkpoint_path}."
            )
        for key in matching_keys:
            if key not in target_state or state_dict[key].shape != target_state[key].shape:
                skipped_shapes.append(key)
                continue
            selected_state[key] = state_dict[key]

    if not selected_state:
        raise ValueError(f"No compatible tensors were found in {checkpoint_path}.")
    model_wrapper.load_state_dict(selected_state, strict=False)
    print(cyan(f"Loaded {len(selected_state)} selected tensors from {checkpoint_path}."))
    if skipped_shapes:
        print(cyan(f"Skipped {len(skipped_shapes)} incompatible tensors: {skipped_shapes}"))


def train_only_modules(model_wrapper: ModelWrapper, module_paths: list[str]) -> None:
    for parameter in model_wrapper.parameters():
        parameter.requires_grad = False

    trainable_count = 0
    for module_path in module_paths:
        normalized_path = normalize_module_path(module_path)
        module = get_module_by_path(model_wrapper, normalized_path)
        module_count = 0
        for parameter in module.parameters():
            parameter.requires_grad = True
            module_count += parameter.numel()
        trainable_count += module_count
        print(cyan(f"Training only '{normalized_path}' parameters: {module_count}"))

    if trainable_count == 0:
        raise ValueError("train_only_modules did not select any trainable parameters.")
    print(cyan(f"Total trainable parameters: {trainable_count}"))


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def train(cfg_dict: DictConfig):
    if cfg_dict["mode"] == "train" and cfg_dict["train"]["eval_model_every_n_val"] > 0:
        eval_cfg_dict = copy.deepcopy(cfg_dict)
        dataset_dir = str(cfg_dict["dataset"]["roots"]).lower()
        if "re10k" in dataset_dir:
            eval_path = "assets/evaluation_index_re10k.json"
        elif "dtu" in dataset_dir:
            eval_path = "assets/dtu_all_val.json"
        elif "dl3dv" in dataset_dir:
            if cfg_dict["dataset"]["view_sampler"]["num_context_views"] == 6:
                eval_path = "assets/dl3dv_start_0_distance_50_ctx_6v_tgt_8v.json"
            else:
                raise ValueError("unsupported number of views for dl3dv")
        else:
            raise Exception("Fail to load eval index path")
        eval_cfg_dict["dataset"]["view_sampler"] = {
            "name": "evaluation",
            "index_path": eval_path,
            "num_context_views": cfg_dict["dataset"]["view_sampler"]["num_context_views"],
        }
        eval_cfg = load_typed_root_config(eval_cfg_dict)
    else:
        eval_cfg = None

    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # Set up the output directory.
    if cfg_dict.output_dir is None:
        output_dir = Path(
            hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
        )
    else:  # for resuming
        output_dir = Path(cfg_dict.output_dir)
        os.makedirs(output_dir, exist_ok=True)
    print(cyan(f"Saving outputs to {output_dir}."))

    # Set up logging with wandb.
    callbacks = []
    if cfg_dict.wandb.mode != "disabled" and cfg.mode == "train":
        wandb_extra_kwargs = {}
        if cfg_dict.wandb.id is not None:
            wandb_extra_kwargs.update({'id': cfg_dict.wandb.id,
                                       'resume': "must"})
        logger = WandbLogger(
            entity=cfg_dict.wandb.entity,
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=os.path.basename(cfg_dict.output_dir),
            tags=cfg_dict.wandb.get("tags", None),
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
            **wandb_extra_kwargs,
        )
        callbacks.append(LearningRateMonitor("step", True))

        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger()

    if cfg.checkpointing.restart_lr_scheduler_on_extension:
        if not cfg.checkpointing.resume:
            raise ValueError(
                "checkpointing.restart_lr_scheduler_on_extension requires "
                "checkpointing.resume=true."
            )
        callbacks.append(RestartOneCycleLROnExtension())

    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            monitor="info/global_step",
            mode="max",
        )
    )
    for cb in callbacks:
        cb.CHECKPOINT_EQUALS_CHAR = '_'

    # Prepare the checkpoint for loading.
    if cfg.checkpointing.resume:
        if not os.path.exists(output_dir / 'checkpoints'):
            checkpoint_path = None
        else:
            checkpoint_path = find_latest_ckpt(output_dir / 'checkpoints')
            print(f'resume from {checkpoint_path}')
    else:
        checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()

    trainer = Trainer(
        max_epochs=-1,
        accelerator="gpu",
        logger=logger,
        devices=torch.cuda.device_count(),
        strategy='ddp' if torch.cuda.device_count() > 1 else "auto",
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=cfg.trainer.check_val_every_n_epoch,
        enable_progress_bar=cfg.mode == "test",
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        max_steps=cfg.trainer.max_steps,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        num_nodes=cfg.trainer.num_nodes,
        plugins=LightningEnvironment() if cfg.use_plugins else None,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        get_encoder(cfg.model.encoder),
        get_decoder(cfg.model.decoder, cfg.dataset),
        get_losses(cfg.loss),
        step_tracker,
        eval_data_cfg=(
            None if eval_cfg is None else eval_cfg.dataset
        ),
        mesh=get_mesh(cfg.surface) if cfg.mode == "test" else None,
    )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
        world_size=trainer.world_size,
    )

    if cfg.mode == "train":
        print("train:", len(data_module.train_dataloader()))
        print("val:", len(data_module.val_dataloader()))
        print("test:", len(data_module.test_dataloader()))

    strict_load = not cfg.checkpointing.no_strict_load
    fit_checkpoint_path = checkpoint_path

    if cfg.mode == "train":
        if cfg.checkpointing.load_modules:
            if checkpoint_path is None:
                raise ValueError(
                    "checkpointing.load_modules requires checkpointing.load to resolve "
                    "to a checkpoint."
                )
            if cfg.checkpointing.resume:
                raise ValueError(
                    "checkpointing.load_modules cannot be combined with resume=true."
                )
            load_modules_from_checkpoint(
                model_wrapper,
                checkpoint_path,
                list(cfg.checkpointing.load_modules),
            )
            fit_checkpoint_path = None

        # only load monodepth
        if cfg.checkpointing.pretrained_monodepth is not None:
            strict_load = False
            pretrained_model = torch.load(cfg.checkpointing.pretrained_monodepth, map_location='cpu')
            if 'state_dict' in pretrained_model:
                pretrained_model = pretrained_model['state_dict']

            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained monodepth: {cfg.checkpointing.pretrained_monodepth}"
                )
            )

        # load pretrained mvdepth
        if cfg.checkpointing.pretrained_mvdepth is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_mvdepth, map_location='cpu')['model']

            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=False)
            print(
                cyan(
                    f"Loaded pretrained mvdepth: {cfg.checkpointing.pretrained_mvdepth}"
                )
            )
        
        # load full model
        if cfg.checkpointing.pretrained_model is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_model, map_location='cpu')
            if 'state_dict' in pretrained_model:
                pretrained_model = pretrained_model['state_dict']

            model_wrapper.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained weights: {cfg.checkpointing.pretrained_model}"
                )
            )

        # load pretrained depth
        if cfg.checkpointing.pretrained_depth is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_depth, map_location='cpu')['model']

            strict_load = True
            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained depth: {cfg.checkpointing.pretrained_depth}"
                )
            )

        if cfg.checkpointing.train_only_modules:
            train_only_modules(
                model_wrapper,
                list(cfg.checkpointing.train_only_modules),
            )

        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=fit_checkpoint_path)
    else:
        # load full model
        if cfg.checkpointing.pretrained_model is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_model, map_location='cpu')
            if 'state_dict' in pretrained_model:
                pretrained_model = pretrained_model['state_dict']

            model_wrapper.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained weights: {cfg.checkpointing.pretrained_model}"
                )
            )

        # load pretrained depth model only
        if cfg.checkpointing.pretrained_depth is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_depth, map_location='cpu')['model']

            strict_load = True
            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained depth: {cfg.checkpointing.pretrained_depth}"
                )
            )
            
        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    train()
