from dataclasses import asdict

from hydra.core.config_store import ConfigStore

from .encoder import Encoder
from .encoder_depthsplat import EncoderDepthSplat, EncoderDepthSplatCfg

EncoderCfg = EncoderDepthSplatCfg

# Expose Python defaults to Hydra so existing model.encoder.* overrides still work.
ConfigStore.instance().store(
    group="model/encoder", name="depthsplat_defaults", node=asdict(EncoderDepthSplatCfg())
)


def get_encoder(cfg: EncoderCfg) -> Encoder:
    return EncoderDepthSplat(cfg)
