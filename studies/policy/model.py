"""ACT from LeRobot. Inputs are the three cameras and the measured joints; object, controller and fingertip poses are never read."""

import numpy as np
import torch
from arms import CAMERAS, CHUNK, H, W
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

MEAN, STD = (
    torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
    torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
)
KEYS = [f"observation.images.{c}" for c in CAMERAS]


def build(device, pretrained=True, **kw):
    cfg = ACTConfig(
        input_features={k: PolicyFeature(FeatureType.VISUAL, (3, H, W)) for k in KEYS}
        | {"observation.state": PolicyFeature(FeatureType.STATE, (14,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (14,))},
        chunk_size=CHUNK,
        n_action_steps=CHUNK,
        device=str(device),
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if pretrained else None,
        **kw,
    )
    return ACTPolicy(cfg).to(device)


def batch(images, state, stats, device):
    """images (B, cameras, H, W, 3) uint8, state (B, 14)."""
    x = images.to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255)
    x = (x - MEAN.to(device)) / STD.to(device)
    s = (state.to(device, non_blocking=True) - stats["state_mean"].to(device)) / stats["state_std"].to(device)
    return {k: x[:, i] for i, k in enumerate(KEYS)} | {"observation.state": s}


class Policy:
    """Callable for piper_teleop.rollout. Draws the cameras only when it is asked for a new chunk."""

    def __init__(self, path, cfg, device="cpu"):
        import cv2

        from piper_teleop.camera import _Cameras

        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.net, self.stats, self.device = build(device, pretrained=False), saved["stats"], device
        missing, extra = self.net.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in saved["model"].items()}, strict=False
        )
        assert not extra and all("vae_encoder" in k for k in missing), (missing, extra)
        self.net.eval()
        self.eyes, self.cv2 = _Cameras(cfg), cv2

    def look(self, qpos):
        im = self.eyes.render(qpos)
        return np.stack([self.cv2.resize(im[c], (W, H), interpolation=self.cv2.INTER_AREA) for c in CAMERAS])

    @torch.no_grad()
    def __call__(self, ob, frame):
        b = batch(
            torch.from_numpy(self.look(ob.qpos))[None],
            torch.from_numpy(ob.state.astype(np.float32))[None],
            self.stats,
            self.device,
        )
        a = self.net.predict_action_chunk(b)[0].float().cpu()
        return (a * self.stats["action_std"] + self.stats["action_mean"]).numpy()
