"""CLIP-UIE (winning DigiWatch model) loader and patch inference wrapper."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
_ARCH_ROOT = _HERE / "clip_uie"
_CONFIG_PATH = _ARCH_ROOT / "config" / "sr_sr3_32_256_CLIP-UIE.json"
DEFAULT_WEIGHTS_PATH = _HERE / "weights" / "CLIP-UIE.pth"
EXPECTED_SHA256 = "120459d27a41d45a243f2f4fd361fdb2ce40d0fbde435a69db22a5a8395ca724"


def _load_json_no_comments(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    return json.loads("\n".join(line.split("//", 1)[0] for line in lines))


class CLIPUIEDehazer:
    """Wrapper around SR3-based CLIP-UIE matching MahmoudElMezain/DigiWatch."""

    def __init__(
        self,
        weights_path: Optional[Path] = DEFAULT_WEIGHTS_PATH,
        device: Optional[str] = None,
        diffusion_steps: int = 2000,
        seed: int = 42,
        load_weights: bool = True,
    ) -> None:
        self.image_size = 256
        self.diffusion_steps = int(diffusion_steps)
        self.seed = int(seed)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if not _CONFIG_PATH.exists():
            raise FileNotFoundError(f"Missing CLIP-UIE config: {_CONFIG_PATH}")
        if str(_ARCH_ROOT) not in sys.path:
            sys.path.insert(0, str(_ARCH_ROOT))

        from model.sr3_modules.diffusion import GaussianDiffusion
        from model.sr3_modules.unet import UNet

        cfg = _load_json_no_comments(_CONFIG_PATH)
        options = cfg["model"]
        unet_cfg = options["unet"]
        denoiser = UNet(
            in_channel=unet_cfg["in_channel"],
            out_channel=unet_cfg["out_channel"],
            norm_groups=unet_cfg.get("norm_groups") or 32,
            inner_channel=unet_cfg["inner_channel"],
            channel_mults=unet_cfg["channel_multiplier"],
            attn_res=unet_cfg["attn_res"],
            res_blocks=unet_cfg["res_blocks"],
            dropout=unet_cfg["dropout"],
            image_size=self.image_size,
        )
        self.model = GaussianDiffusion(
            denoiser,
            image_size=self.image_size,
            channels=options["diffusion"]["channels"],
            conditional=options["diffusion"]["conditional"],
            inference_only=True,
        ).to(self.device)

        if load_weights:
            if weights_path is None or not Path(weights_path).exists():
                raise FileNotFoundError(
                    f"CLIP-UIE checkpoint not found at: {weights_path}\n"
                    "Run `python digiwatch_sim/download_weights.py` or download "
                    "I6480000_E3008_gen.pth (~391 MB) from "
                    "https://drive.google.com/drive/folders/190-6QlKtPKBcG1fxSlXLMKop2exzgGkM "
                    f"and save it as {DEFAULT_WEIGHTS_PATH}."
                )
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
            state = {k: v for k, v in ckpt.items() if k.startswith("denoise_fn.")}
            if not state:
                raise ValueError(f"Checkpoint {weights_path} contains no 'denoise_fn.*' weights.")
            self.model.load_state_dict(state, strict=True)

        self.model.eval()
        schedule = copy.deepcopy(options["beta_schedule"]["val"])
        schedule["n_timestep"] = self.diffusion_steps
        self.model.set_new_noise_schedule(schedule, device=self.device)

    @torch.no_grad()
    def enhance_patches(
        self,
        patches: Sequence[np.ndarray],
        batch_size: int = 1,
        use_fp16: bool = False,
        show_progress: bool = True,
    ) -> List[np.ndarray]:
        """Enhance a list of 256x256 uint8 RGB patches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        results: List[np.ndarray] = []
        total = len(patches)
        use_autocast = bool(use_fp16 and self.device.type == "cuda")

        for start in range(0, total, batch_size):
            batch_np = patches[start : start + batch_size]
            batch_t = torch.stack([
                torch.from_numpy(p.copy()).permute(2, 0, 1).float() / 255.0
                for p in batch_np
            ], dim=0).to(self.device)
            cond = batch_t * 2.0 - 1.0  # [-1, 1]

            # Deterministic per-patch noise matching DigiWatch behavior when batch_size=1
            torch.manual_seed(self.seed + start)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(self.seed + start)

            img = torch.randn_like(cond)
            step_iter = reversed(range(0, self.model.num_timesteps))
            if show_progress:
                desc = f"CLIP-UIE patch {start + 1}-{min(start + batch_size, total)}/{total}"
                step_iter = tqdm(step_iter, total=self.model.num_timesteps, desc=desc, leave=False)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_autocast):
                for t in step_iter:
                    img = self.model.p_sample(img, t, condition_x=cond)

            pred = (img.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) / 2.0
            for item in pred:
                arr = item.permute(1, 2, 0).numpy()
                results.append(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8))

        return results
