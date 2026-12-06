import os
import torch
import torch.nn.functional as F
from models import VAE3D
from torchcodec.decoders import VideoDecoder
import torchvision.transforms.functional as TF

dino_model = None

def perceptual_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Perceptual loss using DINOv2 (ViT-S/14) intermediate patch features.

    Extracts features from the last 2 transformer blocks and computes L1
    between pred and target feature maps.

    Inputs: (B, 3, H, W) float32 in [0, 1].
    Returns: scalar tensor.

    Note: requires internet access on first run to download DINOv2 weights
    via torch.hub (~85 MB, cached after first download).
    """
    global dino_model
    if dino_model is None:
        dino_model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=True
        )
        for p in dino_model.parameters():
            p.requires_grad_(False)
        dino_model.eval()

    dino_model = dino_model.to(pred.device)

    # Normalize to ImageNet stats
    mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1, 3, 1, 1)

    # DINOv2 patch size is 14 — resize spatial dims to nearest multiple of 14
    H, W = pred.shape[-2], pred.shape[-1]
    H14 = max((H // 14) * 14, 14)
    W14 = max((W // 14) * 14, 14)
    pred_r   = F.interpolate(pred,   size=(H14, W14), mode="bilinear", align_corners=False)
    target_r = F.interpolate(target, size=(H14, W14), mode="bilinear", align_corners=False)

    pred_n   = (pred_r   - mean) / std
    target_n = (target_r - mean) / std

    # Extract last 2 transformer block outputs: each (B, N_patches, embed_dim)
    feat_pred   = dino_model.get_intermediate_layers(pred_n,   n=2)
    feat_target = dino_model.get_intermediate_layers(target_n, n=2)

    loss = sum(F.l1_loss(fp, ft.detach())
               for fp, ft in zip(feat_pred, feat_target))
    return loss / len(feat_pred)


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer = None,
                    device: torch.device = torch.device("cpu"),
                    ema: torch.nn.Module = None) -> int:
    """
    Load model (and optionally optimizer and EMA) state from checkpoint.
    A checkpoint saved before EMA existed starts the EMA from the model weights.

    Returns:
        start_epoch (int): epoch to resume from
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if ema is not None:
        ema.load_state_dict(ckpt.get("ema", ckpt["model"]))
    return ckpt.get("epoch", 0)


def load_video(path: str, img_h: int, img_w: int) -> torch.Tensor:
    """All frames of a video as (T, 3, img_h, img_w) float32 in [0, 1]."""
    decoder = VideoDecoder(path, dimension_order="NCHW")
    frames = decoder.get_frames_in_range(0, len(decoder)).data.float() / 255.0
    return TF.resize(frames, [img_h, img_w], antialias=True)


def load_vae(path: str, device: torch.device, c_z: int = 32, channels: tuple = (64, 128, 256), use_attention = True, seed: int = 0):
    """
    Returns (vae, epoch). path = "init" gives the untrained model (epoch 0):
    freshly initialised weights, seeded so the result is reproducible.
    """
    if path == "init":
        torch.manual_seed(seed)
        vae = VAE3D(c_z=c_z).to(device)
        epoch = 0
        print(f"Initialised an untrained VAE3D (epoch 0, seed {seed})")
    else:
        vae = VAE3D(c_z=c_z, channels=channels, use_attention=use_attention).to(device)
        ckpt = torch.load(path, map_location=device)
        vae.load_state_dict(ckpt["model"])
        epoch = ckpt.get("epoch", "?")
        print(f"Loaded {path} (epoch {epoch})")
    vae.eval()
    return vae, epoch


@torch.no_grad()
def reconstruct(vae: VAE3D, frames: torch.Tensor, device: torch.device,
                clips_per_batch: int = 4):
    """
    frames: (T, 3, H, W) with T a multiple of 4.
    Returns:
        recon: (T, 3, H, W)
        mu:    (T // 4, c_z, 1, H / 4, W / 4)
    """
    T, C, H, W = frames.shape
    clips = frames.reshape(T // 4, 4, C, H, W)
    clips = clips.permute(0, 2, 1, 3, 4)

    recons, mus = [], []
    for i in range(0, clips.shape[0], clips_per_batch):
        x = clips[i:i + clips_per_batch].to(device)
        recon, mu, _ = vae(x)
        recons.append(recon.float().cpu())
        mus.append(mu.float().cpu())

    recon = torch.cat(recons).permute(0, 2, 1, 3, 4).reshape(T, C, H, W)
    return recon, torch.cat(mus)