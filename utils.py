import os
import torch
import torch.nn.functional as F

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
                    device: torch.device = torch.device("cpu")) -> int:
    """
    Load model (and optionally optimizer) state from checkpoint.

    Returns:
        start_epoch (int): epoch to resume from
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("epoch", 0)
