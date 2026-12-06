import argparse
import torch


def get_device(req: str = "auto") -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_args():
    p = argparse.ArgumentParser(description="CLEVRER VAE")

    p.add_argument("--data_root", default=".",
                   help="Root directory containing video_train/, video_validation/, etc.")
    p.add_argument("--latent_root", default="latent_root",
                   help="Root directory for the VAE latents and their stats "
                        "(kept separate from --data_root so latents never land next to the videos)")
    p.add_argument("--split", default="train", choices=["train", "val", "test"],
                   help="Which split frame_to_latent.py encodes. Stats are computed only for 'train'.")
    p.add_argument("--vae_checkpoint_dir", default="vae_checkpoints",
                   help="Directory where train_vae.py saves VAE checkpoints")
    p.add_argument("--dit_checkpoint_dir", default="dit_checkpoints",
                   help="Directory where train_dit.py saves DiT checkpoints")
    p.add_argument("--video_folders", default=None,
                   help="Comma-separated subfolder names to restrict training "
                        "(e.g. 'video_00000-01000' for local testing). None = all folders.")
    p.add_argument("--max_videos", type=int, default=None,
                   help="Cap the total number of videos used (e.g. 5 for quick local tests). "
                        "Applied after folder filtering.")

    p.add_argument("--img_h", type=int, default=160, help="Frame height after resize")
    p.add_argument("--img_w", type=int, default=240, help="Frame width after resize")
    p.add_argument("--c_z", type=int, default=32, help="VAE latent channels")
    
    p.add_argument("--vae_epochs", type=int, default=50)
    p.add_argument("--dit_epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--vae_lr", type=float, default=1e-4)
    p.add_argument("--dit_lr", type=float, default=1e-4)
    p.add_argument("--dit_accumulation_steps", type=int, default=8)
    p.add_argument("--dit_ema_decay", type=float, default=0.999,
                   help="EMA decay for the DiT weights, applied once per optimizer step")
    p.add_argument("--beta_kl", type=float, default=1e-4,
                   help="KL divergence weight")
    p.add_argument("--w_perceptual", type=float, default=0.1,
                   help="Perceptual loss weight (0 = disabled)")
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp32"],
                   help="bf16 = mixed precision with autocast (CUDA only; weights and "
                        "optimizer stay fp32). fp32 = no autocast.")

    p.add_argument("--vae_checkpoint", default=None,
                   help="Path to a VAE checkpoint: train_vae.py resumes from it, "
                        "frame_to_latent.py encodes with it (required there)")

    p.add_argument("--dit_checkpoint", default=None,
                   help="Path to a DiT checkpoint: train_dit.py resumes from it")

    p.add_argument("--num_past_latents", type=int, default=12,
                   help="Number of (clean) past latents that will be used as context when predicting the future latents")

    p.add_argument("--num_future_latents", type=int, default=4, 
                   help="Number of future latents to predict")

    p.add_argument("--save_every", type=int, default=5,
                   help="Save checkpoint every N epochs")

    p.add_argument("--num_workers", type=int, default=0,
                   help="DataLoader workers (0 recommended on MPS/Mac)")

    p.add_argument("--device", default="auto",
                   help="Device: 'auto' (cuda→mps→cpu), 'cuda', 'mps', or 'cpu'")

    args = p.parse_args()
    args.device = get_device(args.device)

    if args.video_folders is not None:
        args.video_folders = [f.strip() for f in args.video_folders.split(",")]

    return args
