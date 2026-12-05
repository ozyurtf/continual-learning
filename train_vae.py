import os
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from config import get_args
from models import VAE3D
from dataset import VideoDataset
from utils import perceptual_loss, save_checkpoint, load_checkpoint


def is_ddp() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def is_main() -> bool:
    return (dist.get_rank() if is_ddp() else 0) == 0


def init_ddp():
    """Initialize the process group if running under torchrun; return its device or None."""
    if int(os.environ.get("RANK", -1)) == -1:
        return None
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


def unwrap(model):
    """Return the underlying module when wrapped in DDP."""
    return model.module if isinstance(model, DDP) else model


def train_vae(args, device):
    # bf16 autocast only on CUDA; MPS and CPU fall back to fp32.
    use_bf16 = args.precision == "bf16" and device.type == "cuda"

    if is_main():
        print(f"[VAE] device={device}  img={args.img_h}×{args.img_w}  c_z={args.c_z}  "
              f"precision={'bf16' if use_bf16 else 'fp32'}  "
              f"world_size={dist.get_world_size() if is_ddp() else 1}")

    dataset = VideoDataset(
        data_root=args.data_root,
        split="train",
        seq_len=4,
        img_h=args.img_h,
        img_w=args.img_w,
        video_folders=args.video_folders,
        max_videos=args.max_videos,
        random_start=True,
    )

    sampler = DistributedSampler(dataset, shuffle=True) if is_ddp() else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    vae = VAE3D(c_z=args.c_z).to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=args.vae_lr)

    start_epoch = 0
    if args.vae_checkpoint is not None:
        start_epoch = load_checkpoint(args.vae_checkpoint, vae, optimizer, device)
        if is_main():
            print(f"  Resumed from epoch {start_epoch}")

    if is_ddp():
        vae = DDP(vae, device_ids=[device.index])

    if is_main():
        os.makedirs(args.vae_checkpoint_dir, exist_ok=True)

    for epoch in range(start_epoch + 1, args.vae_epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)

        vae.train()
        total_loss = 0.0 
        total_recon = 0.0 
        total_kl = 0.0 
        total_perc = 0.0
        n_batches = 0

        for _, _, frames in tqdm(loader, desc=f"Epoch {epoch}/{args.vae_epochs}", leave=False, disable=not is_main()):
            frames = frames.permute(0, 2, 1, 3, 4).to(device)

            # Convs and matmuls run in bf16; weights, optimizer state, norms,
            # softmax and losses stay in fp32.
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                recon, mu, log_var = vae(frames)

                # Back to fp32 so the bf16 rounding of the output (~1/256 near 1.0)
                # doesn't enter the losses.
                recon   = recon.float()
                mu      = mu.float()
                log_var = log_var.float()

                loss_recon = F.l1_loss(recon, frames)
                loss_kl    = VAE3D.kl_loss(mu, log_var)
                loss = loss_recon + args.beta_kl * loss_kl
                if args.w_perceptual > 0:
                    B, C, T, H, W = frames.shape
                    recon_2d  = recon.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
                    frames_2d = frames.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
                    loss_perc = perceptual_loss(recon_2d, frames_2d)
                    loss = loss + args.w_perceptual * loss_perc
                else:
                    loss_perc = torch.tensor(0.0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss  += loss.item()
            total_recon += loss_recon.item()
            total_kl    += loss_kl.item()
            total_perc  += loss_perc.item()
            n_batches   += 1

        if is_main():
            n = max(n_batches, 1)
            print(f"[VAE] epoch {epoch:4d}  loss={total_loss / n:.4f}  "
                  f"recon={total_recon / n:.4f}  kl={total_kl / n:.4f}  perc={total_perc / n:.4f}")

            if epoch % args.save_every == 0 or epoch == args.vae_epochs:
                path = os.path.join(args.vae_checkpoint_dir, f"vae_epoch{epoch:04d}.pt")
                save_checkpoint({"model":     unwrap(vae).state_dict(),
                                 "optimizer": optimizer.state_dict(),
                                 "epoch":     epoch}, path)
                print(f"  Saved {path}")


def main():
    args = get_args()
    ddp_device = init_ddp()
    device = ddp_device if ddp_device is not None else args.device

    train_vae(args, device)

    if is_ddp():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
