import os
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from config import get_args
from models import DiT
from dataset import LatentDataset
from utils import save_checkpoint, load_checkpoint, load_model_state
from torch.optim.lr_scheduler import LambdaLR
import math
import copy

mse = torch.nn.MSELoss()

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


def update_ema_dit(args, ema_model, model):
    """ema = decay * ema + (1 - decay) * model, parameter by parameter."""
    ema_params = list(ema_model.parameters())
    params = list(model.parameters())

    with torch.no_grad():
        for i in range(len(params)):
            ema_params[i].mul_(args.beta).add_(params[i], alpha=1 - args.beta)

    
def train_dit(args, device):
    use_bf16 = args.precision == "bf16" and device.type == "cuda"

    if is_main():
        print(f"[DiT] device={device} "
              f"precision={'bf16' if use_bf16 else 'fp32'}  "
              f"world_size={dist.get_world_size() if is_ddp() else 1}")

    dataset = LatentDataset(
        latent_root=args.latent_root,
        split="train",
        num_past_latents=args.num_past_latents,
        num_future_latents=args.num_future_latents,
        video_folders=args.video_folders,
        max_videos=args.max_videos,
    )

    sampler = DistributedSampler(dataset, shuffle=True) if is_ddp() else None

    loader = DataLoader(
        dataset = dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    dit = DiT(num_blocks=args.dit_num_blocks, 
              latent_root=args.latent_root, 
              num_past_latents=args.num_past_latents, 
              num_future_latents=args.num_future_latents,
              device=device).to(device)

    optimizer = torch.optim.Adam(dit.parameters(), lr=args.dit_lr)

    total_steps = args.dit_epochs * len(loader) // args.dit_accumulation_steps
    warmup_steps = int(0.05 * total_steps)

    def lr_lambda(step):
        start_step = start_epoch * len(loader) // args.dit_accumulation_steps
        step += start_step

        if step < warmup_steps:
            return step / warmup_steps

        progress     = (step - warmup_steps) / (total_steps - warmup_steps)
        angle        = math.pi * progress
        wave         = math.cos(angle)
        shifted_wave = 1 + wave  
        scaled_wave  = 0.5 * shifted_wave
        return scaled_wave

    
    start_epoch = 0
    if args.dit_checkpoint is not None:
        start_epoch = load_checkpoint(args.dit_checkpoint, dit, optimizer, device)
        for g in optimizer.param_groups:
            g["initial_lr"] = args.dit_lr

    scheduler = LambdaLR(optimizer, lr_lambda)            
        
    if args.dit_checkpoint is not None and is_main():
        print(f"  Resumed from epoch {start_epoch}, lr={scheduler.get_last_lr()[0]}")

    ema_dit = copy.deepcopy(dit)
    if args.dit_checkpoint is not None:
        ckpt = torch.load(args.dit_checkpoint, map_location=device)
        if "ema" in ckpt:
            load_model_state(ema_dit, ckpt["ema"])
            if is_main():
                print("  Loaded EMA from the checkpoint")
        elif is_main():
            print("  No EMA in the checkpoint; starting it from the resumed weights")
        del ckpt

    if is_ddp():
        dit = DDP(dit, device_ids=[device.index])

    if is_main():
        os.makedirs(args.dit_checkpoint_dir, exist_ok=True)

    for epoch in range(start_epoch + 1, args.dit_epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)

        dit.train()
        total_loss = 0.0 
        n_batches = 0
        step = 0
        grad_norms = []

        optimizer.zero_grad()
        for _, _, z_clean_past, z_clean_future, _ in tqdm(loader, desc=f"Epoch {epoch}/{args.dit_epochs}", leave=False, disable=not is_main()):
            z_clean_past = z_clean_past.to(device)
            z_clean_future = z_clean_future.to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                noise_pred, noise_gt  = dit(z_clean_past, z_clean_future)
                loss = mse(noise_pred, noise_gt)

            (loss / args.dit_accumulation_steps).backward()

            if (step + 1) % args.dit_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(dit.parameters(), max_norm=1.0)
                optimizer.step()
                update_ema_dit(args=args, ema_model=ema_dit, model=dit)
                optimizer.zero_grad()
                scheduler.step()
                grad_norms.append(grad_norm.detach())

            total_loss  += loss.item()
            n_batches   += 1
            step        += 1

        if is_main():
            n = max(n_batches, 1)
            g = torch.stack(grad_norms).float().cpu()
            print(f"[DiT] epoch {epoch:4d}  loss={total_loss / n:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}  "
                  f"grad_norm median={g.median():.3f} max={g.max():.3f}  "
                  f"clipped={(g > 1.0).float().mean() * 100:.0f}%")

            attn = unwrap(dit).dit[0].temporal_attn                                     # the layer that ran away without QK-norm
            W    = attn.in_proj_weight.detach()
            print(f"      temporal block 0  |W_q|={W[:512].norm():.1f}  |W_k|={W[512:1024].norm():.1f}  "
                  f"q_norm gain={attn.q_norm.weight.abs().mean():.2f}  k_norm gain={attn.k_norm.weight.abs().mean():.2f}")

            if epoch % args.save_every == 0 or epoch == args.dit_epochs:
                path     = os.path.join(args.dit_checkpoint_dir, f"dit_epoch{epoch:04d}.pt")
                
                save_checkpoint({"model":     unwrap(dit).state_dict(),
                                 "ema":       ema_dit.state_dict(),
                                 "optimizer": optimizer.state_dict(),
                                 "epoch":     epoch}, path)
                
                print(f"  Saved {path}")


def main():
    args = get_args()
    ddp_device = init_ddp()
    device = ddp_device if ddp_device is not None else args.device

    train_dit(args, device)

    if is_ddp():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
