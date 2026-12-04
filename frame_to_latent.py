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
from dataset import VideoDataset, SPLIT_DIRS
from utils import load_vae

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


def generate_latent(args, device):
    use_bf16 = args.precision == "bf16" and device.type == "cuda"

    if is_main():
        print(f"[VAE] device={device}  img={args.img_h}×{args.img_w}  c_z={args.c_z}  "
              f"precision={'bf16' if use_bf16 else 'fp32'}  "
              f"world_size={dist.get_world_size() if is_ddp() else 1}")

    dataset = VideoDataset(
        data_root=args.data_root,
        split=args.split,
        seq_len=128,
        img_h=args.img_h,
        img_w=args.img_w,
        video_folders=args.video_folders,
        max_videos=args.max_videos,
        random_start=False,
    )

    sampler = DistributedSampler(dataset, shuffle=True) if is_ddp() else None
    loader  = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if args.vae_checkpoint is None:
        raise ValueError("frame_to_latent.py needs --vae_checkpoint (path to the trained VAE checkpoint)")
    vae, epoch = load_vae(args.vae_checkpoint, device, args.c_z)

    if is_ddp():
        vae = DDP(vae, device_ids=[device.index])

    if is_main():
        os.makedirs(args.latent_root, exist_ok=True)

    vae.eval()

    count_vals = 0 
    sum_vals = 0 
    sum_sq = 0

    split_dir = SPLIT_DIRS[args.split]                                                             #   video_train / video_validation / video_test

    for video_subfolder, video_name, frames in tqdm(loader, leave=False,
                                                    disable=not is_main()):                        #   B     × 128 x 3   × 160 × 240
        frames = frames.to(device)                                                                 #   B     × 128 x 3   × 160 × 240
        B, num_frames, num_channels, H, W = frames.shape
        frames = frames.reshape(B * num_frames // 4, 4, num_channels, H, W)                        # 32B     x 4   x 3   x 160 x 240
        frames = frames.permute(0, 2, 1, 3, 4)                                                     # 32B     x 3   x 4   x 160 x 240
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, 
                            enabled=use_bf16):  
            
            with torch.no_grad():
                z, mu, log_var = vae.encode(frames)                                                # 32B     x 32  x 1   x 40  x 60
                z              = z.squeeze(2)                                                      # 32B     x 32        x 40  x 60

                zCh, zH, zW = z.shape[-3], z.shape[-2], z.shape[-1]
                z = z.reshape(B, num_frames // 4, zCh, zH, zW)                                     #   Bx32  x 32        x 40  x 60
                z = z.permute(0, 2, 1, 3, 4)                                                       #   B     x 32 x 32   x 40  x 60

                count_vals += z.numel()
                sum_vals += z.to(torch.float64).sum()
                sum_sq += z.to(torch.float64).pow(2).sum()
                
                for k in range(B):
                    out_dir = os.path.join(args.latent_root, split_dir, video_subfolder[k])
                    os.makedirs(out_dir, exist_ok=True)
                    torch.save(z[k].cpu().clone(), os.path.join(out_dir, f"{video_name[k]}.pt"))  #    1     x 32 x 32   x 40  x 60

    if args.split == "train":
        latent_mean   = (sum_vals / count_vals).reshape(1, 1, 1, 1, 1)                            #   1     x  1 x  1   x  1  x  1
        latent_var    = (sum_sq / count_vals - latent_mean**2)                                    #   1     x  1 x  1   x  1  x  1
        latent_std    = latent_var.sqrt().reshape(1, 1, 1, 1, 1)                                  #   1     x  1 x  1   x  1  x  1                                                              #   1     x  1 x  1   x  1  x  1

        os.makedirs(os.path.join(args.latent_root, "video_train", "stats"), exist_ok=True)
        torch.save(latent_mean.cpu(), f"{args.latent_root}/video_train/stats/latent_mean.pt")
        torch.save(latent_std.cpu(),  f"{args.latent_root}/video_train/stats/latent_std.pt")

def main():
    args = get_args()
    ddp_device = init_ddp()
    device = ddp_device if ddp_device is not None else args.device

    generate_latent(args, device)

    if is_ddp():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
