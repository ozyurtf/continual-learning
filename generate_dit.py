import os
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from dataset import LatentDataset, SPLIT_DIRS
from utils import load_dit, load_vae, save_video, save_artifact
from config import get_args


def is_ddp() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def is_main() -> bool:
    if is_ddp(): 
        rank = dist.get_rank()
        return rank == 0
    else: 
        return True
    

def init_ddp():
    """Initialize the process group if running under torchrun; return its device or None."""
    if int(os.environ.get("RANK", -1)) == -1:
        return None
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


def generate_future(args, device):
    use_bf16 = args.precision == "bf16" and device.type == "cuda"

    if is_main():
        print(f"[DiT] device={device}  "
              f"precision={'bf16' if use_bf16 else 'fp32'}  ")
            
    dataset = LatentDataset(
        latent_root        = args.latent_root, 
        split              = args.split,
        num_future_latents = args.num_future_latents, 
        num_past_latents   = args.num_past_latents, 
        video_folders      = args.video_folders,
        max_videos         = args.max_videos,
        random_start       = args.dit_random_start,
    )

    sampler = DistributedSampler(dataset, shuffle=True) if is_ddp() else None

    loader = DataLoader(
        dataset     = dataset,
        batch_size  = args.batch_size,
        shuffle     = False,
        sampler     = sampler,
        num_workers = args.num_workers,
        pin_memory  = (device.type == "cuda"),
    )

    if args.vae_checkpoint is None:
        raise ValueError("generate_dit.py needs --vae_checkpoint (path to the trained VAE checkpoint)")

    if args.dit_checkpoint is None:
        raise ValueError("generate_dit.py needs --dit_checkpoint (path to the trained DiT checkpoint)")

    dit, _ = load_dit(path               = args.dit_checkpoint, 
                      num_blocks         = args.dit_num_blocks, 
                      use_ema            = args.dit_use_ema,
                      latent_root        = args.latent_root, 
                      num_future_latents = args.num_future_latents, 
                      num_past_latents   = args.num_past_latents, 
                      device             = device)

    vae, _ = load_vae(path               = args.vae_checkpoint, 
                      device             = device)    

    dit.eval()
    vae.eval()

    split_dir      = SPLIT_DIRS[args.split]                                                             #   video_train / video_validation / video_test
    tag            = "ema" if args.dit_use_ema else "model"
    dit_checkpoint = args.dit_checkpoint.split("/")[-1].replace(".pt", "")
    pred_root      = f"pred_{dit_checkpoint}_{tag}_P{args.num_past_latents}_F{args.num_future_latents}"

    for video_groups, video_files, z_clean_past, z_clean_future, starts in tqdm(loader, leave = False, disable = not is_main()):
        z_clean_past = z_clean_past.to(device)
        
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):    
            pred_future_frames = dit.generate_from_latents(z_clean_past = z_clean_past, vae = vae).to("cpu")        

        B = z_clean_past.shape[0]

        for k in range(B): 
            video_group       = video_groups[k]
            video_file        = video_files[k]
            start             = int(starts[k]) * 4
            pred_future_frame = pred_future_frames[k].to(torch.float32)
            
            video_folder = f"{video_file.replace(".pt", "")}_S{start}"
            video_number = video_file.replace(".pt", "").split("_")[-1]

            main_path = f"{pred_root}/{split_dir}/{video_group}/{video_folder}"        
            info = {
                "start": start,
                "num_past_latents": args.num_past_latents,
                "num_future_latents": args.num_future_latents
            }        
            
            save_video(frames = pred_future_frame, path = main_path + f"/pred_{video_number}.mp4")
            save_artifact(data = info, path = main_path + "/info.json")

def main():
    args       = get_args()
    ddp_device = init_ddp()
    device     = ddp_device if ddp_device is not None else args.device

    generate_future(args, device)

    if is_ddp():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
