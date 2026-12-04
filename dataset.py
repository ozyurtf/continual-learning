import os
import glob
import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchcodec.decoders import VideoDecoder


SPLIT_DIRS = {
    "train": "video_train",
    "val":   "video_validation",
    "test":  "video_test",
}


def find_mp4s(data_root: str, split: str,
              video_folders=None, max_videos: int = None) -> list[str]:
    """Return sorted list of MP4 paths for the given split, optionally capped."""
    base = os.path.join(data_root, SPLIT_DIRS[split])
    if video_folders is not None:
        dirs = [os.path.join(base, f) for f in video_folders]
    else:
        dirs = sorted(glob.glob(os.path.join(base, "*")))
    paths = []
    for d in dirs:
        paths.extend(sorted(glob.glob(os.path.join(d, "*.mp4"))))
    if max_videos is not None:
        paths = paths[:max_videos]
    return paths


def load_clip(mp4_path: str, seq_len: int, img_h: int, img_w: int,
              random_start: bool = True) -> torch.Tensor:
    """
    Decode only seq_len consecutive frames from an MP4 and return them as
    (T, 3, img_h, img_w) float32 in [0, 1].

    How it works:
        1. VideoDecoder opens the file and reads its header. Nothing is decoded yet.
        2. A start frame is picked (random if random_start, else 0).
        3. get_frames_in_range jumps to the keyframe before `start`, decodes
           forward to `start`, and returns frames start .. start + T - 1.
           Frames after the clip are never decoded.
        4. Only these T frames are resized.

    seek_mode="approximate": the position of a frame is computed from the frame
    rate in the header (frame 40 at 25 fps -> 1.6 s) instead of scanning the
    whole file to build an exact table of frame positions. Exact for
    constant-frame-rate videos such as CLEVRER.

    random_start: a random start in [0, T_full - T] gives a different clip of
    the video each epoch, so over training every part of each video is seen.
    With start = 0 the model would only ever see the first T frames.
    """
    decoder = VideoDecoder(mp4_path, seek_mode="approximate", dimension_order="NCHW")
    T_full = len(decoder)

    T = min(seq_len, T_full)
    if random_start and T_full > T:
        start = random.randint(0, T_full - T)
    else:
        start = 0

    # (T, 3, H, W) uint8 in [0, 255]
    frames = decoder.get_frames_in_range(start, start + T).data
    frames = frames.float() / 255.0

    if frames.shape[-2] != img_h or frames.shape[-1] != img_w:
        frames = TF.resize(frames, [img_h, img_w], antialias=True)

    return frames


class VideoDataset(Dataset):
    """
    Loads CLEVRER video clips.

    Each item is a (seq_len, 3, H, W) clip in [0, 1]. Use seq_len=1 for
    single-frame VAE training.

    Parameters
    ----------
    data_root     : project root directory
    split         : 'train' | 'val' | 'test'
    seq_len       : number of frames per sample (T)
    img_h, img_w  : resize target
    video_folders : list of subfolder names to restrict to (None = all)
    max_videos    : cap on number of videos
    random_start  : if True, pick a random start frame; else start from 0
    """

    def __init__(self, data_root: str, split: str, seq_len: int = 1,
                 img_h: int = 320, img_w: int = 480,
                 video_folders=None, max_videos: int = None,
                 random_start: bool = True):
        super().__init__()
        self.data_root = data_root
        self.split = split

        self.seq_len = seq_len
        self.img_h = img_h
        self.img_w = img_w
        self.random_start = random_start

        self.mp4_paths = find_mp4s(data_root, split, video_folders, max_videos)
        if not self.mp4_paths:
            raise FileNotFoundError(
                f"No MP4 files found for split '{split}' "
                f"(video_folders={video_folders}) under {data_root}"
            )

    def __len__(self) -> int:
        return len(self.mp4_paths)

    def __getitem__(self, idx: int) -> tuple[str, str, torch.Tensor]:
        clip = load_clip(self.mp4_paths[idx], 
                         self.seq_len, 
                         self.img_h, 
                         self.img_w, 
                         random_start=self.random_start)
        
        path = self.mp4_paths[idx]
        video_subfolder = os.path.basename(os.path.dirname(path))      
        video_name      = os.path.splitext(os.path.basename(path))[0]
        return video_subfolder, video_name, clip
