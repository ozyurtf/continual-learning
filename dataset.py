import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.io as tv_io
import torchvision.transforms.functional as TF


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


def load_frames(mp4_path: str, img_h: int, img_w: int) -> torch.Tensor:
    """
    Decode all frames from an MP4 and return (T, 3, H, W) float32 in [0, 1].
    Falls back to cv2 if torchvision cannot read the file.
    """
    try:
        frames, _, _ = tv_io.read_video(mp4_path, pts_unit="sec", output_format="TCHW")
        frames = frames.float() / 255.0
    except Exception:
        import cv2
        cap = cv2.VideoCapture(mp4_path)
        buf = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.resize(frame_rgb, (img_w, img_h), interpolation=cv2.INTER_AREA)
            buf.append(frame_rgb)
        cap.release()
        arr = np.stack(buf, axis=0).astype(np.float32) / 255.0  # (T, img_h, img_w, 3)
        frames = torch.from_numpy(arr).permute(0, 3, 1, 2)       # (T, 3, img_h, img_w)

    T, C, H, W = frames.shape
    if H != img_h or W != img_w:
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

    def __getitem__(self, idx: int) -> torch.Tensor:
        frames = load_frames(self.mp4_paths[idx], self.img_h, self.img_w)
        T_full = frames.shape[0]

        T = min(self.seq_len, T_full)
        if self.random_start and T_full > T:
            start = random.randint(0, T_full - T)
        else:
            start = 0
        return frames[start:start + T]  # (T, 3, H, W)
