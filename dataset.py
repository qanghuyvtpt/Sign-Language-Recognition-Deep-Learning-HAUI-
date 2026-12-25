"""Video discovery and loading for the sign-language dataset."""

import os

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import NUM_FRAMES
from frame_differencing import frame_differencing

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv")


def create_df_from_path(path):
    """Build a DataFrame with video paths and parent-directory labels."""
    data = []
    for root, _, files in os.walk(path):
        for filename in files:
            if filename.lower().endswith(VIDEO_EXTENSIONS):
                data.append({
                    "file_path": os.path.join(root, filename),
                    "class_name": os.path.basename(root),
                })
    return pd.DataFrame(data, columns=("file_path", "class_name"))


class VideoDataset(Dataset):
    def __init__(self, df, classes=None, num_frames=NUM_FRAMES):
        self.df = df.reset_index(drop=True)
        self.classes = list(classes) if classes is not None else sorted(
            self.df["class_name"].unique()
        )
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        unknown = set(self.df["class_name"]) - set(self.class_to_idx)
        if unknown:
            raise ValueError(f"Unknown class names: {sorted(unknown)}")
        self.num_frames = num_frames
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.RandomRotation(degrees=10),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_path = row["file_path"]
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot read video: {video_path}")

        frames = []
        try:
            while len(frames) < self.num_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frames.append(self.transform(gray))
        finally:
            cap.release()

        if len(frames) != self.num_frames:
            raise ValueError(
                f"Video {video_path} has {len(frames)} readable frames; "
                f"expected {self.num_frames}"
            )

        frames = torch.stack(frames, dim=0)
        return frame_differencing(frames), self.class_to_idx[row["class_name"]]
