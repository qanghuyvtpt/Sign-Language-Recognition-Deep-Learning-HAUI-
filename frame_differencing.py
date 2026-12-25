"""Frame differencing and visualization utilities."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch


def frame_differencing(frames):
    """Return absolute differences for a tensor shaped [T, C, H, W]."""
    if frames.ndim != 4 or frames.shape[0] < 2:
        raise ValueError("frames must have shape [T, C, H, W] with T >= 2")
    return torch.abs(frames[1:] - frames[:-1])


def visualize_frame_differencing(video_path, threshold=25, max_samples=5):
    """Display sampled adjacent frames, their difference, and threshold mask."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot read video: {video_path}")

    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()

    if len(frames) < 2:
        raise ValueError("Video must contain at least two frames")

    count = min(max_samples, len(frames) - 1)
    indices = np.linspace(0, len(frames) - 2, count, dtype=int)
    fig, axes = plt.subplots(count, 4, figsize=(16, 4 * count), squeeze=False)
    for row, idx in enumerate(indices):
        first, second = frames[idx], frames[idx + 1]
        diff = cv2.absdiff(second, first)
        _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        for col, (image, title) in enumerate(zip(
            (first, second, diff, mask),
            (f"Frame {idx}", f"Frame {idx + 1}", "Frame Differencing", "Motion Threshold"),
        )):
            axes[row, col].imshow(image, cmap="gray")
            axes[row, col].set_title(title)
            axes[row, col].axis("off")
    plt.tight_layout()
    plt.show()
