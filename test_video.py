"""Run sign-language classification on one video using the trained best checkpoint."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms

from config import (
    DROPOUT,
    HIDDEN_SIZE,
    MODEL_PATH,
    NUM_CLASSES,
    NUM_FRAMES,
    NUM_LAYERS,
    TRAIN_PATH,
)
from frame_differencing import frame_differencing
from model import CNNLSTM


def load_class_names(train_path: Path = TRAIN_PATH) -> list[str]:
    """Return class names in the same sorted order used by VideoDataset."""
    if not train_path.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {train_path}")

    classes = sorted(path.name for path in train_path.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"Không tìm thấy thư mục nhãn nào trong: {train_path}")
    if len(classes) != NUM_CLASSES:
        raise ValueError(
            f"Tìm thấy {len(classes)} nhãn trong {train_path}, nhưng config.py đặt "
            f"NUM_CLASSES={NUM_CLASSES}. Thứ tự và số nhãn phải giống lúc huấn luyện."
        )
    return classes


def preprocess_video(video_path: Path) -> torch.Tensor:
    """Read the first NUM_FRAMES frames and return [1, T-1, 1, 224, 224]."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {video_path}")

    reported_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if reported_frames > NUM_FRAMES:
        sample_indices = set(
            np.linspace(0, reported_frames - 1, NUM_FRAMES).round().astype(int).tolist()
        )
    else:
        sample_indices = set(range(NUM_FRAMES))

    frames = []
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index in sample_indices:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frames.append(transform(gray))
            frame_index += 1
    finally:
        cap.release()

    if len(frames) != NUM_FRAMES:
        raise ValueError(
            f"Chỉ lấy được {len(frames)} khung hình; cần đủ {NUM_FRAMES}. "
            "Kiểm tra lại video hoặc thông tin số frame của video."
        )

    video = torch.stack(frames, dim=0)
    return frame_differencing(video).unsqueeze(0)


def display_video(video_path: Path) -> None:
    """Play the input video until it ends or the user presses q."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    delay_ms = max(1, round(1000 / fps)) if fps > 0 else 33
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Video input - nhan q de phan loai", frame)
            if cv2.waitKey(delay_ms) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def classify_video(video_path: Path, model_path: Path = MODEL_PATH) -> tuple[str, float, list[tuple[str, float]]]:
    """Classify one video and return the best label, confidence, and top five."""
    classes = load_class_names()
    checkpoint = model_path / "best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNLSTM(
        NUM_CLASSES,
        HIDDEN_SIZE,
        NUM_LAYERS,
        DROPOUT,
        pretrained=False,
    ).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    video = preprocess_video(video_path).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(video)[0], dim=0)

    count = min(5, len(classes))
    scores, indices = torch.topk(probabilities, k=count)
    ranked = [(classes[i], float(score)) for score, i in zip(scores.cpu(), indices.cpu())]
    return ranked[0][0], ranked[0][1], ranked


def main() -> None:
    # Đổi đường dẫn này thành video bạn muốn phân loại.
    video_path = Path(r"C:\Users\Admin\Desktop\PythonProject\Deeplearning\dataset\test\Photo\032_004_003.mp4")

    try:
        display_video(video_path)
        label, confidence, ranked = classify_video(video_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Lỗi: {exc}") from exc

    # print(f"Thiết bị: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"Video: {video_path}")
    print(f"Class: {label} (độ tin cậy: {confidence:.2%})")
    print("Top dự đoán:")
    for name, score in ranked:
        print(f"  {name}: {score:.2%}")


if __name__ == "__main__":
    main()
