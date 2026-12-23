from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import os
from pathlib import Path
import av
import numpy as np


TARGET_FRAMES = 20
TARGET_FPS = 30


def resample_video_uniform(video_path_str: str, target_frames: int = TARGET_FRAMES) -> tuple[str, str]:
    """Uniformly sample target_frames from a video and atomically replace it."""
    video_path = Path(video_path_str)
    tmp_path = video_path.with_name(f"{video_path.stem}.tmp_{os.getpid()}.mp4")
    time_base = Fraction(1, TARGET_FPS)

    try:
        with av.open(str(video_path)) as in_container:
            in_stream = in_container.streams.video[0]
            if in_stream.frames == target_frames:
                return ("skipped", video_path_str)

            frames = [frame for frame in in_container.decode(in_stream)]

        total_frames = len(frames)
        if total_frames == 0:
            return ("error: empty video", video_path_str)
        if total_frames == target_frames:
            return ("skipped", video_path_str)

        indices = np.linspace(0, total_frames - 1, target_frames).round().astype(int)
        width = frames[0].width
        height = frames[0].height

        with av.open(str(tmp_path), mode="w") as out_container:
            out_stream = out_container.add_stream("libx264", rate=Fraction(TARGET_FPS, 1))
            out_stream.width = width
            out_stream.height = height
            out_stream.pix_fmt = "yuv420p"
            out_stream.options = {"preset": "ultrafast", "crf": "18", "threads": "2"}

            for step_idx, frame_idx in enumerate(indices):
                frame = frames[int(frame_idx)]
                if frame.format.name != "yuv420p":
                    frame = frame.reformat(format="yuv420p")
                frame.pts = step_idx
                frame.time_base = time_base
                for packet in out_stream.encode(frame):
                    out_container.mux(packet)

            for packet in out_stream.encode():
                out_container.mux(packet)

        os.replace(tmp_path, video_path)
        return ("ok", video_path_str)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return (f"error: {exc}", video_path_str)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dataset_split_dir = base_dir / "dataset_split"
    if not dataset_split_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {dataset_split_dir}")

    video_files = sorted(
        str(p) for p in dataset_split_dir.rglob("*.mp4") if ".tmp_" not in p.name
    )
    total = len(video_files)
    workers = min(8, os.cpu_count() or 4)
    print(f"Processing {total} videos to {TARGET_FRAMES} frames using {workers} workers...", flush=True)

    counts = {"ok": 0, "skipped": 0, "error": 0}
    errors: list[tuple[str, str]] = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(resample_video_uniform, vf, TARGET_FRAMES) for vf in video_files]
        for idx, future in enumerate(as_completed(futures), start=1):
            status, path = future.result()
            if status == "ok":
                counts["ok"] += 1
            elif status == "skipped":
                counts["skipped"] += 1
            else:
                counts["error"] += 1
                errors.append((path, status))

            if idx % 400 == 0 or idx == total:
                print(
                    f"Progress: {idx}/{total} | ok={counts['ok']} skipped={counts['skipped']} error={counts['error']}",
                    flush=True,
                )

    if errors:
        print("Sample errors:", errors[:10])
    print("Done.")


if __name__ == "__main__":
    main()
