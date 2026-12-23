from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import hashlib
import os
import re
from pathlib import Path
import av
import cv2
import numpy as np


TARGET_FRAMES = 20
TARGET_FPS = 30
AUG_PATTERN = re.compile(r"_aug[123]$")


def _is_valid_target_video(path: Path, target_frames: int = TARGET_FRAMES) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with av.open(str(path)) as container:
            return container.streams.video[0].frames == target_frames
    except Exception:
        return False


def _make_seed(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _sample_signed(rng: np.random.Generator, low: float, high: float, sign: float | None = None) -> float:
    mag = float(rng.uniform(low, high))
    if sign is None:
        sign = 1.0 if rng.random() < 0.5 else -1.0
    return mag if sign >= 0 else -mag


def _encode_variant_yuv420p(
    raw_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    dest_path: Path,
    w: int,
    h: int,
    angle: float,
    scale: float,
    shear_x: float,
    tx: float,
    ty: float,
    alpha: float,
    beta: float,
    sat: float,
    indices: np.ndarray,
    apply_blur: bool,
) -> None:
    cv2.setNumThreads(1)
    hw, hh = w // 2, h // 2
    tb = Fraction(1, TARGET_FPS)

    m_y = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    m_uv = cv2.getRotationMatrix2D((hw / 2.0, hh / 2.0), angle, scale)
    if shear_x != 0.0:
        m_y[0, 1] += shear_x
        m_uv[0, 1] += shear_x
    m_y[0, 2] += tx
    m_y[1, 2] += ty
    m_uv[0, 2] += tx / 2.0
    m_uv[1, 2] += ty / 2.0

    lut_y = np.clip(alpha * np.arange(256, dtype=np.float32) + beta, 0, 255).astype(np.uint8)
    lut_uv = np.clip(128.0 + sat * (np.arange(256, dtype=np.float32) - 128.0), 0, 255).astype(np.uint8)

    tmp_path = dest_path.with_name(f"{dest_path.stem}.tmp_{os.getpid()}.mp4")
    try:
        with av.open(str(tmp_path), mode="w") as out_c:
            out_s = out_c.add_stream("libx264", rate=Fraction(TARGET_FPS, 1))
            out_s.width = w
            out_s.height = h
            out_s.pix_fmt = "yuv420p"
            out_s.options = {"preset": "ultrafast", "crf": "20", "threads": "1"}

            vf = av.VideoFrame(w, h, "yuv420p")
            buf_y = np.frombuffer(vf.planes[0], dtype=np.uint8).reshape(h, vf.planes[0].line_size)
            buf_u = np.frombuffer(vf.planes[1], dtype=np.uint8).reshape(hh, vf.planes[1].line_size)
            buf_v = np.frombuffer(vf.planes[2], dtype=np.uint8).reshape(hh, vf.planes[2].line_size)

            for step_idx, frame_idx in enumerate(indices):
                y, u, v = raw_frames[int(frame_idx)]
                wy = cv2.warpAffine(
                    y, m_y, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                )
                wu = cv2.warpAffine(
                    u, m_uv, (hw, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                )
                wv = cv2.warpAffine(
                    v, m_uv, (hw, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                )
                if apply_blur:
                    wy = cv2.GaussianBlur(wy, (3, 3), 0)

                cv2.LUT(wy, lut_y, dst=buf_y[:, :w])
                cv2.LUT(wu, lut_uv, dst=buf_u[:, :hw])
                cv2.LUT(wv, lut_uv, dst=buf_v[:, :hw])

                vf.pts = step_idx
                vf.time_base = tb
                for pkt in out_s.encode(vf):
                    out_c.mux(pkt)

            for pkt in out_s.encode():
                out_c.mux(pkt)

        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def augment_single_video(video_path_str: str) -> tuple[str, int, str]:
    """Create 3 offline augmented TARGET_FRAMES variants (_aug1, _aug2, _aug3) for one train video."""
    cv2.setNumThreads(1)
    src_path = Path(video_path_str)
    targets = [src_path.with_name(f"{src_path.stem}_aug{k}.mp4") for k in (1, 2, 3)]

    if all(_is_valid_target_video(t, TARGET_FRAMES) for t in targets):
        return ("skipped", 0, video_path_str)

    try:
        raw_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        with av.open(str(src_path)) as in_c:
            in_s = in_c.streams.video[0]
            for fr in in_c.decode(in_s):
                if fr.format.name != "yuv420p":
                    fr = fr.reformat(format="yuv420p")
                h, w = fr.height, fr.width
                y = (
                    np.frombuffer(fr.planes[0], dtype=np.uint8)
                    .reshape(h, fr.planes[0].line_size)[:, :w]
                    .copy()
                )
                u = (
                    np.frombuffer(fr.planes[1], dtype=np.uint8)
                    .reshape(h // 2, fr.planes[1].line_size)[:, : w // 2]
                    .copy()
                )
                v = (
                    np.frombuffer(fr.planes[2], dtype=np.uint8)
                    .reshape(h // 2, fr.planes[2].line_size)[:, : w // 2]
                    .copy()
                )
                raw_frames.append((y, u, v))

        n = len(raw_frames)
        if n == 0:
            return ("error: empty video", 0, video_path_str)
        h, w = raw_frames[0][0].shape

        rng = np.random.default_rng(_make_seed(f"{src_path.parent.name}/{src_path.name}"))

        # Variant 1: Spatial zoom/shift + mild rotation + subtle luma tweak
        rot1 = _sample_signed(rng, 2.5, 5.5)
        scale1 = float(rng.uniform(1.04, 1.11))
        tx1 = float(rng.uniform(-90.0, 90.0))
        ty1 = float(rng.uniform(-30.0, 12.0))
        alpha1 = float(rng.uniform(0.95, 1.06))
        beta1 = float(rng.uniform(-10.0, 10.0))
        sat1 = float(rng.uniform(0.96, 1.05))
        idx1 = np.linspace(0, n - 1, TARGET_FRAMES).round().astype(int)

        # Variant 2: Lighting/contrast/saturation + optional light blur + temporal speed/boundary jitter
        rot2 = _sample_signed(rng, 0.8, 2.5)
        scale2 = float(rng.uniform(1.02, 1.07))
        tx2 = float(rng.uniform(-55.0, 55.0))
        ty2 = float(rng.uniform(-20.0, 10.0))
        alpha2 = 1.0 + _sample_signed(rng, 0.08, 0.18)
        beta2 = _sample_signed(rng, 8.0, 22.0)
        sat2 = 1.0 + _sample_signed(rng, 0.05, 0.14)
        blur2 = bool(rng.random() < 0.45)
        max_trim2 = 2 if n >= 40 else 1
        trim_start2 = int(rng.integers(0, max_trim2 + 1))
        trim_end2 = int(rng.integers(0, max_trim2 + 1))
        gamma_dir2 = 1.0 if rng.random() < 0.5 else -1.0
        gamma2 = float(rng.uniform(1.09, 1.22)) if gamma_dir2 > 0 else float(rng.uniform(0.82, 0.92))
        span2 = max(1, (n - 1 - trim_end2) - trim_start2)
        idx2 = np.clip(
            trim_start2 + np.round((np.linspace(0.0, 1.0, TARGET_FRAMES) ** gamma2) * span2).astype(int),
            0,
            n - 1,
        )

        # Variant 3: Opposite rotation + mild shear + scale/shift + lighting + opposite temporal warp
        rot3 = _sample_signed(rng, 2.8, 5.8, sign=-rot1)
        shear3 = _sample_signed(rng, 0.015, 0.035)
        scale3 = float(rng.uniform(1.05, 1.12))
        tx3 = float(rng.uniform(-80.0, 80.0))
        ty3 = float(rng.uniform(-28.0, 10.0))
        alpha3 = 1.0 + _sample_signed(rng, 0.06, 0.15, sign=-(alpha2 - 1.0))
        beta3 = _sample_signed(rng, 6.0, 18.0, sign=-beta2)
        sat3 = float(rng.uniform(0.90, 1.12))
        gamma3 = float(rng.uniform(0.82, 0.92)) if gamma_dir2 > 0 else float(rng.uniform(1.09, 1.22))
        trim_start3 = int(rng.integers(0, 2))
        trim_end3 = int(rng.integers(0, 2))
        span3 = max(1, (n - 1 - trim_end3) - trim_start3)
        idx3 = np.clip(
            trim_start3 + np.round((np.linspace(0.0, 1.0, TARGET_FRAMES) ** gamma3) * span3).astype(int),
            0,
            n - 1,
        )

        specs = [
            (targets[0], rot1, scale1, 0.0, tx1, ty1, alpha1, beta1, sat1, idx1, False),
            (targets[1], rot2, scale2, 0.0, tx2, ty2, alpha2, beta2, sat2, idx2, blur2),
            (targets[2], rot3, scale3, shear3, tx3, ty3, alpha3, beta3, sat3, idx3, False),
        ]

        created = 0
        for dest, ang, sc, sh, tx, ty, al, be, sa, idx_arr, bl in specs:
            if _is_valid_target_video(dest, TARGET_FRAMES):
                continue
            _encode_variant_yuv420p(
                raw_frames, dest, w, h, ang, sc, sh, tx, ty, al, be, sa, idx_arr, bl
            )
            created += 1

        return ("ok", created, video_path_str)
    except Exception as exc:
        return (f"error: {exc}", 0, video_path_str)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    train_dir = base_dir / "dataset_split" / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    originals = sorted(
        str(p)
        for p in train_dir.rglob("*.mp4")
        if not AUG_PATTERN.search(p.stem) and ".tmp_" not in p.name
    )
    total = len(originals)
    workers = min(10, os.cpu_count() or 4)
    print(
        f"Augmenting {total} original train videos (4x -> +3 variants each = {total * 3} new videos) using {workers} workers...",
        flush=True,
    )

    stats = {"ok": 0, "skipped": 0, "error": 0, "created_files": 0}
    errors: list[tuple[str, str]] = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(augment_single_video, vf) for vf in originals]
        for idx, future in enumerate(as_completed(futures), start=1):
            status, created, path = future.result()
            stats["created_files"] += created
            if status == "ok":
                stats["ok"] += 1
            elif status == "skipped":
                stats["skipped"] += 1
            else:
                stats["error"] += 1
                errors.append((path, status))

            if idx % 320 == 0 or idx == total:
                print(
                    f"Progress: {idx}/{total} originals | created={stats['created_files']} skipped={stats['skipped']} error={stats['error']}",
                    flush=True,
                )

    if errors:
        print("Sample errors:", errors[:10])
    print("Done.")


if __name__ == "__main__":
    main()
