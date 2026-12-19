from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_DIR = REPO_ROOT / "CLI"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))
_existing_pp = os.environ.get("PYTHONPATH", "")
if str(CLI_DIR) not in _existing_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{CLI_DIR}{os.pathsep}{_existing_pp}" if _existing_pp else str(CLI_DIR)

from videocr.models import PredictedFrames  # noqa: E402
from videocr.peak_filter import (  # noqa: E402
    compute_mask_and_score,
    extract_luma_roi,
    extract_peak_events,
)
from videocr.video import Video  # noqa: E402


def _draw_text(
    frame: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int] = (40, 305),
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 1.0,
    thickness: int = 2,
) -> None:
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _encode_bgr_frames(
    out_path: Path,
    frames: list[NDArray[np.uint8]],
    fps: int = 60,
    pix_fmt: str = "yuv420p",
    enable_bframes: bool = True,
) -> Path:
    h, w = frames[0].shape[:2]
    codec_name = "libx264"
    with av.open(str(out_path), mode="w") as container:
        stream: Any = container.add_stream(codec_name, rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = pix_fmt
        opts: dict[str, str] = {"crf": "18", "preset": "ultrafast"}
        if enable_bframes:
            opts["x264-params"] = "bframes=3:keyint=60"
        stream.options = opts

        for idx, bgr in enumerate(frames):
            vframe = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            vframe.pts = idx
            for packet in stream.encode(vframe):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return out_path


def _build_main_synthetic_video(tmp_path: Path) -> Path:
    """Create a 10s 60fps test video with typewriter, fade-in/out, blank gaps, and instant switch."""
    fps = 60
    total_frames = 10 * fps
    w, h = 640, 360
    frames: list[NDArray[np.uint8]] = []

    typewriter_text = "HELLO WORLD PEAK"
    fade_text = "FADE SUBTITLE"
    switch_a = "FIRST LINE AAAA"
    switch_b = "SECOND LINE BBBB"

    for i in range(total_frames):
        t = i / float(fps)
        img = np.full((h, w, 3), 18, dtype=np.uint8)

        # Event 1: 0.6s -> 2.4s (typewriter 0.6..1.6s, hold 1.6..2.4s)
        if 0.6 <= t < 2.4:
            if t < 1.6:
                n_chars = max(1, int(((t - 0.6) / 1.0) * len(typewriter_text)) + 1)
                partial = typewriter_text[: min(len(typewriter_text), n_chars)]
            else:
                partial = typewriter_text
            _draw_text(img, partial, origin=(50, 305), color=(250, 250, 250))

        # Event 2: 3.2s -> 5.0s (fade-in 3.2..3.5s, hold 3.5..4.5s, fade-out 4.5..5.0s)
        elif 3.2 <= t < 5.0:
            if t < 3.5:
                alpha = (t - 3.2) / 0.3
            elif t < 4.5:
                alpha = 1.0
            else:
                alpha = max(0.0, 1.0 - (t - 4.5) / 0.5)
            val = int(round(18 + alpha * (250 - 18)))
            _draw_text(img, fade_text, origin=(100, 305), color=(val, val, val))

        # Event 3: 5.6s -> 7.0s (instant switch part A)
        elif 5.6 <= t < 7.0:
            _draw_text(img, switch_a, origin=(60, 305), color=(250, 250, 250))

        # Event 4: 7.0s -> 8.6s (instant switch part B, 0ms gap)
        elif 7.0 <= t < 8.6:
            _draw_text(img, switch_b, origin=(50, 305), color=(250, 250, 250))

        frames.append(img)

    return _encode_bgr_frames(tmp_path / "synthetic_10s_60fps.mp4", frames, fps=fps, enable_bframes=True)


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_dir = tmp_path_factory.mktemp("peak_filter_videos")
    return _build_main_synthetic_video(tmp_dir)


def test_single_process_typewriter_fade_and_instant_switch(synthetic_video: Path) -> None:
    roi = (0, 240, 640, 340)
    events, total_frames = extract_peak_events(
        video_path=str(synthetic_video),
        zones_coded=[roi],
        vid_w=640,
        start_ms=0.0,
        end_ms=None,
        duration_ms=10_000.0,
        bright_thresh=195,
        invert=False,
        use_tophat=False,
        min_dur_ms=150.0,
        workers=1,
        skip_nonref=False,
    )

    assert total_frames == 600
    assert len(events) == 4

    # Check Event 1 (Typewriter): peak captured at full text (>= 1.5s), full span ~600..2400ms
    e1, e2, e3, e4 = events
    assert abs(e1.start_ms - 600.0) <= 100.0
    assert abs(e1.end_ms - 2400.0) <= 100.0
    assert e1.peak_ms >= 1450.0
    assert e1.peak_pixels >= 1200

    # Check Event 2 (Fade-in/out): only 1 event (no fade-out duplicate), full peak during hold
    assert 3150.0 <= e2.start_ms <= 3600.0
    assert 4450.0 <= e2.end_ms <= 5050.0
    assert 3450.0 <= e2.peak_ms <= 4550.0

    # Check Event 3 & Event 4 (Instant switch at 7.0s with 0ms gap)
    assert abs(e3.start_ms - 5600.0) <= 100.0
    assert abs(e3.end_ms - 7000.0) <= 100.0
    assert abs(e4.start_ms - 7000.0) <= 100.0
    assert abs(e4.end_ms - 8600.0) <= 100.0


def test_skip_nonref_preserves_all_events(synthetic_video: Path) -> None:
    roi = (0, 240, 640, 340)
    events, total_frames = extract_peak_events(
        video_path=str(synthetic_video),
        zones_coded=[roi],
        vid_w=640,
        start_ms=0.0,
        end_ms=None,
        duration_ms=10_000.0,
        bright_thresh=195,
        invert=False,
        use_tophat=False,
        min_dur_ms=150.0,
        workers=1,
        skip_nonref=True,
    )

    # B-frames skipped -> noticeably fewer frames decoded than 600, yet all 4 events intact
    assert total_frames < 500
    assert len(events) == 4
    assert abs(events[0].start_ms - 600.0) <= 150.0
    assert abs(events[0].end_ms - 2400.0) <= 150.0
    assert abs(events[2].end_ms - 7000.0) <= 150.0
    assert abs(events[3].start_ms - 7000.0) <= 150.0
    assert abs(events[3].end_ms - 8600.0) <= 150.0


def test_multiprocess_chunking_and_overlap_dedup(synthetic_video: Path) -> None:
    roi = (0, 240, 640, 340)
    # Force chunk cuts at 3.0s and 6.0s with 2.0s overlap (cuts across Event 2 and Event 3/4)
    events, _ = extract_peak_events(
        video_path=str(synthetic_video),
        zones_coded=[roi],
        vid_w=640,
        start_ms=0.0,
        end_ms=None,
        duration_ms=10_000.0,
        bright_thresh=195,
        invert=False,
        use_tophat=False,
        min_dur_ms=150.0,
        workers=2,
        skip_nonref=True,
        chunk_duration_sec=3.0,
        overlap_sec=2.0,
    )

    assert len(events) == 4
    assert abs(events[0].start_ms - 600.0) <= 150.0
    assert abs(events[0].end_ms - 2400.0) <= 150.0
    assert 3150.0 <= events[1].start_ms <= 3600.0
    assert abs(events[2].start_ms - 5600.0) <= 150.0
    assert abs(events[2].end_ms - 7000.0) <= 150.0
    assert abs(events[3].start_ms - 7000.0) <= 150.0
    assert abs(events[3].end_ms - 8600.0) <= 150.0


def test_time_range_clipping(synthetic_video: Path) -> None:
    roi = (0, 240, 640, 340)
    events, _ = extract_peak_events(
        video_path=str(synthetic_video),
        zones_coded=[roi],
        vid_w=640,
        start_ms=3000.0,
        end_ms=7500.0,
        duration_ms=10_000.0,
        bright_thresh=195,
        workers=1,
        skip_nonref=False,
    )

    # Event 1 (0.6..2.4s) excluded; Event 2, Event 3, and clipped Event 4 (7.0..7.5s) included
    assert len(events) == 3
    assert events[0].start_ms >= 3000.0
    assert events[-1].end_ms <= 7550.0


def test_tophat_rejects_bright_glare_box(tmp_path: Path) -> None:
    fps = 30
    w, h = 640, 360
    frames: list[NDArray[np.uint8]] = []

    for i in range(4 * fps):
        t = i / float(fps)
        img = np.full((h, w, 3), 25, dtype=np.uint8)
        if 0.5 <= t < 1.8:
            # Bright translucent white glare panel (200) + pure white subtitle strokes (255)
            img[250:330, 40:600] = 200
            _draw_text(img, "TOPHAT TEXT OK", origin=(70, 305), color=(255, 255, 255))
        elif 2.3 <= t < 3.4:
            # Pure bright white glare interference box (225) with NO text
            img[250:330, 40:600] = 225
        frames.append(img)

    vid_path = _encode_bgr_frames(tmp_path / "glare_tophat.mp4", frames, fps=fps, enable_bframes=False)
    roi = (0, 240, 640, 340)

    # Without Top-Hat, the empty glare box triggers a false 2nd event
    events_no_tophat, _ = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=w,
        start_ms=0.0,
        end_ms=None,
        duration_ms=4000.0,
        bright_thresh=195,
        use_tophat=False,
        workers=1,
        skip_nonref=False,
    )
    assert len(events_no_tophat) == 2

    # With Top-Hat, the glare box is completely suppressed and only the text event survives
    events_tophat, _ = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=w,
        start_ms=0.0,
        end_ms=None,
        duration_ms=4000.0,
        bright_thresh=195,
        use_tophat=True,
        workers=1,
        skip_nonref=False,
    )
    assert len(events_tophat) == 1
    assert abs(events_tophat[0].start_ms - 500.0) <= 120.0
    assert abs(events_tophat[0].end_ms - 1800.0) <= 120.0


def test_invert_dark_text_on_white_background(tmp_path: Path) -> None:
    fps = 30
    w, h = 640, 360
    frames: list[NDArray[np.uint8]] = []

    for i in range(3 * fps):
        t = i / float(fps)
        img = np.full((h, w, 3), 245, dtype=np.uint8)
        if 0.6 <= t < 2.2:
            _draw_text(img, "DARK ON WHITE", origin=(80, 305), color=(15, 15, 15))
        frames.append(img)

    vid_path = _encode_bgr_frames(tmp_path / "invert_dark_text.mp4", frames, fps=fps, enable_bframes=False)
    roi = (0, 240, 640, 340)

    events, _ = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=w,
        start_ms=0.0,
        end_ms=None,
        duration_ms=3000.0,
        bright_thresh=195,
        invert=True,
        use_tophat=False,
        workers=1,
        skip_nonref=False,
    )
    assert len(events) == 1
    assert abs(events[0].start_ms - 600.0) <= 120.0
    assert abs(events[0].end_ms - 2200.0) <= 120.0


def test_non_aligned_width_and_10bit_luma_extraction() -> None:
    # Non-16-aligned width (322x120) with stride padding in yuv420p
    bgr = np.full((120, 322, 3), 20, dtype=np.uint8)
    _draw_text(bgr, "STRIDE OK", origin=(20, 80), color=(250, 250, 250))

    frame_8bit = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p")
    roi_8 = extract_luma_roi(frame_8bit, 10, 30, 312, 110)
    assert roi_8.shape == (80, 302)
    _, px8, _ = compute_mask_and_score(roi_8, bright_thresh=195)
    assert px8 > 200

    # 10-bit format fallback (yuv420p10le) must safely normalize to 8-bit luminance
    frame_10bit = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p10le")
    roi_10 = extract_luma_roi(frame_10bit, 10, 30, 312, 110)
    assert roi_10.shape == (80, 302)
    assert roi_10.dtype == np.uint8
    _, px10, _ = compute_mask_and_score(roi_10, bright_thresh=195)
    assert abs(px10 - px8) < max(50, int(px8 * 0.15))


def test_video_pipeline_preserves_explicit_event_timestamps_and_dual_zone() -> None:
    # Construct a lightweight Video instance without invoking external OCR binaries
    v = Video.__new__(Video)
    v.filter_mode = "typewriter"
    v.start_time_offset_ms = 0.0
    v.frame_timestamps = {}
    v.avg_frame_duration_ms = 0.0
    v.validated_zones = [
        {"midpoint_y": 300.0},
        {"midpoint_y": 80.0},
    ]

    box = [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]]
    # Two subtitles separated by a 5-second silence gap -> end time MUST NOT stretch across silence!
    v.pred_frames_zone1 = [
        PredictedFrames("paddleocr", 0, [[[box, ("First line", 0.99)]]], 0.75, 0, "en", False, start_ms=1000.0, end_ms=2500.0),
        PredictedFrames("paddleocr", 1, [[[box, ("Second line", 0.99)]]], 0.75, 0, "en", False, start_ms=7500.0, end_ms=9000.0),
    ]
    # Dual-zone subtitle overlapping partially with Zone 1's first line
    v.pred_frames_zone2 = [
        PredictedFrames("paddleocr", 0, [[[box, ("Top banner", 0.98)]]], 0.75, 1, "en", False, start_ms=1500.0, end_ms=3500.0),
    ]

    srt = v.get_subtitles(
        sim_threshold=80,
        max_merge_gap_sec=0.1,
        lang="en",
        post_processing=False,
        min_subtitle_duration_sec=0.2,
        subtitle_alignments=[None, None],
    )

    assert "00:00:01,000 --> 00:00:01,500\nFirst line" in srt
    assert "00:00:01,500 --> 00:00:02,500\nTop banner\nFirst line" in srt
    assert "00:00:02,500 --> 00:00:03,500\nTop banner" in srt
    # Critical: silence gap 3.5s..7.5s stays silent; second line starts cleanly at 7.5s
    assert "00:00:07,500 --> 00:00:09,000\nSecond line" in srt
