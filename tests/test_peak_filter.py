from __future__ import annotations

import os
import queue
import sys
import threading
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

from videocr import peak_filter  # noqa: E402
from videocr.models import PredictedFrames  # noqa: E402
from videocr.peak_filter import (  # noqa: E402
    PeakFilterStats,
    _ChunkJob,
    _compute_cuvid_crop,
    _CuvidConfig,
    _hybrid_queue_worker,
    _passes_y_plane_gate,
    compute_mask_and_score,
    extract_bgr_roi,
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


def test_fading_out_coarse_skip_and_event_equivalence(tmp_path: Path) -> None:
    """Persistent bright noise during FADING_OUT must still coarse-skip without losing subtitles."""
    fps = 60
    w, h = 640, 360
    roi = (20, 240, 620, 340)
    frames: list[NDArray[np.uint8]] = []

    # Total 6s: Event 1 (0.2..1.2s, fade out 1.2..1.5s), persistent bright noise (0..6s), Event 2 (4.8..5.8s)
    # Noise patch is small enough (< vanish threshold ratio vs big text) to keep state in FADING_OUT
    # when Event 1 vanishes (px >= min_pixels=35, new_px < 35).
    for i in range(6 * fps):
        t = i / float(fps)
        img = np.full((h, w, 3), 18, dtype=np.uint8)
        # Persistent small bright highlight inside ROI (~120 px, well above min_pixels=35)
        cv2.rectangle(img, (570, 250), (582, 260), (245, 245, 245), -1)

        if 0.2 <= t < 1.2:
            _draw_text(img, "FIRST FADING LINE", origin=(40, 310), color=(250, 250, 250), scale=1.1, thickness=2)
        elif 1.2 <= t < 1.5:
            alpha = max(0.0, 1.0 - (t - 1.2) / 0.3)
            val = int(round(18 + alpha * (250 - 18)))
            _draw_text(img, "FIRST FADING LINE", origin=(40, 310), color=(val, val, val), scale=1.1, thickness=2)
        elif 4.8 <= t < 5.8:
            _draw_text(img, "SECOND CLEAN LINE", origin=(40, 310), color=(250, 250, 250), scale=1.1, thickness=2)

        frames.append(img)

    vid_path = _encode_bgr_frames(tmp_path / "fading_out_noise.mp4", frames, fps=fps, enable_bframes=False)
    stats = PeakFilterStats()
    events, total_frames = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=w,
        start_ms=0.0,
        end_ms=None,
        duration_ms=6000.0,
        bright_thresh=195,
        use_tophat=True,
        min_dur_ms=150.0,
        workers=1,
        skip_nonref=False,
        sample_fps=0.0,
        stats_out=stats,
    )

    assert len(events) == 2
    assert abs(events[0].end_ms - 1250.0) <= 200.0
    assert abs(events[1].start_ms - 4800.0) <= 200.0
    assert total_frames == stats.frames_decoded
    assert stats.frames_evaluated < stats.frames_decoded * 0.45


def test_crop_first_full_res_bgr_roi_i420_nv12_and_odd_dims() -> None:
    """Crop-first full-res I420/NV12 conversion handles rh%4==2, odd coords, and odd video widths."""
    # Even 640x360 frame with ROI height 242 (242 % 4 == 2) and odd x1, y1
    bgr = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.rectangle(bgr, (50, 80), (590, 290), (215, 215, 215), -1)  # Bright box to exercise Top-Hat
    _draw_text(bgr, "TOPHAT ROI TEST", origin=(80, 200), color=(255, 255, 255), scale=1.2, thickness=2)

    roi_box = (41, 71, 599, 313)  # odd x1, y1, x2, y2; even aligned rh = 242
    for fmt in ("yuv420p", "nv12"):
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format=fmt)
        fast_roi = extract_bgr_roi(frame, *roi_box, exact_color=False)
        exact_roi = extract_bgr_roi(frame, *roi_box, exact_color=True)
        assert fast_roi.shape == exact_roi.shape == (242, 558, 3)

        m_fast, px_fast, _ = compute_mask_and_score(fast_roi, bright_thresh=195, use_tophat=True, vid_w=640)
        m_exact, px_exact, _ = compute_mask_and_score(exact_roi, bright_thresh=195, use_tophat=True, vid_w=640)
        assert px_exact > 100
        assert px_fast > 100
        inter = int(cv2.countNonZero(cv2.bitwise_and(m_fast, m_exact)))
        union = int(cv2.countNonZero(cv2.bitwise_or(m_fast, m_exact)))
        assert inter / max(1, union) >= 0.95

    # Odd frame width (643x120) extending to the very last pixel must fall back safely
    bgr_odd = np.full((120, 643, 3), 20, dtype=np.uint8)
    _draw_text(bgr_odd, "ODD WIDTH", origin=(50, 75), color=(250, 250, 250), scale=1.0, thickness=2)
    frame_odd = av.VideoFrame.from_ndarray(bgr_odd, format="bgr24").reformat(format="yuv444p")
    odd_fast = extract_bgr_roi(frame_odd, 10, 10, 643, 120, exact_color=False)
    odd_exact = extract_bgr_roi(frame_odd, 10, 10, 643, 120, exact_color=True)
    assert odd_fast.shape == (110, 633, 3)
    assert np.array_equal(odd_fast, odd_exact)


def test_y_plane_early_reject_gate_tv_and_full_range(tmp_path: Path) -> None:
    """Lossless Y-plane gate skips dark frames and never false-rejects TV/Full range or inverted text."""
    # 1. Dark frame must be skipped by Y-plane gate and increment stats.y_gate_skipped
    dark_frames = [np.full((240, 320, 3), 18, dtype=np.uint8) for _ in range(30)]
    dark_path = _encode_bgr_frames(tmp_path / "dark_gate.mp4", dark_frames, fps=30, enable_bframes=False)
    stats = PeakFilterStats()
    events, _ = extract_peak_events(
        video_path=str(dark_path),
        zones_coded=[(10, 100, 310, 220)],
        vid_w=320,
        start_ms=0.0,
        end_ms=None,
        duration_ms=1000.0,
        bright_thresh=195,
        use_tophat=True,
        workers=1,
        skip_nonref=False,
        stats_out=stats,
    )
    assert events == []
    assert stats.y_gate_skipped > 0
    assert stats.y_gate_skipped == stats.frames_evaluated

    # 2. TV-range yuv420p text right at RGB=(200,200,200), where Y_tv ~= 188 < 200!
    tv_bgr = np.full((160, 320, 3), 20, dtype=np.uint8)
    _draw_text(tv_bgr, "TV 200 OK", origin=(20, 100), color=(200, 200, 200), scale=1.0, thickness=2)
    tv_frame = av.VideoFrame.from_ndarray(tv_bgr, format="bgr24").reformat(format="yuv420p")
    y_roi = extract_luma_roi(tv_frame, 10, 30, 310, 140)
    assert int(y_roi.max()) < 200
    assert _passes_y_plane_gate(tv_frame, 10, 30, 310, 140, bright_thresh=200, invert=False, min_pixels=35)

    # 3. Full-range yuvj420p white text
    full_frame = av.VideoFrame.from_ndarray(tv_bgr, format="bgr24").reformat(format="yuvj420p")
    assert _passes_y_plane_gate(full_frame, 10, 30, 310, 140, bright_thresh=200, invert=False, min_pixels=35)

    # 4. Inverted dark text on bright background (RGB=(55,55,55) -> inverted=200)
    inv_bgr = np.full((160, 320, 3), 240, dtype=np.uint8)
    _draw_text(inv_bgr, "DARK INV", origin=(20, 100), color=(55, 55, 55), scale=1.0, thickness=2)
    inv_frame = av.VideoFrame.from_ndarray(inv_bgr, format="bgr24").reformat(format="yuv420p")
    assert _passes_y_plane_gate(inv_frame, 10, 30, 310, 140, bright_thresh=200, invert=True, min_pixels=35)


def test_two_stage_chunk_retry_and_warning_logging(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Stage 1 seek-preserving retry, Stage 2 full-decode fallback, and loud failure."""
    dummy_meta: dict[str, Any] = {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "fps": 60.0,
        "has_b_frames": 0,
        "frames_evaluated": 10,
        "y_gate_skipped": 5,
    }

    # Case A: Fail once -> Stage 1 retries with skip_nonref=False, allow_seek=True, seek_backoff_ms=3000.0
    calls_a: list[tuple[bool, bool, float]] = []

    def _fail_once(
        job: Any,
        skip_nonref: bool,
        allow_seek: bool,
        progress_callback: Any = None,
        cancel_event: Any = None,
        seek_backoff_ms: float = 500.0,
        cuvid_config: Any = None,
    ) -> tuple[list[Any], int, float, dict[str, Any]]:
        calls_a.append((skip_nonref, allow_seek, seek_backoff_ms))
        if len(calls_a) == 1:
            raise RuntimeError("transient nonref error")
        return [], 10, 2000.0, dummy_meta

    monkeypatch.setattr(peak_filter, "_process_chunk_once", _fail_once)
    stats_a = PeakFilterStats()
    extract_peak_events(
        video_path="dummy.mp4",
        zones_coded=[(0, 0, 100, 100)],
        vid_w=100,
        start_ms=1000.0,
        end_ms=2000.0,
        workers=1,
        skip_nonref=True,
        stats_out=stats_a,
    )
    assert calls_a == [(True, True, 500.0), (False, True, 3000.0)]
    assert stats_a.retry_stage1_count == 1
    assert stats_a.retry_stage2_count == 0
    assert len(stats_a.warnings) == 1
    assert "Retrying stage 1" in capsys.readouterr().err

    # Case B: Fail twice -> Stage 2 falls back to allow_seek=False with loud warning
    calls_b: list[tuple[bool, bool, float]] = []

    def _fail_twice(
        job: Any,
        skip_nonref: bool,
        allow_seek: bool,
        progress_callback: Any = None,
        cancel_event: Any = None,
        seek_backoff_ms: float = 500.0,
        cuvid_config: Any = None,
    ) -> tuple[list[Any], int, float, dict[str, Any]]:
        calls_b.append((skip_nonref, allow_seek, seek_backoff_ms))
        if len(calls_b) <= 2:
            raise RuntimeError(f"seek error #{len(calls_b)}")
        return [], 20, 2000.0, dummy_meta

    monkeypatch.setattr(peak_filter, "_process_chunk_once", _fail_twice)
    stats_b = PeakFilterStats()
    extract_peak_events(
        video_path="dummy.mp4",
        zones_coded=[(0, 0, 100, 100)],
        vid_w=100,
        start_ms=1000.0,
        end_ms=2000.0,
        workers=1,
        skip_nonref=True,
        stats_out=stats_b,
    )
    assert calls_b == [(True, True, 500.0), (False, True, 3000.0), (False, False, 500.0)]
    assert stats_b.retry_stage1_count == 1
    assert stats_b.retry_stage2_count == 1
    assert len(stats_b.warnings) == 2
    err_b = capsys.readouterr().err
    assert "FULL DECODE FROM START OF FILE" in err_b

    # Case C: Always fail -> must raise RuntimeError mentioning all three errors
    def _always_fail(
        job: Any,
        skip_nonref: bool,
        allow_seek: bool,
        progress_callback: Any = None,
        cancel_event: Any = None,
        seek_backoff_ms: float = 500.0,
        cuvid_config: Any = None,
    ) -> tuple[list[Any], int, float, dict[str, Any]]:
        raise RuntimeError(f"boom({skip_nonref},{allow_seek})")

    monkeypatch.setattr(peak_filter, "_process_chunk_once", _always_fail)
    with pytest.raises(RuntimeError, match="stage 2 retry error"):
        extract_peak_events(
            video_path="dummy.mp4",
            zones_coded=[(0, 0, 100, 100)],
            vid_w=100,
            start_ms=1000.0,
            end_ms=2000.0,
            workers=1,
            skip_nonref=True,
        )


def test_peak_filter_stats_populated(tmp_path: Path) -> None:
    """PeakFilterStats is accurately populated in both single-chunk and multi-chunk runs."""
    vid_path = _build_main_synthetic_video(tmp_path)
    roi = (20, 260, 620, 340)

    # Single-chunk run
    stats_single = PeakFilterStats()
    events_s, frames_s = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=640,
        start_ms=0.0,
        end_ms=None,
        duration_ms=10000.0,
        workers=1,
        skip_nonref=False,
        stats_out=stats_single,
    )
    assert stats_single.codec_name == "h264"
    assert stats_single.pix_fmt == "yuv420p"
    assert stats_single.fps > 59.0
    assert stats_single.workers_used == 1
    assert stats_single.chunks_total == 1
    assert stats_single.frames_decoded == frames_s > 0
    assert stats_single.frames_evaluated > 0
    assert stats_single.events_emitted == len(events_s) == 4
    assert stats_single.elapsed_sec > 0.0

    # Multi-chunk run
    stats_multi = PeakFilterStats()
    events_m, frames_m = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=640,
        start_ms=0.0,
        end_ms=10000.0,
        duration_ms=10000.0,
        workers=2,
        skip_nonref=False,
        chunk_duration_sec=4.0,
        overlap_sec=2.0,
        stats_out=stats_multi,
    )
    assert stats_multi.codec_name == "h264"
    assert stats_multi.pix_fmt == "yuv420p"
    assert stats_multi.fps > 59.0
    assert stats_multi.workers_used == 2
    assert stats_multi.chunks_total >= 2
    assert stats_multi.cpu_chunks == stats_multi.chunks_total
    assert stats_multi.gpu_chunks == 0
    assert stats_multi.frames_decoded == frames_m > 0
    assert stats_multi.frames_evaluated > 0
    assert stats_multi.events_emitted == len(events_m) == 4
    assert stats_multi.elapsed_sec > 0.0


def test_fixed_sample_fps_mode_and_jitter_guard(tmp_path: Path) -> None:
    """Default 15fps evaluates ~25% of 60fps frames; 60fps evaluates >=98%, both capturing all 4 events."""
    vid_path = _build_main_synthetic_video(tmp_path)
    roi = (20, 260, 620, 340)

    stats_15 = PeakFilterStats()
    events_15, frames_15 = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=640,
        start_ms=0.0,
        end_ms=10000.0,
        duration_ms=10000.0,
        workers=1,
        skip_nonref=False,
        stats_out=stats_15,
    )
    assert len(events_15) == 4
    assert stats_15.sample_fps == 15.0
    ratio_15 = stats_15.frames_evaluated / max(1, frames_15)
    assert 0.22 <= ratio_15 <= 0.28

    stats_60 = PeakFilterStats()
    events_60, frames_60 = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[roi],
        vid_w=640,
        start_ms=0.0,
        end_ms=10000.0,
        duration_ms=10000.0,
        workers=1,
        skip_nonref=False,
        sample_fps=60.0,
        stats_out=stats_60,
    )
    assert len(events_60) == 4
    assert stats_60.sample_fps == 60.0
    ratio_60 = stats_60.frames_evaluated / max(1, frames_60)
    assert ratio_60 >= 0.98


def test_subframe_sws_bit_exact_bt709() -> None:
    """Sub-frame libswscale ROI preserves BT.709 TV-range colorspace bit-exactly (max_abs_diff==0, IoU==1.0)."""
    bgr = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.rectangle(bgr, (40, 70), (600, 300), (205, 205, 205), -1)
    _draw_text(bgr, "BT709 EXACT", origin=(90, 210), color=(255, 255, 255), scale=1.3, thickness=3)

    frame = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p")
    frame.colorspace = 1  # AVCOL_SPC_BT709
    frame.color_range = 1  # AVCOL_RANGE_MPEG (TV)

    roi_box = (41, 71, 599, 313)
    fast_roi = extract_bgr_roi(frame, *roi_box, exact_color=False)
    exact_roi = extract_bgr_roi(frame, *roi_box, exact_color=True)
    assert fast_roi.shape == exact_roi.shape == (242, 558, 3)
    assert int(np.max(np.abs(fast_roi.astype(np.int16) - exact_roi.astype(np.int16)))) == 0

    m_fast, px_fast, _ = compute_mask_and_score(fast_roi, bright_thresh=165, use_tophat=True, vid_w=640)
    m_exact, px_exact, _ = compute_mask_and_score(exact_roi, bright_thresh=165, use_tophat=True, vid_w=640)
    assert px_fast == px_exact > 100
    inter = int(cv2.countNonZero(cv2.bitwise_and(m_fast, m_exact)))
    union = int(cv2.countNonZero(cv2.bitwise_or(m_fast, m_exact)))
    assert inter / max(1, union) == 1.0


def test_cuvid_crop_math_and_graceful_fallback(tmp_path: Path) -> None:
    """Verify CUVID crop expression math (including dual-zone union & odd edges) and CPU fallback."""
    assert _compute_cuvid_crop(2560, 1440, [(556, 942, 2008, 1354)]) == (
        "942x86x556x552",
        556,
        942,
        1452,
        412,
    )
    # Dual-zone union bounding box with odd edges aligned outward
    crop_expr, ox, oy, ow, oh = _compute_cuvid_crop(
        1920,
        1080,
        [(101, 51, 501, 151), (200, 801, 1001, 951)],
    )
    assert (ox, oy, ow, oh) == (100, 50, 902, 902)
    assert crop_expr == "50x128x100x918"

    # Full-frame ROI disables crop
    assert _compute_cuvid_crop(1280, 720, [(0, 0, 1280, 720)]) == ("", 0, 0, 1280, 720)

    # Graceful CPU fallback when CUVID is unavailable (e.g., devbox without NVIDIA GPU)
    vid_path = _build_main_synthetic_video(tmp_path)
    stats = PeakFilterStats()
    events, _ = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[(20, 260, 620, 340)],
        vid_w=640,
        start_ms=0.0,
        end_ms=10000.0,
        duration_ms=10000.0,
        workers=2,
        skip_nonref=False,
        chunk_duration_sec=4.0,
        overlap_sec=2.0,
        use_gpu_decode=True,
        stats_out=stats,
    )
    assert len(events) == 4
    assert stats.gpu_chunks == 0
    assert stats.cpu_chunks == stats.chunks_total >= 2


def test_hybrid_shared_queue_scheduler_and_gpu_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hybrid work-stealing queue end-to-end and GPU chunk failure -> CPU fallback."""
    # 1. In-process worker unit test: GPU chunk error automatically retries on CPU (cuvid_config=None)
    calls: list[tuple[Any, bool, bool]] = []
    dummy_meta: dict[str, Any] = {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "fps": 60.0,
        "has_b_frames": 0,
        "frames_evaluated": 5,
        "y_gate_skipped": 0,
    }

    def _mock_process(
        job: Any,
        skip_nonref: bool,
        allow_seek: bool,
        progress_callback: Any = None,
        cancel_event: Any = None,
        seek_backoff_ms: float = 500.0,
        cuvid_config: Any = None,
    ) -> tuple[list[Any], int, float, dict[str, Any]]:
        calls.append((cuvid_config, skip_nonref, allow_seek))
        if cuvid_config is not None:
            raise RuntimeError("simulated cuvid decode error")
        return [], 5, 1000.0, dummy_meta

    monkeypatch.setattr(peak_filter, "_process_chunk_once", _mock_process)
    fake_cfg = _CuvidConfig(codec_name="av1_cuvid", crop_expr="", offset_x=0, offset_y=0, expected_w=640, expected_h=360)
    jq: queue.Queue[Any] = queue.Queue()
    rq: queue.Queue[Any] = queue.Queue()
    cancel = threading.Event()
    job = _ChunkJob(
        video_path="dummy.mp4",
        chunk_idx=7,
        win_start_ms=1000.0,
        win_end_ms=2000.0,
        start_time_offset_ms=0.0,
        zones_coded=[(0, 0, 100, 100)],
        vid_w=100,
        bright_thresh=195,
        invert=False,
        use_tophat=False,
        min_dur_ms=150.0,
        min_pixels=35,
        skip_nonref=True,
        sample_fps=15.0,
    )
    jq.put(job)
    jq.put(None)
    _hybrid_queue_worker(jq, rq, cancel, fake_cfg)
    msg = rq.get_nowait()
    assert msg[0] == "ok"
    assert msg[1] == 7
    assert msg[6] == 1  # retry_stage1_count
    assert msg[9] == "cpu"  # backend_used fell back to cpu
    assert calls[0][0] is fake_cfg
    assert calls[1] == (None, False, True)

    # 2. Full spawned hybrid queue integration test using software 'h264' codec via the CUVID demux path
    vid_path = _build_main_synthetic_video(tmp_path)
    monkeypatch.setattr(
        peak_filter,
        "_probe_cuvid_decoder",
        lambda _p, _z: (
            _CuvidConfig(codec_name="h264", crop_expr="", offset_x=0, offset_y=0, expected_w=640, expected_h=360),
            "",
        ),
    )
    stats_hybrid = PeakFilterStats()
    events_h, _ = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[(20, 260, 620, 340)],
        vid_w=640,
        start_ms=0.0,
        end_ms=10000.0,
        duration_ms=10000.0,
        workers=2,
        skip_nonref=False,
        chunk_duration_sec=1.0,
        overlap_sec=0.5,
        use_gpu_decode=True,
        stats_out=stats_hybrid,
    )
    assert len(events_h) == 4
    assert stats_hybrid.gpu_decoder == "h264"
    assert stats_hybrid.gpu_chunks + stats_hybrid.cpu_chunks == stats_hybrid.chunks_total >= 5
    assert stats_hybrid.retry_stage1_count == 0

    # 3. Deterministic single-chunk check exercising the real demux + separate CodecContext path
    monkeypatch.undo()
    monkeypatch.setattr(
        peak_filter,
        "_probe_cuvid_decoder",
        lambda _p, _z: (
            _CuvidConfig(codec_name="h264", crop_expr="", offset_x=0, offset_y=0, expected_w=640, expected_h=360),
            "",
        ),
    )
    stats_det = PeakFilterStats()
    events_d, _ = extract_peak_events(
        video_path=str(vid_path),
        zones_coded=[(20, 260, 620, 340)],
        vid_w=640,
        start_ms=0.0,
        end_ms=10000.0,
        duration_ms=10000.0,
        workers=1,
        skip_nonref=False,
        use_gpu_decode=True,
        stats_out=stats_det,
    )
    assert len(events_d) == 4
    assert stats_det.gpu_decoder == "h264"
    assert stats_det.gpu_chunks == 1
    assert stats_det.cpu_chunks == 0
    assert stats_det.retry_stage1_count == 0
