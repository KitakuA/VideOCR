from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import av
import cv2
import numpy as np
from numpy.typing import NDArray

# 8-bit planar / semi-planar formats whose plane 0 is a direct 8-bit luma plane.
_ZERO_COPY_LUMA_FORMATS = frozenset({
    "yuv420p",
    "yuvj420p",
    "yuv422p",
    "yuvj422p",
    "yuv444p",
    "yuvj444p",
    "nv12",
    "nv21",
    "gray",
    "gray8",
})

_DILATE_KERNEL_3X3: NDArray[np.uint8] = np.ones((3, 3), dtype=np.uint8)

_STATE_IDLE = 0
_STATE_ACTIVE = 1
_STATE_FADING_OUT = 2


@dataclass
class PeakEvent:
    """Single subtitle peak event extracted by the Peak-State state machine."""

    zone_idx: int
    start_ms: float
    end_ms: float
    peak_ms: float
    peak_pixels: int
    peak_score: int
    peak_frame_bgr: NDArray[np.uint8]
    peak_mask: NDArray[np.uint8]
    chunk_idx: int = 0


def extract_luma_roi(
    frame: av.VideoFrame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> NDArray[np.uint8]:
    """Extract an 8-bit grayscale ROI from a PyAV VideoFrame.

    Uses zero-copy plane[0] slicing (respecting plane.line_size stride) for 8-bit
    YUV/gray formats, and safely falls back to frame.to_ndarray(format="gray")
    for 10-bit or packed formats.
    """
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0), dtype=np.uint8)

    fmt_name = frame.format.name
    if fmt_name in _ZERO_COPY_LUMA_FORMATS:
        plane = frame.planes[0]
        buf = np.frombuffer(plane, dtype=np.uint8)
        y_full = buf.reshape(frame.height, plane.line_size)[:, : frame.width]
        return np.ascontiguousarray(y_full[y1:y2, x1:x2])

    gray_full: NDArray[np.uint8] = np.asarray(frame.to_ndarray(format="gray"), dtype=np.uint8)
    return np.ascontiguousarray(gray_full[y1:y2, x1:x2])


def extract_bgr_roi(
    frame: av.VideoFrame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> NDArray[np.uint8]:
    """Convert a PyAV VideoFrame to BGR24 and slice out the requested ROI."""
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=np.uint8)

    bgr_full: NDArray[np.uint8] = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
    return np.ascontiguousarray(bgr_full[y1:y2, x1:x2])


def compute_mask_and_score(
    roi: NDArray[np.uint8],
    bright_thresh: int = 195,
    invert: bool = False,
    use_tophat: bool = False,
    vid_w: int | None = None,
) -> tuple[NDArray[np.uint8], int, int]:
    """Compute binary text mask, active pixel count, and sharpness-weighted score.

    Args:
        roi: Cropped region as 2D uint8 grayscale (fast Y-plane path) or 3D uint8 BGR/RGB.
        bright_thresh: Brightness threshold (0-255). Higher is stricter.
        invert: True for dark text on bright background.
        use_tophat: True to suppress large bright semi-transparent boxes via morphological
            top-hat / black-hat filtering using separable MORPH_RECT kernels.
        vid_w: Full video width used to scale the morphological kernel size.

    Returns:
        (mask, pixel_count, score) where mask is uint8 (0 or 255).
    """
    if roi.size == 0:
        return np.zeros((0, 0), dtype=np.uint8), 0, 0

    thresh = max(0, min(255, int(bright_thresh)))

    if not use_tophat:
        if roi.ndim == 3:
            gray: NDArray[np.uint8] = np.asarray(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        else:
            gray = roi

        if invert:
            score_src: NDArray[np.uint8] = np.asarray(cv2.bitwise_not(gray), dtype=np.uint8)
        else:
            score_src = gray

        if thresh == 0:
            mask: NDArray[np.uint8] = np.full(score_src.shape, 255, dtype=np.uint8)
        else:
            _, mask_raw = cv2.threshold(score_src, thresh - 1, 255, cv2.THRESH_BINARY)
            mask = np.asarray(mask_raw, dtype=np.uint8)
    else:
        if roi.ndim == 3:
            c0 = roi[:, :, 0]
            c1 = roi[:, :, 1]
            c2 = roi[:, :, 2]
            if invert:
                base: NDArray[np.uint8] = np.maximum(np.maximum(c0, c1), c2)
            else:
                base = np.minimum(np.minimum(c0, c1), c2)
        else:
            base = roi

        h, w = base.shape[:2]
        eff_w = vid_w if vid_w is not None and vid_w > 0 else w
        ksize = max(13, int(eff_w / 100) | 1)

        # Separable MORPH_RECT is O(1)/pixel in OpenCV (~0.4ms on 1600x200) and avoids
        # box-border ringing artifacts that downsampled bilinear upscaling can introduce.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        morph_op = cv2.MORPH_BLACKHAT if invert else cv2.MORPH_TOPHAT
        hat = cv2.morphologyEx(base, morph_op, kernel)

        if invert:
            score_src = np.asarray(cv2.bitwise_not(base), dtype=np.uint8)
        else:
            score_src = base

        if thresh == 0:
            bright_mask: NDArray[np.uint8] = np.full(score_src.shape, 255, dtype=np.uint8)
        else:
            _, bright_raw = cv2.threshold(score_src, thresh - 1, 255, cv2.THRESH_BINARY)
            bright_mask = np.asarray(bright_raw, dtype=np.uint8)

        _, hat_raw = cv2.threshold(hat, 34, 255, cv2.THRESH_BINARY)
        hat_mask = np.asarray(hat_raw, dtype=np.uint8)
        mask = np.asarray(cv2.bitwise_and(bright_mask, hat_mask), dtype=np.uint8)

    px = int(cv2.countNonZero(mask))
    if px == 0:
        return mask, 0, 0

    mean_val = float(cv2.mean(score_src, mask=mask)[0])
    score = int(round(mean_val * px))
    return mask, px, score


class PeakStateMachine:
    """Three-state (IDLE / ACTIVE / FADING_OUT) peak subtitle detector for one crop zone."""

    def __init__(
        self,
        zone_idx: int,
        min_pixels: int = 35,
        vanish_ratio: float = 0.30,
        min_dur_ms: float = 150.0,
        chunk_idx: int = 0,
    ) -> None:
        self.zone_idx = zone_idx
        self.min_pixels = min_pixels
        self.vanish_ratio = vanish_ratio
        self.min_dur_ms = min_dur_ms
        self.chunk_idx = chunk_idx

        self.state: int = _STATE_IDLE
        self.active_start_ms: float = 0.0
        self.last_active_ms: float = 0.0
        self.peak_ms: float = 0.0
        self.peak_pixels: int = 0
        self.peak_score: int = 0
        self.peak_mask: NDArray[np.uint8] | None = None
        self.peak_frame_ref: Any = None
        self.fade_ref_dilated: NDArray[np.uint8] | None = None

    def _start_active(
        self,
        pts_ms: float,
        mask: NDArray[np.uint8],
        px: int,
        score: int,
        frame_ref: Any,
    ) -> None:
        self.state = _STATE_ACTIVE
        self.active_start_ms = pts_ms
        self.last_active_ms = pts_ms
        self.peak_ms = pts_ms
        self.peak_pixels = px
        self.peak_score = score
        self.peak_mask = mask.copy()
        self.peak_frame_ref = frame_ref
        self.fade_ref_dilated = None

    def _reset_to_idle(self) -> None:
        self.state = _STATE_IDLE
        self.peak_pixels = 0
        self.peak_score = 0
        self.peak_mask = None
        self.peak_frame_ref = None
        self.fade_ref_dilated = None

    def _materialize_event(
        self,
        end_ms: float,
        capture_bgr: Callable[[Any], NDArray[np.uint8]],
    ) -> PeakEvent | None:
        if (
            self.peak_mask is None
            or self.peak_frame_ref is None
            or (end_ms - self.active_start_ms) < self.min_dur_ms
        ):
            return None

        bgr = capture_bgr(self.peak_frame_ref)
        return PeakEvent(
            zone_idx=self.zone_idx,
            start_ms=self.active_start_ms,
            end_ms=end_ms,
            peak_ms=self.peak_ms,
            peak_pixels=self.peak_pixels,
            peak_score=self.peak_score,
            peak_frame_bgr=bgr,
            peak_mask=self.peak_mask.copy(),
            chunk_idx=self.chunk_idx,
        )

    def is_steady_at_coarse(self, mask: NDArray[np.uint8], px: int, score: int) -> bool:
        """Check if intermediate frames since the last coarse point can be skipped safely."""
        if self.state == _STATE_IDLE:
            return px < self.min_pixels

        if self.state == _STATE_ACTIVE and self.peak_mask is not None:
            if px < self.min_pixels:
                return False
            if px > self.peak_pixels or (px == self.peak_pixels and score > self.peak_score):
                return False

            dilated_curr = cv2.dilate(mask, _DILATE_KERNEL_3X3)
            vanished = int(cv2.countNonZero(cv2.subtract(self.peak_mask, dilated_curr)))
            v_ratio = vanished / (self.peak_pixels + 1e-5)
            if v_ratio > 0.05:
                return False

            dilated_peak = cv2.dilate(self.peak_mask, _DILATE_KERNEL_3X3)
            new_px = int(cv2.countNonZero(cv2.subtract(mask, dilated_peak)))
            return new_px < max(1, self.min_pixels // 2)

        return False

    def process_frame(
        self,
        pts_ms: float,
        mask: NDArray[np.uint8],
        px: int,
        score: int,
        frame_ref: Any,
        capture_bgr: Callable[[Any], NDArray[np.uint8]],
    ) -> PeakEvent | None:
        """Advance the three-state machine by one frame."""
        if self.state == _STATE_IDLE:
            if px >= self.min_pixels:
                self._start_active(pts_ms, mask, px, score, frame_ref)
            return None

        if self.state == _STATE_ACTIVE:
            assert self.peak_mask is not None
            dilated_curr = cv2.dilate(mask, _DILATE_KERNEL_3X3)
            vanished = int(cv2.countNonZero(cv2.subtract(self.peak_mask, dilated_curr)))
            v_ratio = vanished / (self.peak_pixels + 1e-5)

            if v_ratio > self.vanish_ratio or px < self.min_pixels:
                dilated_peak = np.asarray(cv2.dilate(self.peak_mask, _DILATE_KERNEL_3X3), dtype=np.uint8)
                new_px = int(cv2.countNonZero(cv2.subtract(mask, dilated_peak)))

                emitted = self._materialize_event(pts_ms, capture_bgr)

                if px >= self.min_pixels and new_px >= self.min_pixels:
                    self._start_active(pts_ms, mask, px, score, frame_ref)
                elif px >= self.min_pixels:
                    self.state = _STATE_FADING_OUT
                    self.fade_ref_dilated = dilated_peak
                    self.peak_pixels = 0
                    self.peak_score = 0
                    self.peak_mask = None
                    self.peak_frame_ref = None
                else:
                    self._reset_to_idle()

                return emitted

            self.last_active_ms = pts_ms
            if px > self.peak_pixels or (px == self.peak_pixels and score >= self.peak_score):
                self.peak_ms = pts_ms
                self.peak_pixels = px
                self.peak_score = score
                self.peak_mask = mask.copy()
                self.peak_frame_ref = frame_ref
            return None

        # _STATE_FADING_OUT
        assert self.fade_ref_dilated is not None
        new_px = int(cv2.countNonZero(cv2.subtract(mask, self.fade_ref_dilated)))
        if px < self.min_pixels:
            self._reset_to_idle()
        elif new_px >= self.min_pixels:
            self._start_active(pts_ms, mask, px, score, frame_ref)
        return None

    def flush(
        self,
        end_ms: float,
        capture_bgr: Callable[[Any], NDArray[np.uint8]],
    ) -> PeakEvent | None:
        """Finalize any active subtitle event at the end of a chunk or video."""
        if self.state != _STATE_ACTIVE:
            self._reset_to_idle()
            return None

        final_end_ms = max(end_ms, self.last_active_ms)
        emitted = self._materialize_event(final_end_ms, capture_bgr)
        self._reset_to_idle()
        return emitted


@dataclass
class _ChunkJob:
    video_path: str
    chunk_idx: int
    win_start_ms: float
    win_end_ms: float
    start_time_offset_ms: float
    zones_coded: list[tuple[int, int, int, int]]
    vid_w: int
    bright_thresh: int
    invert: bool
    use_tophat: bool
    min_dur_ms: float
    min_pixels: int
    skip_nonref: bool


def _process_chunk_once(
    job: _ChunkJob,
    skip_nonref: bool,
    allow_seek: bool,
    progress_callback: Callable[[float, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[PeakEvent], int, float]:
    """Decode and run the Peak-State machine on a single time chunk."""
    events: list[PeakEvent] = []
    num_zones = len(job.zones_coded)
    machines = [
        PeakStateMachine(
            zone_idx=z_idx,
            min_pixels=job.min_pixels,
            min_dur_ms=job.min_dur_ms,
            chunk_idx=job.chunk_idx,
        )
        for z_idx in range(num_zones)
    ]

    coarse_step_ms = max(1.0, job.min_dur_ms / 3.0)
    frames_decoded = 0
    last_pts_ms = job.win_start_ms
    last_coarse_ms: float | None = None
    ring_buf: list[tuple[float, av.VideoFrame]] = []

    def eval_zone(frame: av.VideoFrame, z_idx: int) -> tuple[NDArray[np.uint8], int, int, Any]:
        x1, y1, x2, y2 = job.zones_coded[z_idx]
        if job.use_tophat:
            bgr_roi = extract_bgr_roi(frame, x1, y1, x2, y2)
            mask, px, score = compute_mask_and_score(
                bgr_roi,
                bright_thresh=job.bright_thresh,
                invert=job.invert,
                use_tophat=True,
                vid_w=job.vid_w,
            )
            return mask, px, score, bgr_roi

        y_roi = extract_luma_roi(frame, x1, y1, x2, y2)
        mask, px, score = compute_mask_and_score(
            y_roi,
            bright_thresh=job.bright_thresh,
            invert=job.invert,
            use_tophat=False,
            vid_w=job.vid_w,
        )
        return mask, px, score, frame

    def make_capturer(z_idx: int) -> Callable[[Any], NDArray[np.uint8]]:
        x1, y1, x2, y2 = job.zones_coded[z_idx]

        def _capture(frame_ref: Any) -> NDArray[np.uint8]:
            if isinstance(frame_ref, np.ndarray):
                return np.ascontiguousarray(frame_ref, dtype=np.uint8)
            return extract_bgr_roi(frame_ref, x1, y1, x2, y2)

        return _capture

    capturers = [make_capturer(z_idx) for z_idx in range(num_zones)]

    with av.open(job.video_path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if skip_nonref:
            stream.codec_context.skip_frame = "NONREF"

        if stream.time_base is None:
            raise RuntimeError("Video stream has no time_base.")
        time_base_ms = float(stream.time_base) * 1000.0

        avg_rate = stream.average_rate or stream.guessed_rate
        fallback_step_ms = (1000.0 / float(avg_rate)) if avg_rate and float(avg_rate) > 0 else (1000.0 / 30.0)

        if allow_seek and job.win_start_ms > job.start_time_offset_ms + 50.0:
            seek_ms = max(job.start_time_offset_ms, job.win_start_ms - 500.0)
            target_pts = int(seek_ms / time_base_ms)
            container.seek(target_pts, stream=stream)

        for frame in container.decode(stream):
            if cancel_event is not None and cancel_event.is_set():
                raise KeyboardInterrupt("Peak filter cancelled.")

            if frame.pts is not None:
                pts_ms = float(frame.pts) * time_base_ms
            else:
                pts_ms = last_pts_ms + fallback_step_ms

            if pts_ms < job.win_start_ms:
                continue

            if pts_ms > job.win_end_ms:
                break

            frames_decoded += 1
            last_pts_ms = pts_ms

            if progress_callback is not None and (frames_decoded == 1 or frames_decoded % 30 == 0):
                progress_callback(pts_ms, frames_decoded)

            # PTS-based Coarse-to-Fine evaluation with ring-buffer backtracking.
            if last_coarse_ms is not None and (pts_ms - last_coarse_ms) < coarse_step_ms:
                ring_buf.append((pts_ms, frame))
                continue

            for z_idx in range(num_zones):
                sm = machines[z_idx]
                cap = capturers[z_idx]
                c_mask, c_px, c_score, c_ref = eval_zone(frame, z_idx)

                if last_coarse_ms is not None and ring_buf and sm.is_steady_at_coarse(c_mask, c_px, c_score):
                    if sm.state == _STATE_ACTIVE:
                        sm.last_active_ms = pts_ms
                    continue

                if ring_buf:
                    for b_pts_ms, b_frame in ring_buf:
                        b_mask, b_px, b_score, b_ref = eval_zone(b_frame, z_idx)
                        ev = sm.process_frame(b_pts_ms, b_mask, b_px, b_score, b_ref, cap)
                        if ev is not None:
                            events.append(ev)

                ev = sm.process_frame(pts_ms, c_mask, c_px, c_score, c_ref, cap)
                if ev is not None:
                    events.append(ev)

            ring_buf.clear()
            last_coarse_ms = pts_ms

        # Replay any trailing buffered frames so exact end timestamps are preserved.
        if ring_buf:
            for z_idx in range(num_zones):
                sm = machines[z_idx]
                cap = capturers[z_idx]
                for b_pts_ms, b_frame in ring_buf:
                    b_mask, b_px, b_score, b_ref = eval_zone(b_frame, z_idx)
                    ev = sm.process_frame(b_pts_ms, b_mask, b_px, b_score, b_ref, cap)
                    if ev is not None:
                        events.append(ev)
            ring_buf.clear()

        flush_end_ms = min(job.win_end_ms, last_pts_ms + fallback_step_ms) if frames_decoded > 0 else last_pts_ms
        for z_idx in range(num_zones):
            ev = machines[z_idx].flush(flush_end_ms, capturers[z_idx])
            if ev is not None:
                events.append(ev)

    return events, frames_decoded, last_pts_ms


def _run_chunk_worker(job: _ChunkJob) -> tuple[int, list[PeakEvent], int, float]:
    """Top-level worker entry point for ProcessPoolExecutor with safe CPU retry."""
    try:
        events, frames_decoded, last_pts_ms = _process_chunk_once(
            job,
            skip_nonref=job.skip_nonref,
            allow_seek=True,
        )
        return job.chunk_idx, events, frames_decoded, last_pts_ms
    except Exception as first_err:
        # Automatic CPU software fallback retry (disable NONREF skipping and seek fallback).
        try:
            events, frames_decoded, last_pts_ms = _process_chunk_once(
                job,
                skip_nonref=False,
                allow_seek=False,
            )
            return job.chunk_idx, events, frames_decoded, last_pts_ms
        except Exception as retry_err:
            raise RuntimeError(
                f"Peak filter failed on chunk {job.chunk_idx} "
                f"[{job.win_start_ms:.0f}ms, {job.win_end_ms:.0f}ms]. "
                f"Initial error: {first_err}; retry error: {retry_err}"
            ) from retry_err


def _masks_match_for_overlap(mask_a: NDArray[np.uint8], px_a: int, mask_b: NDArray[np.uint8], px_b: int) -> bool:
    """Determine whether two peak masks from adjacent chunks represent the same subtitle."""
    if mask_a.shape != mask_b.shape or px_a <= 0 or px_b <= 0:
        return False

    dilated_a = cv2.dilate(mask_a, _DILATE_KERNEL_3X3)
    dilated_b = cv2.dilate(mask_b, _DILATE_KERNEL_3X3)

    inter_ab = int(cv2.countNonZero(cv2.bitwise_and(mask_a, dilated_b)))
    inter_ba = int(cv2.countNonZero(cv2.bitwise_and(mask_b, dilated_a)))

    min_px = float(min(px_a, px_b))
    max_px = float(max(px_a, px_b))

    containment = max(inter_ab, inter_ba) / (min_px + 1e-5)
    iou_like = min(inter_ab, inter_ba) / (max_px + 1e-5)

    return containment >= 0.70 or iou_like >= 0.50


def merge_chunk_events(events: list[PeakEvent]) -> list[PeakEvent]:
    """Merge duplicate subtitle events captured across adjacent chunk overlap windows.

    Combines temporal interval overlap AND mask overlap / IoU so consecutive
    independent short subtitles inside the overlap window are never merged.
    """
    if not events:
        return []

    by_zone: dict[int, list[PeakEvent]] = {}
    for ev in events:
        by_zone.setdefault(ev.zone_idx, []).append(ev)

    merged_all: list[PeakEvent] = []

    for z_idx in sorted(by_zone.keys()):
        zone_events = sorted(by_zone[z_idx], key=lambda e: (e.start_ms, e.end_ms, e.chunk_idx))
        accepted: list[PeakEvent] = []

        for curr in zone_events:
            matched_idx: int | None = None

            # Check recent accepted events whose end time reaches near curr.start_ms.
            for i in range(len(accepted) - 1, -1, -1):
                prev = accepted[i]
                if prev.end_ms < curr.start_ms - 150.0:
                    break
                if prev.chunk_idx == curr.chunk_idx:
                    continue

                inter_start = max(prev.start_ms, curr.start_ms)
                inter_end = min(prev.end_ms, curr.end_ms)
                time_overlap = inter_end - inter_start

                if time_overlap >= -100.0 and _masks_match_for_overlap(
                    prev.peak_mask, prev.peak_pixels, curr.peak_mask, curr.peak_pixels
                ):
                    matched_idx = i
                    break

            if matched_idx is not None:
                prev = accepted[matched_idx]
                use_curr = (curr.peak_pixels > prev.peak_pixels) or (
                    curr.peak_pixels == prev.peak_pixels and curr.peak_score >= prev.peak_score
                )
                winner = curr if use_curr else prev
                accepted[matched_idx] = PeakEvent(
                    zone_idx=prev.zone_idx,
                    start_ms=min(prev.start_ms, curr.start_ms),
                    end_ms=max(prev.end_ms, curr.end_ms),
                    peak_ms=winner.peak_ms,
                    peak_pixels=winner.peak_pixels,
                    peak_score=winner.peak_score,
                    peak_frame_bgr=winner.peak_frame_bgr,
                    peak_mask=winner.peak_mask,
                    chunk_idx=max(prev.chunk_idx, curr.chunk_idx),
                )
            else:
                accepted.append(curr)

        merged_all.extend(accepted)

    merged_all.sort(key=lambda e: (e.zone_idx, e.start_ms, e.end_ms))
    return merged_all


def _build_chunk_windows(
    start_ms: float,
    end_ms: float,
    chunk_duration_ms: float,
    overlap_ms: float,
) -> list[tuple[float, float]]:
    """Partition [start_ms, end_ms] into chunks with symmetric overlap around each cut point."""
    total_ms = end_ms - start_ms
    if total_ms <= 0 or chunk_duration_ms <= 0 or total_ms <= chunk_duration_ms:
        return [(start_ms, end_ms)]

    half_overlap = max(0.0, overlap_ms / 2.0)
    windows: list[tuple[float, float]] = []
    cursor = start_ms

    while cursor < end_ms:
        core_end = min(end_ms, cursor + chunk_duration_ms)
        # Avoid tiny trailing slivers smaller than overlap by folding them into the previous chunk.
        if end_ms - core_end < max(overlap_ms, 1000.0):
            core_end = end_ms

        win_start = start_ms if cursor == start_ms else max(start_ms, cursor - half_overlap)
        win_end = end_ms if core_end == end_ms else min(end_ms, core_end + half_overlap)
        windows.append((win_start, win_end))

        if core_end >= end_ms:
            break
        cursor = core_end

    return windows


def extract_peak_events(
    video_path: str,
    zones_coded: list[tuple[int, int, int, int]],
    vid_w: int,
    start_ms: float,
    end_ms: float | None,
    start_time_offset_ms: float = 0.0,
    duration_ms: float = 0.0,
    bright_thresh: int = 195,
    invert: bool = False,
    use_tophat: bool = False,
    min_dur_ms: float = 150.0,
    min_pixels: int = 35,
    workers: int | None = None,
    skip_nonref: bool = True,
    chunk_duration_sec: float = 360.0,
    overlap_sec: float = 6.0,
    progress_callback: Callable[[float, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[PeakEvent], int]:
    """Run Peak-State extraction across a video, using multiprocessing chunking when beneficial.

    Args:
        video_path: Path to the input video file.
        zones_coded: List of (x1, y1, x2, y2) crop boxes in coded frame coordinates.
        vid_w: Display width of the video (for Top-Hat kernel sizing).
        start_ms: Inclusive start timestamp in container PTS milliseconds.
        end_ms: Optional inclusive end timestamp in container PTS milliseconds.
        start_time_offset_ms: Container start time offset in milliseconds.
        duration_ms: Total video duration in milliseconds (from container metadata).
        bright_thresh: Text brightness threshold (0-255).
        invert: True for dark text on bright background.
        use_tophat: True to enable Top-Hat / Black-Hat morphological suppression.
        min_dur_ms: Minimum subtitle duration in milliseconds.
        min_pixels: Minimum active text pixel count.
        workers: Number of parallel worker processes (None -> auto based on CPU count).
        skip_nonref: Skip non-reference (B) frames during decode for 2x-3.5x speedup.
        chunk_duration_sec: Target chunk length in seconds for multiprocessing.
        overlap_sec: Overlap width in seconds across chunk boundaries (default 6s).
        progress_callback: Optional callback(current_pts_ms, frames_processed).
        cancel_event: Optional threading.Event to abort extraction.

    Returns:
        (merged_events, total_frames_decoded)
    """
    if not zones_coded:
        return [], 0

    if workers is None or workers <= 0:
        workers = max(1, min(4, os.cpu_count() or 1))

    eff_end_ms: float
    if end_ms is not None:
        eff_end_ms = end_ms
    elif duration_ms > 0:
        eff_end_ms = start_time_offset_ms + duration_ms + 1000.0
    else:
        eff_end_ms = float("inf")

    can_chunk = (
        workers > 1
        and eff_end_ms != float("inf")
        and (eff_end_ms - start_ms) > chunk_duration_sec * 1000.0
    )

    if not can_chunk:
        job = _ChunkJob(
            video_path=video_path,
            chunk_idx=0,
            win_start_ms=start_ms,
            win_end_ms=eff_end_ms,
            start_time_offset_ms=start_time_offset_ms,
            zones_coded=zones_coded,
            vid_w=vid_w,
            bright_thresh=bright_thresh,
            invert=invert,
            use_tophat=use_tophat,
            min_dur_ms=min_dur_ms,
            min_pixels=min_pixels,
            skip_nonref=skip_nonref,
        )
        try:
            events, frames_decoded, last_pts_ms = _process_chunk_once(
                job,
                skip_nonref=skip_nonref,
                allow_seek=True,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
        except KeyboardInterrupt:
            raise
        except Exception as first_err:
            # Safe CPU software fallback retry (disable NONREF skipping and seek).
            try:
                events, frames_decoded, last_pts_ms = _process_chunk_once(
                    job,
                    skip_nonref=False,
                    allow_seek=False,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
            except KeyboardInterrupt:
                raise
            except Exception as retry_err:
                raise RuntimeError(
                    f"Peak filter failed on video '{video_path}'. "
                    f"Initial error: {first_err}; retry error: {retry_err}"
                ) from retry_err

        if progress_callback is not None:
            progress_callback(last_pts_ms, frames_decoded)
        return events, frames_decoded

    windows = _build_chunk_windows(
        start_ms=start_ms,
        end_ms=eff_end_ms,
        chunk_duration_ms=chunk_duration_sec * 1000.0,
        overlap_ms=overlap_sec * 1000.0,
    )

    jobs = [
        _ChunkJob(
            video_path=video_path,
            chunk_idx=idx,
            win_start_ms=w_start,
            win_end_ms=w_end,
            start_time_offset_ms=start_time_offset_ms,
            zones_coded=zones_coded,
            vid_w=vid_w,
            bright_thresh=bright_thresh,
            invert=invert,
            use_tophat=use_tophat,
            min_dur_ms=min_dur_ms,
            min_pixels=min_pixels,
            skip_nonref=skip_nonref,
        )
        for idx, (w_start, w_end) in enumerate(windows)
    ]

    actual_workers = min(workers, len(jobs))
    all_events: list[PeakEvent] = []
    total_frames = 0
    completed_chunks = 0
    total_chunks = len(jobs)
    total_span_ms = max(1.0, eff_end_ms - start_ms)

    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=actual_workers, mp_context=mp_ctx) as executor:
        future_to_job = {executor.submit(_run_chunk_worker, job): job for job in jobs}
        try:
            for future in concurrent.futures.as_completed(future_to_job):
                if cancel_event is not None and cancel_event.is_set():
                    for f in future_to_job:
                        f.cancel()
                    raise KeyboardInterrupt("Peak filter cancelled.")

                # Propagate any worker error explicitly (never silently drop chunks).
                _, chunk_events, chunk_frames, _ = future.result()
                all_events.extend(chunk_events)
                total_frames += chunk_frames
                completed_chunks += 1

                if progress_callback is not None:
                    approx_pts_ms = start_ms + (completed_chunks / total_chunks) * total_span_ms
                    progress_callback(min(eff_end_ms, approx_pts_ms), total_frames)
        except Exception:
            for f in future_to_job:
                f.cancel()
            raise

    merged = merge_chunk_events(all_events)
    return merged, total_frames
