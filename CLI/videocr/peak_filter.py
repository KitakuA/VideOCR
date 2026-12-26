from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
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

_CODEC_TO_CUVID: dict[str, str] = {
    "av1": "av1_cuvid",
    "libdav1d": "av1_cuvid",
    "libaom-av1": "av1_cuvid",
    "h264": "h264_cuvid",
    "hevc": "hevc_cuvid",
    "h265": "hevc_cuvid",
    "vp9": "vp9_cuvid",
    "libvpx-vp9": "vp9_cuvid",
}

_DILATE_KERNEL_3X3: NDArray[np.uint8] = np.ones((3, 3), dtype=np.uint8)

_STATE_IDLE = 0
_STATE_ACTIVE = 1
_STATE_FADING_OUT = 2


@dataclass
class _CuvidConfig:
    codec_name: str
    crop_expr: str
    offset_x: int
    offset_y: int
    expected_w: int
    expected_h: int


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


@dataclass
class PeakFilterStats:
    """Execution telemetry and stream diagnostics for Peak-State extraction."""

    codec_name: str = ""
    pix_fmt: str = ""
    fps: float = 0.0
    has_b_frames: int = 0
    workers_used: int = 1
    chunks_total: int = 1
    frames_decoded: int = 0
    frames_evaluated: int = 0
    y_gate_skipped: int = 0
    events_emitted: int = 0
    retry_stage1_count: int = 0
    retry_stage2_count: int = 0
    sample_fps: float = 15.0
    gpu_decoder: str = ""
    gpu_chunks: int = 0
    cpu_chunks: int = 0
    warnings: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0


def _compute_cuvid_crop(
    coded_w: int,
    coded_h: int,
    zones_coded: list[tuple[int, int, int, int]],
) -> tuple[str, int, int, int, int]:
    """Compute CUVID hardware crop=(top)x(bottom)x(left)x(right) covering the union of all crop zones."""
    if coded_w <= 0 or coded_h <= 0 or not zones_coded:
        return "", 0, 0, coded_w, coded_h

    ux1 = max(0, min(coded_w, min(z[0] for z in zones_coded)))
    uy1 = max(0, min(coded_h, min(z[1] for z in zones_coded)))
    ux2 = max(0, min(coded_w, max(z[2] for z in zones_coded)))
    uy2 = max(0, min(coded_h, max(z[3] for z in zones_coded)))

    crop_left = max(0, ux1 & ~1)
    crop_top = max(0, uy1 & ~1)
    crop_right = max(0, (coded_w - ux2) & ~1)
    crop_bottom = max(0, (coded_h - uy2) & ~1)
    out_w = coded_w - crop_left - crop_right
    out_h = coded_h - crop_top - crop_bottom

    if out_w >= 64 and out_h >= 64 and (crop_top + crop_bottom + crop_left + crop_right) > 0:
        return f"{crop_top}x{crop_bottom}x{crop_left}x{crop_right}", crop_left, crop_top, out_w, out_h
    return "", 0, 0, coded_w, coded_h


def _probe_cuvid_decoder(
    video_path: str,
    zones_coded: list[tuple[int, int, int, int]],
) -> tuple[_CuvidConfig | None, str]:
    """Probe whether an NVIDIA CUVID decoder can open and decode a frame from the video."""
    try:
        with av.open(video_path) as probe_container:
            if not probe_container.streams.video:
                return None, "No video stream found"
            stream = probe_container.streams.video[0]
            raw_codec = str(getattr(stream.codec_context, "name", "") or "").lower()
            stream_w = int(stream.width)
            stream_h = int(stream.height)
    except Exception as exc:
        return None, f"Failed to inspect video stream: {exc}"

    cuvid_name = _CODEC_TO_CUVID.get(raw_codec)
    if cuvid_name is None or cuvid_name not in av.codecs_available:
        return None, f"No available CUVID decoder for '{raw_codec}'"

    crop_expr, off_x, off_y, exp_w, exp_h = _compute_cuvid_crop(stream_w, stream_h, zones_coded)

    def _try_open_decode(use_crop: str) -> tuple[int, int] | None:
        with av.open(video_path) as c:
            s = c.streams.video[0]
            cc: Any = av.CodecContext.create(cuvid_name, "r")
            cc.width = s.codec_context.width
            cc.height = s.codec_context.height
            if s.codec_context.extradata is not None:
                cc.extradata = s.codec_context.extradata
            cc.pkt_timebase = s.time_base
            if use_crop:
                cc.options = {"crop": use_crop}
            cc.open()

            pkt_count = 0
            for pkt in c.demux(s):
                if pkt.dts is None:
                    continue
                pkt_count += 1
                for frame in cc.decode(pkt):
                    return int(frame.width), int(frame.height)
                if pkt_count >= 120:
                    break
            for frame in cc.decode(None):
                return int(frame.width), int(frame.height)
        return None

    try:
        dims = _try_open_decode(crop_expr)
        if dims == (exp_w, exp_h):
            return _CuvidConfig(cuvid_name, crop_expr, off_x, off_y, exp_w, exp_h), ""
        if dims == (stream_w, stream_h):
            return _CuvidConfig(cuvid_name, "", 0, 0, stream_w, stream_h), ""
        if crop_expr:
            dims_nocrop = _try_open_decode("")
            if dims_nocrop == (stream_w, stream_h):
                return _CuvidConfig(cuvid_name, "", 0, 0, stream_w, stream_h), ""
            return None, f"{cuvid_name} returned unexpected dimensions {dims} (no-crop: {dims_nocrop})"
        return None, f"{cuvid_name} did not yield a valid frame (dims={dims})"
    except Exception as first_exc:
        if crop_expr:
            try:
                dims_nocrop = _try_open_decode("")
                if dims_nocrop == (stream_w, stream_h):
                    return _CuvidConfig(cuvid_name, "", 0, 0, stream_w, stream_h), ""
            except Exception as second_exc:
                return None, f"{cuvid_name} unavailable: {first_exc} (no-crop retry: {second_exc})"
        return None, f"{cuvid_name} unavailable: {first_exc}"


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


def _apply_frame_color_props(frame: av.VideoFrame, colorspace: int, color_range: int) -> None:
    """Safely assign colorspace and color_range metadata onto a PyAV VideoFrame."""
    try:
        if colorspace:
            frame.colorspace = colorspace
    except Exception:
        pass
    try:
        if color_range:
            frame.color_range = color_range
    except Exception:
        pass


def extract_bgr_roi(
    frame: av.VideoFrame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    exact_color: bool = False,
    fallback_colorspace: int = 0,
    fallback_color_range: int = 0,
) -> NDArray[np.uint8]:
    """Extract a BGR24 ROI from a PyAV VideoFrame with bit-exact colorspace handling.

    When exact_color is False, crops full-resolution yuv420p/yuvj420p or nv12 planes
    into a small PyAV VideoFrame and runs libswscale on the ROI only, inheriting
    colorspace/color_range (e.g., BT.709 TV-range) so masks match full-frame bgr24.
    Full-frame ROIs (such as GPU-cropped CUVID frames) convert directly.
    """
    fw = frame.width
    fh = frame.height
    cx1 = max(0, min(fw, x1))
    cy1 = max(0, min(fh, y1))
    cx2 = max(0, min(fw, x2))
    cy2 = max(0, min(fh, y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return np.zeros((0, 0, 3), dtype=np.uint8)

    frame_cs = int(getattr(frame, "colorspace", 0) or 0) or fallback_colorspace
    frame_cr = int(getattr(frame, "color_range", 0) or 0) or fallback_color_range

    if cx1 == 0 and cy1 == 0 and cx2 == fw and cy2 == fh:
        if int(getattr(frame, "colorspace", 0) or 0) == 0 and frame_cs:
            _apply_frame_color_props(frame, frame_cs, 0)
        if int(getattr(frame, "color_range", 0) or 0) == 0 and frame_cr:
            _apply_frame_color_props(frame, 0, frame_cr)
        return np.ascontiguousarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)

    if not exact_color:
        fmt = frame.format.name
        even_w = fw & ~1
        even_h = fh & ~1
        x1e = cx1 & ~1
        y1e = cy1 & ~1
        x2e = min(even_w, (cx2 + 1) & ~1)
        y2e = min(even_h, (cy2 + 1) & ~1)

        if cx2 <= even_w and cy2 <= even_h and x2e - x1e >= 2 and y2e - y1e >= 2:
            rw = x2e - x1e
            rh = y2e - y1e
            if fmt in ("yuv420p", "yuvj420p") and len(frame.planes) >= 3:
                y_full = np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(fh, frame.planes[0].line_size)[:, :fw]
                u_full = np.frombuffer(frame.planes[1], dtype=np.uint8).reshape(fh // 2, frame.planes[1].line_size)[:, : fw // 2]
                v_full = np.frombuffer(frame.planes[2], dtype=np.uint8).reshape(fh // 2, frame.planes[2].line_size)[:, : fw // 2]
                sub = av.VideoFrame(rw, rh, fmt)
                _apply_frame_color_props(sub, frame_cs, frame_cr)
                sy = np.frombuffer(sub.planes[0], dtype=np.uint8).reshape(rh, sub.planes[0].line_size)
                su = np.frombuffer(sub.planes[1], dtype=np.uint8).reshape(rh // 2, sub.planes[1].line_size)
                sv = np.frombuffer(sub.planes[2], dtype=np.uint8).reshape(rh // 2, sub.planes[2].line_size)
                sy[:, :rw] = y_full[y1e:y2e, x1e:x2e]
                su[:, : rw // 2] = u_full[y1e // 2 : y2e // 2, x1e // 2 : x2e // 2]
                sv[:, : rw // 2] = v_full[y1e // 2 : y2e // 2, x1e // 2 : x2e // 2]
                bgr_even: NDArray[np.uint8] = np.asarray(sub.to_ndarray(format="bgr24"), dtype=np.uint8)
                return np.ascontiguousarray(bgr_even[cy1 - y1e : cy2 - y1e, cx1 - x1e : cx2 - x1e], dtype=np.uint8)

            if fmt == "nv12" and len(frame.planes) >= 2:
                y_full = np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(fh, frame.planes[0].line_size)[:, :fw]
                uv_full = np.frombuffer(frame.planes[1], dtype=np.uint8).reshape(fh // 2, frame.planes[1].line_size)[:, :fw]
                sub = av.VideoFrame(rw, rh, "nv12")
                _apply_frame_color_props(sub, frame_cs, frame_cr)
                sy = np.frombuffer(sub.planes[0], dtype=np.uint8).reshape(rh, sub.planes[0].line_size)
                suv = np.frombuffer(sub.planes[1], dtype=np.uint8).reshape(rh // 2, sub.planes[1].line_size)
                sy[:, :rw] = y_full[y1e:y2e, x1e:x2e]
                suv[:, :rw] = uv_full[y1e // 2 : y2e // 2, x1e:x2e]
                bgr_even = np.asarray(sub.to_ndarray(format="bgr24"), dtype=np.uint8)
                return np.ascontiguousarray(bgr_even[cy1 - y1e : cy2 - y1e, cx1 - x1e : cx2 - x1e], dtype=np.uint8)

    if int(getattr(frame, "colorspace", 0) or 0) == 0 and frame_cs:
        _apply_frame_color_props(frame, frame_cs, 0)
    if int(getattr(frame, "color_range", 0) or 0) == 0 and frame_cr:
        _apply_frame_color_props(frame, 0, frame_cr)
    bgr_full: NDArray[np.uint8] = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
    return np.ascontiguousarray(bgr_full[cy1:cy2, cx1:cx2])


def _passes_y_plane_gate(
    frame: av.VideoFrame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bright_thresh: int,
    invert: bool,
    min_pixels: int,
) -> bool:
    """Fast full-res luma pre-check before Top-Hat BGR conversion; 0% false rejects for TV & Full range."""
    if frame.format.name not in _ZERO_COPY_LUMA_FORMATS:
        return True
    thresh = max(0, min(255, int(bright_thresh)))
    if thresh == 0:
        return True
    y_roi = extract_luma_roi(frame, x1, y1, x2, y2)
    if y_roi.size == 0:
        return False
    if not invert:
        tv_lower = int(16 + (219.0 / 255.0) * thresh)
        gate_t = max(0, min(thresh, tv_lower) - 4)
        if gate_t == 0:
            return True
        _, gate_mask = cv2.threshold(y_roi, gate_t - 1, 255, cv2.THRESH_BINARY)
    else:
        dark_upper_full = 255 - thresh
        tv_upper = int(math.ceil(16 + (219.0 / 255.0) * dark_upper_full))
        gate_t = min(255, max(dark_upper_full, tv_upper) + 4)
        if gate_t >= 255:
            return True
        _, gate_mask = cv2.threshold(y_roi, gate_t, 255, cv2.THRESH_BINARY_INV)
    return int(cv2.countNonZero(gate_mask)) >= min_pixels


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

        if self.state == _STATE_FADING_OUT:
            if px < self.min_pixels:
                return False
            assert self.fade_ref_dilated is not None
            new_px = int(cv2.countNonZero(cv2.subtract(mask, self.fade_ref_dilated)))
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
    sample_fps: float = 15.0


def _process_chunk_once(
    job: _ChunkJob,
    skip_nonref: bool,
    allow_seek: bool,
    progress_callback: Callable[[float, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    seek_backoff_ms: float = 500.0,
    cuvid_config: _CuvidConfig | None = None,
) -> tuple[list[PeakEvent], int, float, dict[str, Any]]:
    """Decode and run the Peak-State machine on a single time chunk."""
    events: list[PeakEvent] = []
    if cuvid_config is not None:
        active_zones = [
            (
                x1 - cuvid_config.offset_x,
                y1 - cuvid_config.offset_y,
                x2 - cuvid_config.offset_x,
                y2 - cuvid_config.offset_y,
            )
            for (x1, y1, x2, y2) in job.zones_coded
        ]
    else:
        active_zones = job.zones_coded

    num_zones = len(active_zones)
    machines = [
        PeakStateMachine(
            zone_idx=z_idx,
            min_pixels=job.min_pixels,
            min_dur_ms=job.min_dur_ms,
            chunk_idx=job.chunk_idx,
        )
        for z_idx in range(num_zones)
    ]

    eff_sample_fps = max(0.0, min(60.0, float(job.sample_fps)))
    sample_step_ms = max(0.0, (1000.0 / eff_sample_fps) - 1.5) if eff_sample_fps > 0.0 else 0.0
    coarse_step_ms = min(150.0, max(1.0, job.min_dur_ms / 3.0))
    frames_decoded = 0
    frames_evaluated = 0
    y_gate_skipped = 0
    last_pts_ms = job.win_start_ms
    last_eval_ms: float | None = None
    last_coarse_ms: float | None = None
    ring_buf: list[tuple[float, av.VideoFrame]] = []
    stream_colorspace = 0
    stream_color_range = 0

    def eval_zone(frame: av.VideoFrame, z_idx: int) -> tuple[NDArray[np.uint8], int, int, Any]:
        nonlocal frames_evaluated, y_gate_skipped
        frames_evaluated += 1
        x1, y1, x2, y2 = active_zones[z_idx]
        if job.use_tophat:
            if not _passes_y_plane_gate(
                frame,
                x1,
                y1,
                x2,
                y2,
                job.bright_thresh,
                job.invert,
                job.min_pixels,
            ):
                y_gate_skipped += 1
                return np.zeros((max(0, y2 - y1), max(0, x2 - x1)), dtype=np.uint8), 0, 0, frame

            bgr_roi = extract_bgr_roi(
                frame,
                x1,
                y1,
                x2,
                y2,
                exact_color=False,
                fallback_colorspace=stream_colorspace,
                fallback_color_range=stream_color_range,
            )
            mask, px, score = compute_mask_and_score(
                bgr_roi,
                bright_thresh=job.bright_thresh,
                invert=job.invert,
                use_tophat=True,
                vid_w=job.vid_w,
            )
            return mask, px, score, frame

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
        x1, y1, x2, y2 = active_zones[z_idx]

        def _capture(frame_ref: Any) -> NDArray[np.uint8]:
            if isinstance(frame_ref, np.ndarray):
                return np.ascontiguousarray(frame_ref, dtype=np.uint8)
            return extract_bgr_roi(
                frame_ref,
                x1,
                y1,
                x2,
                y2,
                exact_color=True,
                fallback_colorspace=stream_colorspace,
                fallback_color_range=stream_color_range,
            )

        return _capture

    capturers = [make_capturer(z_idx) for z_idx in range(num_zones)]

    codec_name = ""
    pix_fmt = ""
    has_b_frames = 0
    fps = 0.0

    with av.open(job.video_path) as container:
        stream = container.streams.video[0]
        stream_colorspace = int(getattr(stream.codec_context, "colorspace", 0) or 0)
        stream_color_range = int(getattr(stream.codec_context, "color_range", 0) or 0)
        codec_name = str(getattr(stream.codec_context, "name", "") or "")
        pix_fmt = str(getattr(stream.codec_context, "pix_fmt", "") or "")
        has_b_frames = int(getattr(stream.codec_context, "has_b_frames", 0) or 0)

        if cuvid_config is None:
            stream.codec_context.thread_count = 1
            if skip_nonref:
                stream.codec_context.skip_frame = "NONREF"

        if stream.time_base is None:
            raise RuntimeError("Video stream has no time_base.")
        time_base_ms = float(stream.time_base) * 1000.0

        avg_rate = stream.average_rate or stream.guessed_rate
        fps = float(avg_rate) if avg_rate and float(avg_rate) > 0 else 0.0
        fallback_step_ms = (1000.0 / fps) if fps > 0 else (1000.0 / 30.0)

        if allow_seek and job.win_start_ms > job.start_time_offset_ms + 50.0:
            seek_ms = max(job.start_time_offset_ms, job.win_start_ms - seek_backoff_ms)
            target_pts = int(seek_ms / time_base_ms)
            container.seek(target_pts, stream=stream)

        def _iter_decoded_frames() -> Iterator[av.VideoFrame]:
            if cuvid_config is None:
                yield from container.decode(stream)
                return

            cc: Any = av.CodecContext.create(cuvid_config.codec_name, "r")
            cc.width = stream.codec_context.width
            cc.height = stream.codec_context.height
            if stream.codec_context.extradata is not None:
                cc.extradata = stream.codec_context.extradata
            cc.pkt_timebase = stream.time_base
            if cuvid_config.crop_expr:
                cc.options = {"crop": cuvid_config.crop_expr}
            cc.open()

            checked_dims = False
            for pkt in container.demux(stream):
                if pkt.dts is None:
                    continue
                for dec_frame in cc.decode(pkt):
                    if not checked_dims:
                        checked_dims = True
                        if dec_frame.width != cuvid_config.expected_w or dec_frame.height != cuvid_config.expected_h:
                            raise RuntimeError(
                                f"CUVID decoder '{cuvid_config.codec_name}' produced "
                                f"{dec_frame.width}x{dec_frame.height}, expected "
                                f"{cuvid_config.expected_w}x{cuvid_config.expected_h}"
                            )
                    yield dec_frame
            for dec_frame in cc.decode(None):
                if not checked_dims:
                    checked_dims = True
                    if dec_frame.width != cuvid_config.expected_w or dec_frame.height != cuvid_config.expected_h:
                        raise RuntimeError(
                            f"CUVID decoder '{cuvid_config.codec_name}' produced "
                            f"{dec_frame.width}x{dec_frame.height}, expected "
                            f"{cuvid_config.expected_w}x{cuvid_config.expected_h}"
                        )
                yield dec_frame

        for frame in _iter_decoded_frames():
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

            # Fixed-cadence sampling mode (default 15 fps, no ring-buffer replay).
            if eff_sample_fps > 0.0:
                if last_eval_ms is not None and (pts_ms - last_eval_ms) < sample_step_ms:
                    continue
                last_eval_ms = pts_ms
                for z_idx in range(num_zones):
                    c_mask, c_px, c_score, c_ref = eval_zone(frame, z_idx)
                    ev = machines[z_idx].process_frame(pts_ms, c_mask, c_px, c_score, c_ref, capturers[z_idx])
                    if ev is not None:
                        events.append(ev)
                continue

            # Exact mode (sample_fps == 0): PTS-based Coarse-to-Fine with ring-buffer backtracking.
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

        # Replay any trailing buffered frames in exact mode so end timestamps stay precise.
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

    chunk_meta: dict[str, Any] = {
        "codec_name": codec_name,
        "pix_fmt": pix_fmt,
        "fps": fps,
        "has_b_frames": has_b_frames,
        "frames_evaluated": frames_evaluated,
        "y_gate_skipped": y_gate_skipped,
    }
    return events, frames_decoded, last_pts_ms, chunk_meta


def _execute_chunk_with_retries(
    job: _ChunkJob,
    progress_callback: Callable[[float, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    emit_to_stderr: bool = True,
    cuvid_config: _CuvidConfig | None = None,
) -> tuple[list[PeakEvent], int, float, dict[str, Any], int, int, list[str], str]:
    """Run a chunk with logged two-stage retry (CUVID falls back to CPU) before failing loudly."""
    will_seek = job.win_start_ms > job.start_time_offset_ms + 50.0
    retry_stage1 = 0
    retry_stage2 = 0
    warnings: list[str] = []

    def _warn(msg: str) -> None:
        warnings.append(msg)
        if emit_to_stderr:
            print(msg, file=sys.stderr, flush=True)

    try:
        events, frames_decoded, last_pts_ms, chunk_meta = _process_chunk_once(
            job,
            skip_nonref=job.skip_nonref,
            allow_seek=True,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            seek_backoff_ms=500.0,
            cuvid_config=cuvid_config,
        )
        backend_used = "gpu" if cuvid_config is not None else "cpu"
        return events, frames_decoded, last_pts_ms, chunk_meta, retry_stage1, retry_stage2, warnings, backend_used
    except KeyboardInterrupt:
        raise
    except Exception as err1:
        if not (job.skip_nonref or will_seek or cuvid_config is not None):
            raise RuntimeError(
                f"Peak filter failed on chunk {job.chunk_idx} "
                f"[{job.win_start_ms:.0f}ms, {job.win_end_ms:.0f}ms]: {err1}"
            ) from err1

        retry_stage1 += 1
        src_desc = f"CUVID {cuvid_config.codec_name}" if cuvid_config is not None else f"CPU skip_nonref={job.skip_nonref}"
        _warn(
            f"[PeakFilter Warning] Chunk {job.chunk_idx} "
            f"[{job.win_start_ms:.0f}ms, {job.win_end_ms:.0f}ms] failed "
            f"({src_desc}, seek_backoff=500ms): {err1}. "
            "Retrying stage 1 on CPU with skip_nonref=False, allow_seek=True, seek_backoff=3000ms..."
        )
        try:
            events, frames_decoded, last_pts_ms, chunk_meta = _process_chunk_once(
                job,
                skip_nonref=False,
                allow_seek=True,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
                seek_backoff_ms=3000.0,
                cuvid_config=None,
            )
            return events, frames_decoded, last_pts_ms, chunk_meta, retry_stage1, retry_stage2, warnings, "cpu"
        except KeyboardInterrupt:
            raise
        except Exception as err2:
            if not will_seek:
                raise RuntimeError(
                    f"Peak filter failed on chunk {job.chunk_idx} "
                    f"[{job.win_start_ms:.0f}ms, {job.win_end_ms:.0f}ms]. "
                    f"Initial error: {err1}; stage 1 retry error: {err2}"
                ) from err2

            retry_stage2 += 1
            _warn(
                f"[PeakFilter WARNING] Chunk {job.chunk_idx} "
                f"[{job.win_start_ms:.0f}ms, {job.win_end_ms:.0f}ms] stage 1 retry failed: {err2}. "
                "Falling back to allow_seek=False (FULL DECODE FROM START OF FILE) — this may be very slow!"
            )
            try:
                events, frames_decoded, last_pts_ms, chunk_meta = _process_chunk_once(
                    job,
                    skip_nonref=False,
                    allow_seek=False,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                    cuvid_config=None,
                )
                return events, frames_decoded, last_pts_ms, chunk_meta, retry_stage1, retry_stage2, warnings, "cpu"
            except KeyboardInterrupt:
                raise
            except Exception as err3:
                raise RuntimeError(
                    f"Peak filter failed on chunk {job.chunk_idx} "
                    f"[{job.win_start_ms:.0f}ms, {job.win_end_ms:.0f}ms]. "
                    f"Initial error: {err1}; stage 1 retry error: {err2}; stage 2 retry error: {err3}"
                ) from err3


def _run_chunk_worker(
    job: _ChunkJob,
) -> tuple[int, list[PeakEvent], int, float, dict[str, Any], int, int, list[str], str]:
    """Top-level worker entry point for ProcessPoolExecutor with single-threaded OpenCV and safe retry."""
    cv2.setNumThreads(1)
    events, frames_decoded, last_pts_ms, chunk_meta, r1, r2, warnings, backend_used = _execute_chunk_with_retries(
        job,
        emit_to_stderr=False,
        cuvid_config=None,
    )
    return job.chunk_idx, events, frames_decoded, last_pts_ms, chunk_meta, r1, r2, warnings, backend_used


def _hybrid_queue_worker(
    job_queue: Any,
    result_queue: Any,
    mp_cancel: Any,
    cuvid_config: _CuvidConfig | None,
) -> None:
    """Shared work-stealing queue worker for hybrid CPU + CUVID GPU multiprocessing."""
    cv2.setNumThreads(1)
    while True:
        if mp_cancel.is_set():
            break
        job: _ChunkJob | None = job_queue.get()
        if job is None:
            break
        if mp_cancel.is_set():
            break
        try:
            events, frames_decoded, last_pts_ms, chunk_meta, r1, r2, warnings, backend_used = _execute_chunk_with_retries(
                job,
                emit_to_stderr=False,
                cuvid_config=cuvid_config,
            )
            result_queue.put((
                "ok",
                job.chunk_idx,
                events,
                frames_decoded,
                last_pts_ms,
                chunk_meta,
                r1,
                r2,
                warnings,
                backend_used,
            ))
        except KeyboardInterrupt:
            break
        except Exception as exc:
            result_queue.put(("err", job.chunk_idx, f"{type(exc).__name__}: {exc}"))
            break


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
    chunk_duration_sec: float = 150.0,
    overlap_sec: float = 6.0,
    progress_callback: Callable[[float, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    stats_out: PeakFilterStats | None = None,
    sample_fps: float = 15.0,
    use_gpu_decode: bool = False,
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
        workers: Number of parallel CPU worker processes (None -> auto based on CPU count).
        skip_nonref: Skip non-reference (B) frames during CPU decode.
        chunk_duration_sec: Target chunk length in seconds for multiprocessing (default 150s).
        overlap_sec: Overlap width in seconds across chunk boundaries (default 6s).
        progress_callback: Optional callback(current_pts_ms, frames_processed).
        cancel_event: Optional threading.Event to abort extraction.
        stats_out: Optional PeakFilterStats object populated with diagnostics and timings.
        sample_fps: Fixed sampling rate in fps (1..60, default 15); 0 = exact frame backtracking.
        use_gpu_decode: When True, probes NVIDIA CUVID and adds a GPU worker alongside CPU workers.

    Returns:
        (merged_events, total_frames_decoded)
    """
    t0 = time.perf_counter()
    sample_fps = max(0.0, min(60.0, float(sample_fps)))
    if stats_out is not None:
        stats_out.sample_fps = sample_fps

    if not zones_coded:
        if stats_out is not None:
            stats_out.workers_used = 0
            stats_out.chunks_total = 0
            stats_out.elapsed_sec = time.perf_counter() - t0
        return [], 0

    if workers is None or workers <= 0:
        cpu_cnt = os.cpu_count() or 1
        workers = max(1, min(8, cpu_cnt // 2 if cpu_cnt >= 8 else cpu_cnt))

    cuvid_config: _CuvidConfig | None = None
    if use_gpu_decode:
        cuvid_config, probe_reason = _probe_cuvid_decoder(video_path, zones_coded)
        if cuvid_config is None:
            print(f"[PeakFilter] GPU CUVID decode unavailable ({probe_reason}); running on CPU.", flush=True)
        else:
            print(
                f"[PeakFilter] GPU CUVID hybrid enabled: {cuvid_config.codec_name} "
                f"(crop={cuvid_config.crop_expr or 'none'})",
                flush=True,
            )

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

    def _merge_chunk_meta(meta: dict[str, Any]) -> None:
        if stats_out is None:
            return
        if not stats_out.codec_name and meta.get("codec_name"):
            stats_out.codec_name = str(meta["codec_name"])
        if not stats_out.pix_fmt and meta.get("pix_fmt"):
            stats_out.pix_fmt = str(meta["pix_fmt"])
        if stats_out.fps <= 0.0 and float(meta.get("fps", 0.0)) > 0.0:
            stats_out.fps = float(meta["fps"])
        if int(meta.get("has_b_frames", 0)) > stats_out.has_b_frames:
            stats_out.has_b_frames = int(meta["has_b_frames"])
        stats_out.frames_evaluated += int(meta.get("frames_evaluated", 0))
        stats_out.y_gate_skipped += int(meta.get("y_gate_skipped", 0))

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
            sample_fps=sample_fps,
        )
        events, frames_decoded, last_pts_ms, chunk_meta, r1, r2, warnings, backend_used = _execute_chunk_with_retries(
            job,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            emit_to_stderr=True,
            cuvid_config=cuvid_config,
        )

        if stats_out is not None:
            stats_out.workers_used = 1
            stats_out.chunks_total = 1
            stats_out.frames_decoded = frames_decoded
            stats_out.events_emitted = len(events)
            stats_out.retry_stage1_count = r1
            stats_out.retry_stage2_count = r2
            stats_out.gpu_chunks = 1 if backend_used == "gpu" else 0
            stats_out.cpu_chunks = 1 if backend_used == "cpu" else 0
            stats_out.gpu_decoder = cuvid_config.codec_name if (backend_used == "gpu" and cuvid_config is not None) else ""
            stats_out.warnings.extend(warnings)
            _merge_chunk_meta(chunk_meta)
            stats_out.elapsed_sec = time.perf_counter() - t0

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
            sample_fps=sample_fps,
        )
        for idx, (w_start, w_end) in enumerate(windows)
    ]

    actual_workers = min(workers, len(jobs))
    all_events: list[PeakEvent] = []
    total_frames = 0
    completed_chunks = 0
    gpu_chunks = 0
    cpu_chunks = 0
    total_chunks = len(jobs)
    total_span_ms = max(1.0, eff_end_ms - start_ms)

    mp_ctx = multiprocessing.get_context("spawn")

    if cuvid_config is not None:
        job_queue: Any = mp_ctx.Queue()
        result_queue: Any = mp_ctx.Queue()
        mp_cancel: Any = mp_ctx.Event()
        total_procs = actual_workers + 1

        for job in jobs:
            job_queue.put(job)
        for _ in range(total_procs):
            job_queue.put(None)

        procs: list[Any] = [
            mp_ctx.Process(target=_hybrid_queue_worker, args=(job_queue, result_queue, mp_cancel, cuvid_config)),
            *[
                mp_ctx.Process(target=_hybrid_queue_worker, args=(job_queue, result_queue, mp_cancel, None))
                for _ in range(actual_workers)
            ],
        ]
        for proc in procs:
            proc.start()

        failed_or_cancelled = False
        try:
            while completed_chunks < total_chunks:
                if cancel_event is not None and cancel_event.is_set():
                    mp_cancel.set()
                    failed_or_cancelled = True
                    raise KeyboardInterrupt("Peak filter cancelled.")

                try:
                    msg = result_queue.get(timeout=0.5)
                except queue.Empty:
                    if not any(p.is_alive() for p in procs) and completed_chunks < total_chunks:
                        failed_or_cancelled = True
                        raise RuntimeError("Worker process terminated unexpectedly.") from None
                    continue

                if msg[0] == "err":
                    mp_cancel.set()
                    failed_or_cancelled = True
                    raise RuntimeError(f"Peak filter chunk {msg[1]} failed: {msg[2]}")

                _, _, chunk_events, chunk_frames, _, chunk_meta, r1, r2, chunk_warnings, backend_used = msg
                all_events.extend(chunk_events)
                total_frames += chunk_frames
                completed_chunks += 1
                if backend_used == "gpu":
                    gpu_chunks += 1
                else:
                    cpu_chunks += 1

                for w in chunk_warnings:
                    print(w, file=sys.stderr, flush=True)

                if stats_out is not None:
                    stats_out.retry_stage1_count += r1
                    stats_out.retry_stage2_count += r2
                    stats_out.warnings.extend(chunk_warnings)
                    _merge_chunk_meta(chunk_meta)

                if progress_callback is not None:
                    approx_pts_ms = start_ms + (completed_chunks / total_chunks) * total_span_ms
                    progress_callback(min(eff_end_ms, approx_pts_ms), total_frames)
        except Exception:
            failed_or_cancelled = True
            mp_cancel.set()
            raise
        finally:
            mp_cancel.set()
            for proc in procs:
                proc.join(timeout=3.0)
                if failed_or_cancelled and proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)

        merged = merge_chunk_events(all_events)
        if stats_out is not None:
            stats_out.workers_used = actual_workers
            stats_out.chunks_total = total_chunks
            stats_out.gpu_chunks = gpu_chunks
            stats_out.cpu_chunks = cpu_chunks
            stats_out.gpu_decoder = cuvid_config.codec_name
            stats_out.frames_decoded = total_frames
            stats_out.events_emitted = len(merged)
            stats_out.elapsed_sec = time.perf_counter() - t0
        return merged, total_frames

    with concurrent.futures.ProcessPoolExecutor(max_workers=actual_workers, mp_context=mp_ctx) as executor:
        future_to_job = {executor.submit(_run_chunk_worker, job): job for job in jobs}
        try:
            for future in concurrent.futures.as_completed(future_to_job):
                if cancel_event is not None and cancel_event.is_set():
                    for f in future_to_job:
                        f.cancel()
                    raise KeyboardInterrupt("Peak filter cancelled.")

                # Propagate any worker error explicitly (never silently drop chunks).
                _, chunk_events, chunk_frames, _, chunk_meta, r1, r2, chunk_warnings, backend_used = future.result()
                all_events.extend(chunk_events)
                total_frames += chunk_frames
                completed_chunks += 1
                if backend_used == "gpu":
                    gpu_chunks += 1
                else:
                    cpu_chunks += 1

                for w in chunk_warnings:
                    print(w, file=sys.stderr, flush=True)

                if stats_out is not None:
                    stats_out.retry_stage1_count += r1
                    stats_out.retry_stage2_count += r2
                    stats_out.warnings.extend(chunk_warnings)
                    _merge_chunk_meta(chunk_meta)

                if progress_callback is not None:
                    approx_pts_ms = start_ms + (completed_chunks / total_chunks) * total_span_ms
                    progress_callback(min(eff_end_ms, approx_pts_ms), total_frames)
        except Exception:
            for f in future_to_job:
                f.cancel()
            raise

    merged = merge_chunk_events(all_events)
    if stats_out is not None:
        stats_out.workers_used = actual_workers
        stats_out.chunks_total = total_chunks
        stats_out.gpu_chunks = gpu_chunks
        stats_out.cpu_chunks = cpu_chunks
        stats_out.frames_decoded = total_frames
        stats_out.events_emitted = len(merged)
        stats_out.elapsed_sec = time.perf_counter() - t0
    return merged, total_frames
