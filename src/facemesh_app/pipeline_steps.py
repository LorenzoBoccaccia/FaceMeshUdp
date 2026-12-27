"""
Pipeline steps for face processing.
Each step processes data and passes it to the next step in the pipeline.
"""

import logging
import math
import socket
import struct
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from .calibration import PERSON_AXES, CalibratedFaceAndGazeEvent, GazeModel
from .face_landmarker import FaceLandmarker
from .facemesh_dao import MM_PER_CM, FaceMeshEvent

logger = logging.getLogger(__name__)

BLINK_RECOVERY_RATIO = 0.95
EYE_OPENING_SETTLED_PER_SEC = 0.15
OPEN_WIDTH_WINDOW_MS = 330


class FaceMeshStep:
    """First pipeline step: Extract face mesh data from frames with the face landmarker."""

    _CONVERT_MAP = {
        "bgr": cv2.COLOR_BGR2RGB,
        "yuyv": cv2.COLOR_YUV2RGB_YUY2,
        "nv12": cv2.COLOR_YUV2RGB_NV12,
    }

    def __init__(self, face_landmarker: FaceLandmarker):
        self.face_landmarker = face_landmarker
        self._last_timestamp_ms: Optional[int] = None

    def receive_frame(
        self, frame, timestamp_ms: int, pixel_format: str = "bgr"
    ) -> Optional[FaceMeshEvent]:
        if frame is None:
            logger.warning("Received None frame in FaceMeshStep")
            return None

        try:
            if pixel_format == "rgb":
                frame_rgb = frame
            else:
                code = self._CONVERT_MAP.get(pixel_format, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.cvtColor(frame, code)

            ts = int(timestamp_ms)
            if self._last_timestamp_ms is not None and ts <= self._last_timestamp_ms:
                ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts

            return FaceMeshEvent(
                self.face_landmarker.track(frame_rgb, ts),
                image_size=(frame_rgb.shape[1], frame_rgb.shape[0]),
                ts=ts,
            )

        except Exception as e:
            logger.error(f"Error processing frame in FaceMeshStep: {e}")
            return None


class CalibrationAdapterStep:
    """Second pipeline step: Turn a face measurement into the gaze the calibration model derives from it."""

    def __init__(self, model: Optional[GazeModel] = None):
        self._model = model

    def set_model(self, model: GazeModel) -> None:
        self._model = model

    def receive_frame(
        self, frame: np.ndarray, face_mesh_event: Optional[FaceMeshEvent]
    ) -> Optional[CalibratedFaceAndGazeEvent]:
        """Calibrated gaze for the frame, or None without a calibration or a usable face."""
        if self._model is None:
            return None
        gaze = self._model.gaze(face_mesh_event)
        if gaze is None:
            return None
        return CalibratedFaceAndGazeEvent(face_mesh_event, self._model, gaze)


class BlinkRejectionStep:
    """Pipeline step: Withhold gaze while the eyelids close and reopen, when the iris reading is not gaze.

    A blink starts when the eye opening falls below the calibrated blink level and lasts until
    the lid is back near its open width before the blink, or, no longer below the blink level,
    has stopped reopening, which happens lower when the user looks down. The open width is the
    widest of the last open frames, so the closing lid cannot lower it. The lid is followed on
    every frame its opening is read, so a gaze that leaves the screen plane cannot hide a blink.
    """

    def __init__(self):
        self._blinking = False
        self._open_openings: Deque[Tuple[int, float]] = deque()
        self._previous: Optional[Tuple[int, float]] = None
        self._blink_level: Optional[float] = None

    def receive_frame(
        self,
        frame: np.ndarray,
        face_mesh_event: Optional[FaceMeshEvent],
        calibrated_event: Optional[CalibratedFaceAndGazeEvent],
    ) -> Optional[CalibratedFaceAndGazeEvent]:
        """The calibrated event, or None while the user is blinking or the eye opening cannot be judged."""
        if calibrated_event is not None:
            level = calibrated_event.model.blink_opening
            if not math.isfinite(level):
                return None
            self._blink_level = level
        opening = None if face_mesh_event is None else face_mesh_event.eye_opening
        blink_level = self._blink_level
        if blink_level is None or opening is None or not math.isfinite(opening):
            return None

        ts = face_mesh_event.ts
        previous = self._previous
        self._previous = (ts, opening)
        if self._blinking:
            reopened = (
                bool(self._open_openings)
                and opening >= blink_level
                and opening
                >= BLINK_RECOVERY_RATIO * max(entry[1] for entry in self._open_openings)
            )
            dt_s = None if previous is None else (ts - previous[0]) / 1000.0
            settled = (
                opening >= blink_level
                and dt_s is not None
                and dt_s > 0
                and 0.0 <= (opening - previous[1]) / dt_s <= EYE_OPENING_SETTLED_PER_SEC
            )
            self._blinking = not (reopened or settled)
        elif opening < blink_level:
            self._blinking = True
        if not self._blinking:
            self._open_openings.append((ts, opening))
            while (
                len(self._open_openings) > 1
                and self._open_openings[0][0] < ts - OPEN_WIDTH_WINDOW_MS
            ):
                self._open_openings.popleft()
        return None if self._blinking or calibrated_event is None else calibrated_event


@dataclass(frozen=True)
class GazeDirection:
    """Gaze direction handed to output steps, in degrees, opentrack axis convention."""

    yaw: float
    pitch: float


class GazeSmoothingStep:
    """Pipeline step: Steady the calibrated gaze with the mean of a trailing window of observed gaze.

    Movement within the threshold, measured against the calibrated eye noise, is treated as
    fixation jitter and averaged away. A reading that leaves the fixation waits outside the
    window for a second reading to confirm the shift, so a single spurious reading never moves
    the view. When the gaze leaves the current fixation for good, the earlier content of the
    window is kept only as its average, weighted as a short tail, and the window refills with
    new frames: the view moves from where it is straight toward the new fixation, without
    snapping and without turning back toward older fixations. Frames without a gaze reading,
    such as blinks, do not age the window, so the view resumes where it stopped. A held gaze
    settles exactly on its calibrated absolute direction within one window, so the view centre
    cannot drift.
    """

    def __init__(
        self,
        window_ms: int = 0,
        reset_window_ms: Optional[int] = None,
        reset_threshold_sigma: float = 3.0,
    ):
        """Initialize gaze smoothing step.

        Args:
            window_ms: Length of the averaging window in milliseconds of observed gaze;
                0 forwards the gaze raw
            reset_window_ms: Weight, in milliseconds, the earlier average keeps after a jump;
                None disables jumps
            reset_threshold_sigma: Distance from the current fixation, in multiples of the
                calibrated eye noise, that counts as leaving it
        """
        self.window_ms = window_ms
        self.reset_window_ms = reset_window_ms
        self.reset_threshold_sigma = reset_threshold_sigma
        self.jump_count = 0
        self._samples: Deque[List[float]] = deque()
        self._observed_ms = 0
        self._last_frame_ts: Optional[int] = None
        self._fixation_start = 0
        self._candidate: Optional[List[float]] = None

        logger.debug(
            f"GazeSmoothingStep initialized: window_ms={window_ms}, "
            f"reset_window_ms={reset_window_ms}, reset_threshold_sigma={reset_threshold_sigma}"
        )

    def _frame_interval(self, face_mesh_event: Optional[FaceMeshEvent]) -> int:
        if face_mesh_event is None:
            return 0
        previous, self._last_frame_ts = self._last_frame_ts, face_mesh_event.ts
        return 0 if previous is None else max(0, face_mesh_event.ts - previous)

    def _trim(self) -> None:
        while (
            len(self._samples) > 1
            and self._samples[0][0] <= self._observed_ms - self.window_ms
        ):
            self._samples.popleft()

    @staticmethod
    def _gazes(samples) -> np.ndarray:
        return np.array([sample[1:] for sample in samples], dtype=float).reshape(-1, 2)

    @staticmethod
    def _distance(a, b, noise: Tuple[float, float]) -> float:
        return math.hypot((a[0] - b[0]) / noise[0], (a[1] - b[1]) / noise[1])

    @staticmethod
    def _usable_noise(noise: Tuple[float, float]) -> bool:
        return all(math.isfinite(value) and value > 0 for value in noise)

    def _start_fixation(self, start: int) -> None:
        self._fixation_start = start
        earlier = [sample for sample in self._samples if sample[0] < start]
        if not earlier:
            return
        view = self._gazes(earlier).mean(axis=0).tolist()
        tail = [
            [sample[0], *view]
            for sample in earlier
            if sample[0] >= start - self.reset_window_ms
        ]
        self._samples = deque(tail + [sample for sample in self._samples if sample[0] >= start])

    def _accept(self, sample: List[float], noise: Tuple[float, float]) -> None:
        fixation = self._gazes(
            entry for entry in self._samples if entry[0] >= self._fixation_start
        )
        if not len(fixation):
            self._candidate = None
            self._start_fixation(sample[0])
        else:
            gaze = sample[1:]
            off_fixation = self._distance(gaze, np.median(fixation, axis=0), noise)
            candidate = self._candidate
            if off_fixation <= self.reset_threshold_sigma:
                self._candidate = None
            elif candidate is not None and self._distance(gaze, candidate[1:], noise) < off_fixation:
                self._candidate = None
                self._start_fixation(candidate[0])
                self._samples.append(candidate)
                self.jump_count += 1
            else:
                self._candidate = sample
                return
        self._samples.append(sample)

    def receive_frame(
        self,
        frame: np.ndarray,
        face_mesh_event: Optional[FaceMeshEvent],
        calibrated_event: Optional[CalibratedFaceAndGazeEvent],
    ) -> Optional[GazeDirection]:
        """Produce the gaze direction to forward for this frame.

        Args:
            frame: Input frame (not used but kept for interface consistency)
            face_mesh_event: Face mesh data (optional)
            calibrated_event: Calibrated face and gaze data (optional)

        Returns:
            Mean gaze over the window, or None when the frame has no usable calibrated gaze
        """
        interval = self._frame_interval(face_mesh_event)
        if calibrated_event is None:
            self._candidate = None
            return None

        yaw = calibrated_event.gaze.yaw
        pitch = calibrated_event.gaze.pitch
        if not (math.isfinite(yaw) and math.isfinite(pitch)):
            self._candidate = None
            return None

        if self.window_ms <= 0:
            return GazeDirection(yaw=yaw, pitch=pitch)

        self._observed_ms += interval
        sample = [self._observed_ms, yaw, pitch]
        noise = calibrated_event.model.eye_noise_deg
        if self.reset_window_ms is None or not self._usable_noise(noise):
            self._candidate = None
            self._samples.append(sample)
        else:
            self._accept(sample, noise)
        self._trim()

        mean_yaw, mean_pitch = self._gazes(self._samples).mean(axis=0)
        return GazeDirection(yaw=float(mean_yaw), pitch=float(mean_pitch))


class OpenTrackForwardStep:
    """Final pipeline step: Forward calibrated face and gaze data to opentrack's UDP tracker input.

    The pose is sent relative to the calibration reference pose, in its frame, so a constant
    camera position or orientation never offsets the output. It is disabled by default and can
    be enabled when opentrack is the consumer of the pose stream.
    """

    def __init__(
        self, host: str = "127.0.0.1", port: int = 4242, enabled: bool = False
    ):
        """Initialize OpenTrack forward step.

        Args:
            host: opentrack host address (default: "127.0.0.1")
            port: opentrack UDP tracker port (default: 4242)
            enabled: Whether OpenTrack forwarding is active (default: False)
        """
        self.host = host
        self.port = port
        self.enabled = enabled
        self._socket = None

        if self.enabled:
            self._create_socket()

        logger.debug(
            f"OpenTrackForwardStep initialized: host={host}, port={port}, enabled={enabled}"
        )

    def _create_socket(self) -> None:
        """Create UDP socket for sending data."""
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._socket.setblocking(False)
            logger.debug(f"UDP socket created for {self.host}:{self.port}")
        except Exception as e:
            logger.warning(f"Failed to create UDP socket: {e}")
            self._socket = None

    def _close_socket(self) -> None:
        """Close UDP socket."""
        if self._socket is not None:
            try:
                self._socket.close()
                logger.debug("UDP socket closed")
            except Exception as e:
                logger.warning(f"Error closing UDP socket: {e}")
            finally:
                self._socket = None

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable OpenTrack forwarding.

        Args:
            enabled: Whether to enable OpenTrack forwarding
        """
        if self.enabled == enabled:
            return

        self.enabled = enabled

        if enabled:
            self._create_socket()
        else:
            self._close_socket()

        logger.debug(f"OpenTrackForwardStep enabled: {enabled}")

    def _serialize_event(
        self, event: CalibratedFaceAndGazeEvent, gaze: GazeDirection
    ) -> Optional[bytes]:
        """Serialize calibrated event to OpenTrack UDP payload.

        Args:
            event: Calibrated face and gaze event
            gaze: Gaze direction to forward as yaw and pitch

        Returns:
            Binary OpenTrack pose payload: eye position relative to the reference pose, in
            centimetres to its right, up and back, then yaw, pitch and roll in degrees in its
            frame; None when any of the six is not a finite number
        """
        face_event = event.face_mesh_event
        reference_axes = event.model.reference.rotation @ PERSON_AXES
        right, up, back = (
            reference_axes.T @ (face_event.eye_position - event.model.reference.position)
        ) / MM_PER_CM
        rel_head = reference_axes.T @ face_event.head_rotation @ PERSON_AXES
        forward = -rel_head[:, 2]
        head_up = rel_head[:, 1]
        level_right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        norm = np.linalg.norm(level_right)
        if not math.isfinite(norm):
            return None
        if norm > 1e-9:
            level_right /= norm
            level_up = np.cross(level_right, forward)
            roll = math.degrees(
                math.atan2(float(head_up @ level_right), float(head_up @ level_up))
            )
        else:
            roll = 0.0
        pose = (float(right), float(up), float(back), gaze.yaw, gaze.pitch, roll)
        if not all(math.isfinite(value) for value in pose):
            return None
        return struct.pack("<6d", *pose)

    def receive_frame(
        self,
        frame: np.ndarray,
        face_mesh_event: Optional[FaceMeshEvent],
        calibrated_event: Optional[CalibratedFaceAndGazeEvent],
        gaze: Optional[GazeDirection],
    ) -> None:
        """Forward calibrated data to opentrack.

        Args:
            frame: Input frame (not used but kept for interface consistency)
            face_mesh_event: Face mesh data (optional)
            calibrated_event: Calibrated face and gaze data (optional)
            gaze: Gaze direction to forward (optional)
        """
        if not self.enabled:
            return

        if calibrated_event is None or gaze is None:
            logger.debug("No calibrated gaze, skipping OpenTrack forward")
            return

        if self._socket is None:
            logger.warning("UDP socket is None, skipping OpenTrack forward")
            return

        try:
            message_bytes = self._serialize_event(calibrated_event, gaze)
            if message_bytes is None:
                logger.debug("Non-finite pose, skipping OpenTrack forward")
                return

            self._socket.sendto(message_bytes, (self.host, self.port))

            logger.debug(
                f"OpenTrack pose sent to {self.host}:{self.port}: {len(message_bytes)} bytes"
            )

        except (socket.error, OSError) as e:
            logger.warning(f"Socket error sending OpenTrack pose: {e}")
        except (TypeError, ValueError) as e:
            logger.error(f"Serialization error sending OpenTrack pose: {e}")
        except Exception as e:
            logger.error(f"Unexpected error sending OpenTrack pose: {e}")

    def __del__(self):
        """Cleanup when object is destroyed."""
        self._close_socket()
