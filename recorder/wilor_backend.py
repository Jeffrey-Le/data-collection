"""WiLoR inference adapter for UmeTrack-compatible 20-angle labels.

Key properties:
- Loads WiLoR with init_renderer=False, so pyrender/EGL is never initialized.
- Keeps WiLoR as the vision backend while preserving the existing 20-angle
  UmeTrack label representation used by the data-collection repository.
- Corrects the thumb CMC direction convention validated during integration.
- Supports CUDA, Apple MPS, and CPU selection through WILOR_DEVICE.
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def _cam_crop_to_full(
    cam_bbox,
    box_center,
    box_size,
    img_size,
    focal_length=5000.0,
):
    """Convert WiLoR crop-camera parameters to the full-image camera."""
    import torch

    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2.0, img_h / 2.0
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2.0 * focal_length / bs
    tx = (2.0 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2.0 * (cy - h_2) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


@contextmanager
def _working_directory(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _load_wilor_without_renderer(checkpoint_path: str, cfg_path: str):
    """Equivalent to official load_wilor(), but disables internal pyrender.

    WiLoR's upstream helper constructs the model without passing
    init_renderer=False. That initializes pyrender.OffscreenRenderer and can fail
    on EGL/GLX/headless systems even though live joint inference never uses it.
    """
    from wilor.configs import get_config
    from wilor.models.wilor import WiLoR

    model_cfg = get_config(cfg_path, update_cachedir=True)

    if (
        'vit' in model_cfg.MODEL.BACKBONE.TYPE
        and 'BBOX_SHAPE' not in model_cfg.MODEL
    ):
        model_cfg.defrost()
        if model_cfg.MODEL.IMAGE_SIZE != 256:
            raise ValueError(
                'WiLoR ViT checkpoint expects MODEL.IMAGE_SIZE=256, got '
                f'{model_cfg.MODEL.IMAGE_SIZE}'
            )
        model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        model_cfg.freeze()

    if 'PRETRAINED_WEIGHTS' in model_cfg.MODEL.BACKBONE:
        model_cfg.defrost()
        model_cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS')
        model_cfg.freeze()

    if 'DATA_DIR' in model_cfg.MANO:
        model_cfg.defrost()
        model_cfg.MANO.DATA_DIR = './mano_data/'
        model_cfg.MANO.MODEL_PATH = './mano_data/'
        model_cfg.MANO.MEAN_PARAMS = './mano_data/mano_mean_params.npz'
        model_cfg.freeze()

    model = WiLoR.load_from_checkpoint(
        checkpoint_path,
        strict=False,
        cfg=model_cfg,
        init_renderer=False,
        map_location='cpu',
    )
    return model, model_cfg


def normalize_hand_joints(joints: np.ndarray) -> np.ndarray:
    """Center at the wrist and normalize by median palm size."""
    pts = np.asarray(joints, dtype=np.float64)
    if pts.shape != (21, 3):
        raise ValueError(f'Expected WiLoR joints shaped (21, 3), got {pts.shape}')
    if not np.isfinite(pts).all():
        raise ValueError('WiLoR returned non-finite hand joints')

    pts = pts - pts[0:1]
    palm_lengths = np.linalg.norm(pts[[5, 9, 13, 17]], axis=1)
    scale = float(np.median(palm_lengths))
    if not np.isfinite(scale) or scale < 1e-8:
        raise ValueError('Degenerate WiLoR palm geometry')
    return (pts / scale).astype(np.float32)


def _joints_to_umetrack_angles_legacy(
    joints: np.ndarray,
    is_right_hand: bool,
) -> np.ndarray:
    """Convert WiLoR's 21 joints into the repository's 20 UmeTrack angles.

    Thumb order:
      0: CMC axis 0, signed
      1: CMC axis 1, signed
      2: MCP flexion, positive bend
      3: IP flexion, positive bend

    WILOR_THUMB_CONVENTION:
      umetrack  - corrected CMC direction (default and tested)
      legacy    - original repository formula for comparison
    """
    from kinematics import landmark2angle

    pts = normalize_hand_joints(joints).astype(np.float64)

    def unit(vector: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float64)
        length = float(np.linalg.norm(vector))
        return vector / length if length > eps else vector * 0.0

    def safe_acos(value: float) -> float:
        return float(np.arccos(np.clip(value, -1.0, 1.0)))

    def project(vector: np.ndarray, axis: np.ndarray) -> np.ndarray:
        axis = unit(axis)
        return vector - np.dot(vector, axis) * axis

    def signed_projected_angle(
        vector_a: np.ndarray,
        vector_b: np.ndarray,
        axis: np.ndarray,
    ) -> float:
        """
        Signed angle from vector_a to vector_b around axis.

        Unlike acos(), atan2() preserves whether the rotation went
        inward or outward.
        """
        axis = unit(axis)
        a = unit(project(vector_a, axis))
        b = unit(project(vector_b, axis))

        sine = float(np.dot(axis, np.cross(a, b)))
        cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))

        return float(np.arctan2(sine, cosine))

    def bend(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
        return float(
            np.pi - safe_acos(np.dot(unit(vector_a), unit(vector_b)))
        )

    side_factor = -1.0 if bool(is_right_hand) else 1.0
    index_axis = unit(pts[5] - pts[0])
    palm_normal = side_factor * unit(
        np.cross(index_axis, unit(pts[9] - pts[0]))
    )
    index_frame = np.stack(
        [
            index_axis,
            np.cross(palm_normal, index_axis),
            palm_normal,
        ],
        axis=1,
    )

    cmc_axis_0 = index_frame @ unit(np.array([3.0, 0.0, -1.0]))
    cmc_axis_1 = index_frame @ unit(np.array([-0.2, -3.0, -0.6]))

    reference = pts[5] - pts[0]

    # Blend thumb MCP and IP directions:
    # - MCP direction reduces distal-bend leakage into the CMC angles.
    # - IP direction preserves enough opposition to touch the fingertips.
    thumb_ray_blend = float(
        os.environ.get("WILOR_THUMB_RAY_BLEND", "0.65")
    )
    thumb_ray_blend = float(np.clip(thumb_ray_blend, 0.0, 1.0))

    thumb_mcp_ray = unit(pts[2] - pts[0])
    thumb_ip_ray = unit(pts[3] - pts[0])

    thumb_ray = unit(
        thumb_ray_blend * thumb_mcp_ray
        + (1.0 - thumb_ray_blend) * thumb_ip_ray
    )

    cmc_angle_0 = signed_projected_angle(
        reference,
        thumb_ray,
        cmc_axis_0,
    )

    cmc_angle_1 = signed_projected_angle(
        reference,
        thumb_ray,
        cmc_axis_1,
    )

    if os.environ.get("WILOR_DEBUG_THUMB_CMC", "0") == "1":
        print(
            "[THUMB CMC RAW]",
            f"axis0={cmc_angle_0:+.3f}",
            f"axis1={cmc_angle_1:+.3f}",
        )

    convention = os.environ.get(
        'WILOR_THUMB_CONVENTION',
        'umetrack',
    ).strip().lower()

    if convention == "legacy":
        # Retained only for comparison with the older unsigned mapping.
        thumb_cmc_0 = 1.0 - abs(cmc_angle_0)
        thumb_cmc_1 = abs(cmc_angle_1)

    elif convention == "umetrack":
        # Signed-angle neutral pose, estimated from the relaxed-hand readings.
        cmc0_neutral = float(
            os.environ.get(
                "WILOR_THUMB_CMC0_NEUTRAL",
                "-1.28",
            )
        )
        cmc1_neutral = float(
            os.environ.get(
                "WILOR_THUMB_CMC1_NEUTRAL",
                "-0.26",
            )
        )

        cmc0_gain = float(
            os.environ.get(
                "WILOR_THUMB_CMC0_GAIN",
                "1.0",
            )
        )
        cmc1_gain = float(
            os.environ.get(
                "WILOR_THUMB_CMC1_GAIN",
                "1.0",
            )
        )

        # Inward opposition makes both raw angles more negative.
        # Subtracting the raw value from neutral therefore produces
        # increasing positive opposition values.
        thumb_cmc_0 = cmc0_gain * (
            cmc0_neutral - cmc_angle_0
        )
        thumb_cmc_1 = cmc1_gain * (
            cmc1_neutral - cmc_angle_1
        )

    else:
        raise ValueError(
            "WILOR_THUMB_CONVENTION must be 'umetrack' or 'legacy', "
            f"got {convention!r}"
        )

        # Measure the actual thumb joint bends from WiLoR joints.
    raw_thumb_mcp = bend(
        pts[1] - pts[2],  # vector from MCP to CMC
        pts[3] - pts[2],  # vector from MCP to IP
    )

    raw_thumb_ip = bend(
        pts[2] - pts[3],  # vector from IP to MCP
        pts[4] - pts[3],  # vector from IP to tip
    )

    # WiLoR often predicts a small bend even when the thumb looks straight.
    # Remove that neutral bend before scaling.
    thumb_mcp_neutral = float(
        os.environ.get("WILOR_THUMB_MCP_NEUTRAL", "0.18")
    )
    thumb_ip_neutral = float(
        os.environ.get("WILOR_THUMB_IP_NEUTRAL", "0.12")
    )

    thumb_mcp_amount = max(
        0.0,
        raw_thumb_mcp - thumb_mcp_neutral,
    )
    thumb_ip_amount = max(
        0.0,
        raw_thumb_ip - thumb_ip_neutral,
    )

    # Moderate gains. The previous 2.0 / 2.6 values over-flexed the thumb.
    thumb_mcp_gain = float(
        os.environ.get("WILOR_THUMB_MCP_GAIN", "1.10")
    )
    thumb_ip_gain = float(
        os.environ.get("WILOR_THUMB_IP_GAIN", "1.25")
    )

    thumb_mcp_limit = 1.2872665
    thumb_ip_limit = 1.0872664

    # Smooth saturation prevents sudden excessive curling.
    thumb_mcp_bend = thumb_mcp_limit * np.tanh(
        thumb_mcp_gain
        * thumb_mcp_amount
        / thumb_mcp_limit
    )

    thumb_ip_bend = thumb_ip_limit * np.tanh(
        thumb_ip_gain
        * thumb_ip_amount
        / thumb_ip_limit
    )

    thumb_mcp_bend = float(thumb_mcp_bend)
    thumb_ip_bend = float(thumb_ip_bend)

    # Generic UmeTrack hand limits for the first four DoFs.
    thumb = np.array(
        [thumb_cmc_0, thumb_cmc_1, thumb_mcp_bend, thumb_ip_bend],
        dtype=np.float64,
    )
    thumb_low = np.array(
        [-0.7872664, -0.6117994, 0.0, -0.2585395],
        dtype=np.float64,
    )
    thumb_high = np.array(
        [1.2872665, 0.6117994, 1.2872665, 1.0872664],
        dtype=np.float64,
    )
    thumb = np.clip(thumb, thumb_low, thumb_high)

    finger_normals = [
        landmark2angle.index_reference_normal(pts),
        landmark2angle.middle_reference_normal(pts),
        landmark2angle.ring_reference_normal(pts),
        landmark2angle.pinky_reference_normal(pts),
    ]
    flexion = landmark2angle.compute_flexion_angles(pts)
    abduction = landmark2angle.compute_abduction_angles(
        pts,
        finger_normals,
    )

    output = list(thumb)
    for finger_index in range(4):
        output.append(float(abduction[finger_index]))
        output.extend(flexion[finger_index * 3 : finger_index * 3 + 3])

    result = np.asarray(output, dtype=np.float32)
    if result.shape != (20,):
        raise RuntimeError(f'Expected 20 UmeTrack angles, got {result.shape}')
    if not np.isfinite(result).all():
        raise RuntimeError('Non-finite UmeTrack angles produced from WiLoR joints')
    return result


def joints_to_umetrack_angles_local_frame(
    joints: np.ndarray,
    is_right_hand: bool,
) -> np.ndarray:
    # Palm/finger-local WiLoR -> UmeTrack mapping.
    pts = normalize_hand_joints(joints).astype(np.float64)
    legacy = _joints_to_umetrack_angles_legacy(
        joints,
        is_right_hand=is_right_hand,
    ).astype(np.float64)

    def unit(v, eps=1e-8):
        v = np.asarray(v, dtype=np.float64)
        n = float(np.linalg.norm(v))
        return v / n if n > eps else np.zeros(3, dtype=np.float64)

    def project_to_plane(v, normal):
        normal = unit(normal)
        return np.asarray(v, dtype=np.float64) - np.dot(v, normal) * normal

    def signed_angle(a, b, axis):
        a = unit(a)
        b = unit(b)
        axis = unit(axis)
        cross_term = float(np.dot(np.cross(a, b), axis))
        dot_term = float(np.clip(np.dot(a, b), -1.0, 1.0))
        return float(np.arctan2(cross_term, dot_term))

    def joint_bend(parent, joint, child, eps=1e-8):
        # Positive hinge flexion: straight=0, folded=>0.
        v1 = np.asarray(parent, dtype=np.float64) - np.asarray(
            joint, dtype=np.float64
        )
        v2 = np.asarray(child, dtype=np.float64) - np.asarray(
            joint, dtype=np.float64
        )

        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < eps or n2 < eps:
            return 0.0

        v1 /= n1
        v2 /= n2

        interior = float(
            np.arccos(
                np.clip(np.dot(v1, v2), -1.0, 1.0)
            )
        )

        # Straight finger -> interior ~= pi -> bend ~= 0.
        # Increasing curl reduces the interior angle.
        return float(np.clip(np.pi - interior, 0.0, np.pi))

    wrist = pts[0]
    thumb_mcp = pts[2]
    index_mcp = pts[5]
    middle_mcp = pts[9]
    ring_mcp = pts[13]
    pinky_mcp = pts[17]

    palm_center = np.mean(
        np.stack([index_mcp, middle_mcp, ring_mcp, pinky_mcp], axis=0),
        axis=0,
    )
    palm_y = unit(palm_center - wrist)

    palm_x_raw = index_mcp - pinky_mcp
    palm_x = unit(
        palm_x_raw - np.dot(palm_x_raw, palm_y) * palm_y
    )

    if np.dot(thumb_mcp - wrist, palm_x) < 0.0:
        palm_x *= -1.0

    palm_z = unit(np.cross(palm_x, palm_y))
    palm_x = unit(np.cross(palm_y, palm_z))

    if min(
        np.linalg.norm(palm_x),
        np.linalg.norm(palm_y),
        np.linalg.norm(palm_z),
    ) < 0.5:
        return legacy.astype(np.float32)

    abd_gain = float(os.environ.get('WILOR_LOCAL_ABD_GAIN', '1.0'))
    flex_gain = float(os.environ.get('WILOR_LOCAL_MCP_FLEX_GAIN', '1.0'))
    abd_sign = float(os.environ.get('WILOR_LOCAL_ABD_SIGN', '1.0'))
    abd_limit = float(os.environ.get('WILOR_LOCAL_ABD_LIMIT', '0.90'))
    mcp_limit = float(os.environ.get('WILOR_LOCAL_MCP_LIMIT', '1.75'))

    out = legacy.copy()
    finger_bases = [5, 9, 13, 17]

    for finger_i, base in enumerate(finger_bases):
        mcp = pts[base]
        pip = pts[base + 1]
        dip = pts[base + 2]
        tip = pts[base + 3]

        proximal = pip - mcp
        proximal_planar = project_to_plane(proximal, palm_z)
        metacarpal_ref = project_to_plane(mcp - wrist, palm_z)

        if (
            np.linalg.norm(proximal_planar) < 1e-8
            or np.linalg.norm(metacarpal_ref) < 1e-8
        ):
            continue

        abduction = abd_sign * abd_gain * signed_angle(
            metacarpal_ref,
            proximal_planar,
            palm_z,
        )

        proximal_u = unit(proximal)
        out_of_plane = abs(float(np.dot(proximal_u, palm_z)))
        in_plane = float(
            np.linalg.norm(
                proximal_u - np.dot(proximal_u, palm_z) * palm_z
            )
        )
        mcp_flex = flex_gain * float(
            np.arctan2(out_of_plane, max(in_plane, 1e-8))
        )

        pip_flex = joint_bend(mcp, pip, dip)
        dip_flex = joint_bend(pip, dip, tip)

        offset = 4 + 4 * finger_i
        out[offset + 0] = float(np.clip(abduction, -abd_limit, abd_limit))
        out[offset + 1] = float(np.clip(mcp_flex, 0.0, mcp_limit))
        out[offset + 2] = float(pip_flex)
        out[offset + 3] = float(dip_flex)

    if not np.isfinite(out).all():
        return legacy.astype(np.float32)

    if os.environ.get('WILOR_DEBUG_LOCAL_FRAME', '0') == '1':
        names = ['index', 'middle', 'ring', 'pinky']
        chunks = []
        for i, name in enumerate(names):
            o = 4 + 4 * i
            chunks.append(
                f"{name}: abd={out[o]:+.2f} mcp={out[o+1]:.2f} "
                f"pip={out[o+2]:.2f} dip={out[o+3]:.2f}"
            )
        print('[LOCAL_FRAME] ' + ' | '.join(chunks))

    return out.astype(np.float32)


def joints_to_umetrack_angles(
    joints: np.ndarray,
    is_right_hand: bool,
) -> np.ndarray:
    mapper = os.environ.get(
        'WILOR_ANGLE_MAPPER',
        'legacy',
    ).strip().lower()

    if mapper in {'legacy', 'original'}:
        return _joints_to_umetrack_angles_legacy(
            joints,
            is_right_hand=is_right_hand,
        )

    if mapper in {'local_frame', 'local', 'v2'}:
        return joints_to_umetrack_angles_local_frame(
            joints,
            is_right_hand=is_right_hand,
        )

    raise ValueError(
        "WILOR_ANGLE_MAPPER must be 'legacy' or 'local_frame', "
        f"got {mapper!r}"
    )

class WiLoRInference:
    """Official WiLoR detector + reconstructor for one-hand video use."""

    def __init__(
        self,
        wilor_root: str | Path,
        confidence: float = 0.30,
        rescale_factor: float = 2.0,
        allow_cpu: bool = False,
    ) -> None:
        self.root = Path(wilor_root).expanduser().resolve()
        self.confidence = float(confidence)
        self.rescale_factor = float(rescale_factor)
        self.allow_cpu = bool(allow_cpu)

        self._validate_files()
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))

        import torch
        from ultralytics import YOLO
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.utils import recursive_to

        self.torch = torch
        self.ViTDetDataset = ViTDetDataset
        self.recursive_to = recursive_to
        self.cam_crop_to_full = _cam_crop_to_full
        self.device = self._choose_device(torch)

        checkpoint = self.root / 'pretrained_models' / 'wilor_final.ckpt'
        config = self.root / 'pretrained_models' / 'model_config.yaml'
        detector_path = self.root / 'pretrained_models' / 'detector.pt'

        # WiLoR config rewrites MANO paths relative to its repository root.
        with _working_directory(self.root):
            self.model, self.model_cfg = _load_wilor_without_renderer(
                checkpoint_path=str(checkpoint),
                cfg_path=str(config),
            )

        self.detector = YOLO(str(detector_path))
        self.model = self.model.to(self.device).eval()
        self.detector = self.detector.to(self.device)
        self.use_half = bool(
            os.environ.get('WILOR_FP16', '0') == '1'
            and self.device.type == 'cuda'
        )
        if self.use_half:
            self.model = self.model.half()

    def _choose_device(self, torch):
        requested = os.environ.get('WILOR_DEVICE', 'auto').strip().lower()
        valid = {'auto', 'cuda', 'mps', 'cpu'}
        if requested not in valid:
            raise ValueError(f'WILOR_DEVICE must be one of {sorted(valid)}')

        if requested in {'auto', 'cuda'} and torch.cuda.is_available():
            return torch.device('cuda')
        if requested == 'cuda':
            raise RuntimeError('WILOR_DEVICE=cuda, but CUDA is unavailable')

        mps_available = bool(
            hasattr(torch.backends, 'mps')
            and torch.backends.mps.is_available()
        )
        if requested in {'auto', 'mps'} and mps_available:
            return torch.device('mps')
        if requested == 'mps':
            raise RuntimeError('WILOR_DEVICE=mps, but Apple MPS is unavailable')

        if requested == 'cpu' or self.allow_cpu:
            return torch.device('cpu')

        raise RuntimeError(
            'No CUDA/MPS accelerator is available. Set WILOR_ALLOW_CPU=1 or '
            'WILOR_DEVICE=cpu for a slower functional test.'
        )

    def _validate_files(self) -> None:
        required = [
            self.root / 'pretrained_models' / 'detector.pt',
            self.root / 'pretrained_models' / 'wilor_final.ckpt',
            self.root / 'pretrained_models' / 'model_config.yaml',
            self.root / 'mano_data' / 'mano_mean_params.npz',
            self.root / 'mano_data' / 'MANO_RIGHT.pkl',
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                'WiLoR setup is incomplete. Missing:\n  - '
                + '\n  - '.join(missing)
            )

    def _select_detection(
        self,
        frame_bgr: np.ndarray,
        preferred_side: str,
    ) -> Optional[Dict[str, Any]]:
        detections = self.detector(
            frame_bgr,
            conf=self.confidence,
            verbose=False,
            device=str(self.device),
        )[0]
        boxes_obj = detections.boxes
        if boxes_obj is None or len(boxes_obj) == 0:
            return None

        boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        classes = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
        confidences = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)

        target_class = 1 if preferred_side.lower() == 'right' else 0
        matching = np.flatnonzero(classes == target_class)
        if len(matching):
            chosen = int(matching[np.argmax(confidences[matching])])
            side_mismatch = False
        else:
            chosen = int(np.argmax(confidences))
            side_mismatch = True

        return {
            'bbox': boxes[chosen],
            'is_right': bool(classes[chosen] == 1),
            'confidence': float(confidences[chosen]),
            'side_mismatch': side_mismatch,
        }


    def _prepare_batch(self, value):
        """Cast floating tensors to float32 and move them to the device."""
        if isinstance(value, dict):
            return {
                key: self._prepare_batch(item)
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [self._prepare_batch(item) for item in value]

        if isinstance(value, tuple):
            return tuple(self._prepare_batch(item) for item in value)

        if self.torch.is_tensor(value):
            if value.is_floating_point():
                value = value.float()

            return value.to(
                self.device,
                non_blocking=self.device.type == "cuda",
            )

        return value

    @staticmethod
    def _project_full_image(
        points: np.ndarray,
        camera_translation: np.ndarray,
        focal_length: float,
        image_size: np.ndarray,
    ) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64) + np.asarray(
            camera_translation,
            dtype=np.float64,
        )[None, :]
        depth = np.clip(pts[:, 2:3], 1e-6, None)
        xy = pts[:, :2] / depth
        center = np.asarray(image_size, dtype=np.float64) / 2.0
        return (xy * float(focal_length) + center[None, :]).astype(np.float32)

    def predict(
        self,
        frame_bgr: np.ndarray,
        preferred_side: str,
        capture_t_ns: int,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        detection = self._select_detection(frame_bgr, preferred_side)
        if detection is None:
            return {
                'detected': False,
                'capture_t_ns': int(capture_t_ns),
                'inference_ms': (time.perf_counter() - started) * 1000.0,
            }

        box = np.asarray(detection['bbox'], dtype=np.float32)[None, :]
        right = np.asarray(
            [1.0 if detection['is_right'] else 0.0],
            dtype=np.float32,
        )
        dataset = self.ViTDetDataset(
            self.model_cfg,
            frame_bgr,
            box,
            right,
            rescale_factor=self.rescale_factor,
            fp16=self.use_half,
        )
        loader = self.torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        batch = next(iter(loader))
        batch = self._prepare_batch(batch)

        with self.torch.inference_mode():
            output = self.model(batch)

        # WiLoR reflects left crops to right-hand geometry internally. Undo it,
        # matching the official demo, before geometric angle extraction.
        is_right_value = float(batch['right'][0].detach().cpu().item())
        is_right = bool(is_right_value >= 0.5)
        multiplier = 1.0 if is_right else -1.0

        joints = output['pred_keypoints_3d'][0].detach().float().cpu().numpy()
        joints[:, 0] *= multiplier


        # Native WiLoR/MANO geometry BEFORE the 21-joint -> 20-DOF adapter.
        mano_vertices = output['pred_vertices'][0].detach().float().cpu().numpy()
        # Match WiLoR's official left/right un-reflection used for joints.
        mano_vertices[:, 0] *= multiplier
        pred_cam = output['pred_cam'].clone()
        pred_cam[:, 1] *= 2.0 * batch['right'] - 1.0
        box_center = batch['box_center'].float()
        box_size = batch['box_size'].float()
        image_size = batch['img_size'].float()
        scaled_focal = (
            self.model_cfg.EXTRA.FOCAL_LENGTH
            / self.model_cfg.MODEL.IMAGE_SIZE
            * image_size.max()
        )
        camera_t = self.cam_crop_to_full(
            pred_cam,
            box_center,
            box_size,
            image_size,
            scaled_focal,
        )[0].detach().float().cpu().numpy()
        image_size_np = image_size[0].detach().float().cpu().numpy()
        scaled_focal_value = float(scaled_focal.detach().cpu().item())
        keypoints_2d = self._project_full_image(
            joints,
            camera_t,
            scaled_focal_value,
            image_size_np,
        )

        angles20 = joints_to_umetrack_angles(
            joints,
            is_right_hand=is_right,
        )
        normalized_joints = normalize_hand_joints(joints)


        mano_faces = self.model.mano.faces
        if hasattr(mano_faces, 'detach'):
            mano_faces = mano_faces.detach().cpu().numpy()
        mano_faces = np.asarray(mano_faces, dtype=np.int32)
        return {
            'detected': True,
            'capture_t_ns': int(capture_t_ns),
            'angles20': angles20,
            'joints3d': normalized_joints,
            'mano_vertices': np.asarray(mano_vertices, dtype=np.float32),
            'mano_faces': mano_faces,
            'keypoints2d': keypoints_2d,
            'bbox': np.asarray(detection['bbox'], dtype=np.float32),
            'is_right': is_right,
            'confidence': float(detection['confidence']),
            'side_mismatch': bool(detection['side_mismatch']),
            'inference_ms': (time.perf_counter() - started) * 1000.0,
        }
