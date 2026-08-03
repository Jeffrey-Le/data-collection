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


def joints_to_umetrack_angles(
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
    thumb_ray = pts[3] - pts[0]
    cmc_magnitude_0 = safe_acos(
        np.dot(
            unit(project(reference, cmc_axis_0)),
            unit(project(thumb_ray, cmc_axis_0)),
        )
    )
    cmc_magnitude_1 = safe_acos(
        np.dot(
            unit(project(reference, cmc_axis_1)),
            unit(project(thumb_ray, cmc_axis_1)),
        )
    )

    convention = os.environ.get(
        'WILOR_THUMB_CONVENTION',
        'umetrack',
    ).strip().lower()

    if convention == 'legacy':
        thumb_cmc_0 = 1.0 - cmc_magnitude_0
        thumb_cmc_1 = cmc_magnitude_1
    elif convention == 'umetrack':
        thumb_cmc_0 = cmc_magnitude_0 - float(
            os.environ.get('WILOR_THUMB_CMC0_NEUTRAL', '1.5')
        )
        thumb_cmc_1 = float(
            os.environ.get('WILOR_THUMB_CMC1_NEUTRAL', '0.3')
        ) - cmc_magnitude_1
    else:
        raise ValueError(
            "WILOR_THUMB_CONVENTION must be 'umetrack' or 'legacy', "
            f'got {convention!r}'
        )

    thumb_mcp = bend(pts[1] - pts[2], pts[3] - pts[2])
    thumb_ip = bend(pts[2] - pts[3], pts[4] - pts[3])

    # Generic UmeTrack hand limits for the first four DoFs.
    thumb = np.array(
        [thumb_cmc_0, thumb_cmc_1, thumb_mcp, thumb_ip],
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

        return {
            'detected': True,
            'capture_t_ns': int(capture_t_ns),
            'angles20': angles20,
            'joints3d': normalized_joints,
            'keypoints2d': keypoints_2d,
            'bbox': np.asarray(detection['bbox'], dtype=np.float32),
            'is_right': is_right,
            'confidence': float(detection['confidence']),
            'side_mismatch': bool(detection['side_mismatch']),
            'inference_ms': (time.perf_counter() - started) * 1000.0,
        }
