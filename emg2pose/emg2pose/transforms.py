# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ExtractToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    field: str = "emg"

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(data[self.field])


@dataclass
class RotationAugmentation:
    """Rotate EMG along the channel dimension by a random integer."""

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        rotation = np.random.choice([-1, 0, 1])
        return torch.roll(data, rotation, dims=-1)


@dataclass
class ChannelDownsampling:
    """Downsample number of emg channels."""

    downsampling: int = 2

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        return data[:, :: self.downsampling]


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data

@dataclass
class ChannelUpsampling:
    """Upsample EMG channels from 8 -> 16 using a chosen method."""

    method: str = "interpolate"  # "zeros" | "duplicate" | "interpolate"

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        # expects (T, C)
        if data.ndim != 2:
            raise ValueError(f"Expected (T, C), got {tuple(data.shape)}")

        T, C = data.shape
        if C == 16:
            return data
        if C != 8:
            raise ValueError(f"Expected 8 channels for upsampling, got {C}")

        out = torch.zeros((T, 16), dtype=data.dtype, device=data.device)

        if self.method == "zeros":
            out[:, ::2] = data

        elif self.method == "duplicate":
            out[:, 0::2] = data
            out[:, 1::2] = data

        elif self.method == "interpolate":
            out[:, 0::2] = data
            for i in range(8):
                out[:, 2 * i + 1] = 0.5 * (data[:, i] + data[:, (i + 1) % 8])
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return out


@dataclass
class MaskToEightInformativeChannels:
    """
    Keep shape (T, 16) but ensure only 8 channels are informative.

    Methods:
      - zeros: set the masked 8 channels to 0
      - duplicate: fill masked channels by copying a neighboring informative channel
      - interpolate: fill masked channels by averaging two neighboring informative channels (circular)

    By default, keep even channels informative (0,2,...,14) and mask odds (1,3,...,15).
    """

    method: str = "zeros"  # "zeros" | "duplicate" | "interpolate"
    informative: str = "even"  # "even" or "odd"

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        # Expect (T, C)
        if data.ndim != 2:
            raise ValueError(f"Expected (T, C), got shape {tuple(data.shape)}")
        T, C = data.shape
        if C != 16:
            raise ValueError(f"Expected 16 channels, got {C}")

        out = data.clone()

        if self.informative == "even":
            info_idx = list(range(0, 16, 2))   # 0,2,...,14  (8 channels)
            mask_idx = list(range(1, 16, 2))   # 1,3,...,15
        elif self.informative == "odd":
            info_idx = list(range(1, 16, 2))
            mask_idx = list(range(0, 16, 2))
        else:
            raise ValueError(f"Unknown informative setting: {self.informative}")

        if self.method == "zeros":
            out[:, mask_idx] = 0

        elif self.method == "duplicate":
            # Copy nearest informative neighbor into each masked channel
            # If informative are even, each odd copies the previous even.
            # If informative are odd, each even copies the previous odd.
            if self.informative == "even":
                for j in mask_idx:  # odd
                    out[:, j] = out[:, j - 1]  # copy even neighbor
            else:
                for j in mask_idx:  # even
                    # for channel 0, previous odd would be 15 (wrap)
                    src = j - 1 if j - 1 >= 0 else 15
                    out[:, j] = out[:, src]

        elif self.method == "interpolate":
            # Fill masked channels using avg of adjacent informative channels (circular)
            # For informative even: odd channel (2i+1) = 0.5*(even 2i + even 2(i+1))
            if self.informative == "even":
                for i in range(8):
                    left = 2 * i
                    right = (2 * ((i + 1) % 8))  # 0..14
                    out[:, left + 1] = 0.5 * (out[:, left] + out[:, right])
            else:
                # informative odd: even channel (2i) = 0.5*(odd (2i-1) + odd (2i+1))
                for i in range(8):
                    even = 2 * i
                    left_odd = (even - 1) % 16
                    right_odd = (even + 1) % 16
                    out[:, even] = 0.5 * (out[:, left_odd] + out[:, right_odd])

        else:
            raise ValueError(f"Unknown method: {self.method}")

        return out


@dataclass
class QuantizeEMG:
    """
    Simulate reduced ADC precision by quantizing EMG to N bits.

    Expects input shaped (T, C) (same as ExtractToTensor output).
    By default uses per-window min/max to map into integer range.

    If you know a fixed physical range, you can set clip_min/clip_max instead.
    """

    bits: int = 1
    per_channel: bool = True          # quantize each channel separately
    clip_min: float | None = None     # optional fixed clipping
    clip_max: float | None = None

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        # print("before")
        # print(data[:5, :3])
        if data.ndim != 2:
            raise ValueError(f"Expected (T, C), got shape {tuple(data.shape)}")
        if self.bits <= 0:
            return data

        levels = (2 ** self.bits) - 1  # e.g. 255 for 8-bit

        x = data

        # Choose scale range
        if self.clip_min is not None and self.clip_max is not None:
            x_min = torch.tensor(self.clip_min, device=x.device, dtype=x.dtype)
            x_max = torch.tensor(self.clip_max, device=x.device, dtype=x.dtype)
        else:
            # per-window min/max (per channel recommended)
            if self.per_channel:
                x_min = x.min(dim=0, keepdim=True).values
                x_max = x.max(dim=0, keepdim=True).values

            else:
                x_min = x.min()
                x_max = x.max()
        # print("testing2")
        # print(x_min)
        # print(x_max)

        # Avoid divide-by-zero when signal is flat
        denom = (x_max - x_min)
        denom = torch.where(denom == 0, torch.ones_like(denom), denom)

        # Normalize to [0, 1], quantize, de-quantize back
        x01 = (x - x_min) / denom
        xq = torch.round(x01 * levels) / levels

        # print("xq")
        # print(torch.round(x01 * levels))
        x_deq = xq * denom + x_min
        # print("after")
        # print(x[:5, :3])

        return x_deq
