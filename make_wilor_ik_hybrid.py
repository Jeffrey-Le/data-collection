#!/usr/bin/env python3
from __future__ import annotations

import ast
import shutil
from pathlib import Path

ROOT = Path.cwd().resolve()
SOURCE = ROOT / "compare_wilor_ik.py"
TARGET = ROOT / "compare_wilor_ik_hybrid.py"


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Missing {SOURCE}. Run this from ~/Desktop/rob_emg/data-collection"
        )

    text = SOURCE.read_text()

    # Make a separate comparator; never overwrite the good IK v1 baseline.
    if TARGET.exists():
        backup = TARGET.with_suffix(".py.bak")
        shutil.copy2(TARGET, backup)
        print(f"[backup] {backup}")

    old_theta = """        theta = initial.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([theta], lr=self.lr)
"""
    new_theta = """        # Hybrid mapper:
        # channels 0:4 = legacy thumb, channels 4:20 = IK fingers.
        # Start every frame with the current legacy thumb so an old IK thumb
        # from the previous frame cannot leak into the hybrid solution.
        initial = initial.clone()
        temporal_reference = temporal_reference.clone()
        initial[:4] = legacy[:4]
        temporal_reference[:4] = legacy[:4]

        theta = initial.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([theta], lr=self.lr)
"""
    if old_theta not in text:
        raise RuntimeError(
            "Could not find the IK v1 theta initialization block. "
            "Make sure compare_wilor_ik.py is your working IK v1 file."
        )
    text = text.replace(old_theta, new_theta, 1)

    old_step = """            loss.backward()
            optimizer.step()

            with torch.no_grad():
                theta.clamp_(self.low, self.high)
"""
    new_step = """            loss.backward()

            # Do not optimize thumb channels. The full-hand loss still
            # influences the finger solution while the thumb stays fixed.
            if theta.grad is not None:
                theta.grad[:4].zero_()

            optimizer.step()

            with torch.no_grad():
                theta[:4].copy_(legacy[:4])
                theta.clamp_(self.low, self.high)
                # Preserve the tested legacy thumb exactly.
                theta[:4].copy_(legacy[:4])
"""
    if old_step not in text:
        raise RuntimeError(
            "Could not find the IK v1 optimizer step block. "
            "No output file was written."
        )
    text = text.replace(old_step, new_step, 1)

    old_prev = """        self.prev[bool(is_right)] = best_theta.detach().clone()
"""
    new_prev = """        with torch.no_grad():
            best_theta[:4].copy_(legacy[:4])

        self.prev[bool(is_right)] = best_theta.detach().clone()
"""
    if old_prev not in text:
        raise RuntimeError("Could not find IK v1 previous-frame assignment.")
    text = text.replace(old_prev, new_prev, 1)

    # UI labels only; preserve diagnostics/smoothing already present in SOURCE.
    text = text.replace(
        "WiLoR: native MANO vs legacy UmeTrack vs IK UmeTrack",
        "WiLoR: native MANO vs legacy UmeTrack vs hybrid IK",
    )
    text = text.replace(
        "IK-fitted WiLoR → UmeTrack",
        "Hybrid: legacy thumb + IK fingers",
    )
    text = text.replace(
        "IK-fitted WiLoR -> UmeTrack",
        "Hybrid: legacy thumb + IK fingers",
    )
    text = text.replace(
        'f"IK {ik_ms:.1f} ms | "',
        'f"Hybrid {ik_ms:.1f} ms | "',
    )
    text = text.replace(
        'f"fit legacy={legacy_fit:.4f}, IK={ik_fit:.4f} "',
        'f"fit legacy={legacy_fit:.4f}, hybrid={ik_fit:.4f} "',
    )
    text = text.replace(
        "IK v1 diagnostics only — ",
        "Hybrid diagnostics — ",
    )

    ast.parse(text, filename=str(TARGET))
    TARGET.write_text(text)

    print(f"[created] {TARGET}")
    print()
    print("The original compare_wilor_ik.py was NOT modified.")
    print("Hybrid behavior:")
    print("  thumb channels 0-3   = legacy mapping")
    print("  finger channels 4-19 = IK v1")
    print()
    print("Verify:")
    print("  python -m py_compile compare_wilor_ik_hybrid.py")


if __name__ == "__main__":
    main()
