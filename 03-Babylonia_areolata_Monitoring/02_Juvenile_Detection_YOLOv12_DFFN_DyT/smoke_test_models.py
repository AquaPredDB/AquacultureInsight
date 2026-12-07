# -*- coding: utf-8 -*-
"""Build and forward-test all four retained YOLO12 detection models."""

from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
CONFIGS = {
    "baseline": ROOT / "ultralytics/cfg/models/12/yolo12.yaml",
    "dffn": ROOT / "ultralytics/cfg/models/12/yolo12-A2C2f-DFFN.yaml",
    "dyt": ROOT / "ultralytics/cfg/models/12/yolo12-A2C2f-DYT.yaml",
    "dffn_dyt": ROOT / "ultralytics/cfg/models/12/yolo12-A2C2f-DFFN-DYT.yaml",
}


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    x = torch.zeros(1, 3, 320, 320, device=device)

    for name, config in CONFIGS.items():
        print(f"\n[SMOKE TEST] {name}: {config.name}")
        wrapper = YOLO(str(config), task="detect", verbose=False)
        selected_scale = wrapper.model.yaml.get("scale")
        if selected_scale != "s":
            raise RuntimeError(f"{name}: expected YOLO12-S, but parser selected scale={selected_scale!r}")
        model = wrapper.model.to(device).eval()
        params = sum(p.numel() for p in model.parameters())

        with torch.inference_mode():
            output = model(x)

        print(f"  scale: {selected_scale.upper()}")
        print(f"  parameters: {params:,}")
        print(f"  device: {device}")
        print(f"  forward: PASS ({type(output).__name__})")

    print("\nAll four YOLO12-S configurations passed the build/forward smoke test.")


if __name__ == "__main__":
    main()
