# -*- coding: utf-8 -*-
"""Export a trained YOLO12 detection checkpoint."""

import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export a YOLO12 checkpoint.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--format", default="onnx",
                        choices=("onnx", "torchscript", "openvino", "engine", "coreml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = YOLO(args.weights, task="detect")
    kwargs = {"format": args.format, "imgsz": args.imgsz, "half": args.half, "simplify": args.simplify}
    if args.device is not None:
        kwargs["device"] = args.device
    model.export(**kwargs)
