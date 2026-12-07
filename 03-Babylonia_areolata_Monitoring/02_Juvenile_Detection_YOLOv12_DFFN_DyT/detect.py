

import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Predict with a YOLO12 detection checkpoint.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="Image, folder, video, or camera source.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="exp")
    parser.add_argument("--save-txt", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = YOLO(args.weights, task="detect")
    kwargs = {
        "source": args.source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "project": args.project,
        "name": args.name,
        "save": True,
        "save_txt": args.save_txt,
    }
    if args.device is not None:
        kwargs["device"] = args.device
    model.predict(**kwargs)
