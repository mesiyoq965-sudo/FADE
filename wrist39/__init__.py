"""Isolated wrist detector. No on-disk Ultralytics patches."""
import os
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = str(Path(__file__).resolve().parents[1] / "outputs/wrist39/config")
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"
