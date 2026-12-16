#!/usr/bin/env python3
"""Expand the validated 400-frame NPZ calibration package to the PONY builder's raw tensor layout."""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

SHAPES = {
    "images": (1, 6, 3, 480, 800),
    "prev_bev": (2500, 1, 256),
    "can_bus": (1, 18),
    "shift": (1, 2),
    "lidar2img": (1, 6, 4, 4),
    "use_prev_bev": (1,),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    package = args.package.resolve()
    output = args.output.resolve()
    manifest = json.loads((package / "manifest.json").read_text())
    if manifest.get("status") != "complete" or len(manifest.get("frames", [])) != 400:
        raise ValueError("Expected the validated, complete 400-sample package")

    by_scene = defaultdict(list)
    for record in manifest["frames"]:
        by_scene[record["scene_name"]].append(record)
    if len(by_scene) != 40 or any(len(frames) != 10 for frames in by_scene.values()):
        raise ValueError("Expected 40 scenes with 10 target samples each")

    bytes_per_frame = sum(int(np.prod(shape)) * 4 for shape in SHAPES.values())
    expected_bytes = bytes_per_frame * len(manifest["frames"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing output: {}".format(output))
    free_bytes = shutil.disk_usage(output.parent).free
    if free_bytes < expected_bytes * 1.25:
        raise RuntimeError(
            "Insufficient free space: need at least {:.2f} GiB, have {:.2f} GiB".format(
                expected_bytes * 1.25 / (1024 ** 3), free_bytes / (1024 ** 3)
            )
        )

    output.mkdir(parents=True)
    bytes_written = 0
    scene_names = sorted(by_scene)
    for scene_idx, scene_name in enumerate(scene_names, 1):
        records = sorted(by_scene[scene_name], key=lambda x: x["timestamp_us"])
        for frame_idx, record in enumerate(records):
            src = package / record["file"]
            frame_dir = output / scene_name / "frame_{:03d}".format(frame_idx)
            frame_dir.mkdir(parents=True)
            with np.load(str(src), allow_pickle=False) as data:
                for name, shape in SHAPES.items():
                    value = data[name]
                    if value.shape != shape or value.dtype != np.float32:
                        raise ValueError(
                            "Input contract mismatch in {}: {} {} {}".format(
                                record["file"], name, value.shape, value.dtype
                            )
                        )
                    value = np.ascontiguousarray(value)
                    value.tofile(str(frame_dir / (name + ".bin")))
                    bytes_written += value.nbytes
            metadata = {
                "scene_name": scene_name,
                "scene_token": record["scene_token"],
                "sample_token": record["sample_token"],
                "timestamp_us": record["timestamp_us"],
                "calibration_frame_index": frame_idx,
                "source_package_frame_index": record["index"],
                "use_prev_bev": record["use_prev_bev"],
            }
            (frame_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
        print("converted scene {}/{}: {}".format(scene_idx, len(scene_names), scene_name), flush=True)

    (output / "calibration_scenes.txt").write_text("\n".join(scene_names) + "\n")
    report = {
        "status": "complete",
        "frames": len(manifest["frames"]),
        "scenes": len(scene_names),
        "inputs_per_frame": list(SHAPES),
        "binary_tensor_files": len(manifest["frames"]) * len(SHAPES),
        "bytes_written": bytes_written,
        "source_package": str(package),
        "source_manifest_checkpoint_sha256": manifest["checkpoint_sha256"],
        "output_layout": "scene-name/frame-NNN/{input-name}.bin",
    }
    (output / "conversion_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if bytes_written != expected_bytes:
        raise RuntimeError("Unexpected byte count: {} != {}".format(bytes_written, expected_bytes))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
