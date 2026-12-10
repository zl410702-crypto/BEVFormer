#!/usr/bin/env python3
"""Select deterministic, temporally contiguous nuScenes train samples for PTQ calibration.

Run with the bevformer_export environment, which provides the nuScenes devkit:

    python tools/select_nuscenes_calibration_samples.py \
        --dataroot /media/eric/movedisk/data/nuSenes \
        --output /media/eric/movedisk/data/nuSenes/calibration/train_day_night_500.json

This script writes a manifest only. It does not copy images or run the model.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pytz
from nuscenes.utils.splits import create_splits_scenes


LOCATION_TIMEZONES = {
    "boston": "America/New_York",
    "singapore": "Asia/Singapore",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataroot",
        type=Path,
        default=Path("/media/eric/movedisk/data/nuSenes"),
        help="nuScenes root containing v1.0-trainval/.",
    )
    parser.add_argument(
        "--version", default="v1.0-trainval", help="Metadata directory name."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON manifest path; existing files are not overwritten.",
    )
    parser.add_argument(
        "--num-samples", type=int, default=500, help="Number of target keyframes."
    )
    parser.add_argument(
        "--day-ratio",
        type=float,
        default=0.5,
        help="Fraction of target samples selected from daytime scenes (default: 0.5).",
    )
    parser.add_argument(
        "--segment-length",
        type=int,
        default=10,
        help="Consecutive target keyframes selected per scene segment.",
    )
    parser.add_argument("--day-start", type=int, default=8, help="Day starts at this local hour.")
    parser.add_argument("--day-end", type=int, default=19, help="Night starts at this local hour.")
    parser.add_argument("--seed", type=int, default=20261210, help="Sampling random seed.")
    return parser.parse_args()


def read_json(path):
    with path.open("r") as stream:
        return json.load(stream)


def timezone_for_location(location):
    location_lower = location.lower()
    for prefix, timezone_name in LOCATION_TIMEZONES.items():
        if location_lower.startswith(prefix):
            return pytz.timezone(timezone_name)
    raise ValueError("Unsupported nuScenes log location: {}".format(location))


def local_datetime(timestamp_us, timezone):
    utc_time = datetime.fromtimestamp(timestamp_us / 1000000.0, pytz.utc)
    return utc_time.astimezone(timezone)


def lighting_for_time(local_time, day_start, day_end):
    if day_start <= local_time.hour < day_end:
        return "day"
    return "night"


def ordered_scene_samples(scene, samples_by_token):
    ordered = []
    token = scene["first_sample_token"]
    while token:
        sample = samples_by_token.get(token)
        if sample is None:
            raise ValueError("Missing sample token {} in {}".format(token, scene["name"]))
        if sample["scene_token"] != scene["token"]:
            raise ValueError("Sample {} points to a different scene".format(token))
        ordered.append(sample)
        token = sample["next"]
    if len(ordered) != scene["nbr_samples"]:
        raise ValueError(
            "Scene {} declares {} samples but links {}".format(
                scene["name"], scene["nbr_samples"], len(ordered)
            )
        )
    return ordered


def build_candidates(scenes, samples_by_token, logs_by_token, segment_length, day_start, day_end):
    candidates = {"day": {}, "night": {}}
    scene_data = {}

    for scene in scenes:
        log = logs_by_token[scene["log_token"]]
        timezone = timezone_for_location(log["location"])
        ordered = ordered_scene_samples(scene, samples_by_token)
        sample_labels = []
        local_times = []
        for sample in ordered:
            local_time = local_datetime(sample["timestamp"], timezone)
            local_times.append(local_time)
            sample_labels.append(lighting_for_time(local_time, day_start, day_end))

        scene_data[scene["token"]] = {
            "scene": scene,
            "log": log,
            "timezone": timezone,
            "samples": ordered,
            "local_times": local_times,
        }

        starts_by_label = defaultdict(list)
        final_start = len(ordered) - segment_length
        for start in range(final_start + 1):
            label = sample_labels[start]
            if all(item == label for item in sample_labels[start : start + segment_length]):
                starts_by_label[label].append(start)

        for label, starts in starts_by_label.items():
            if starts:
                candidates[label][scene["token"]] = starts

    return candidates, scene_data


def choose_segments(candidates, scene_data, day_count, night_count, segment_length, seed):
    rng = random.Random(seed)
    selected_scene_tokens = set()
    selected = []

    for label, requested_count in (("day", day_count), ("night", night_count)):
        if requested_count % segment_length != 0:
            raise ValueError(
                "Each day/night quota must be divisible by --segment-length; "
                "adjust --num-samples, --day-ratio, or --segment-length."
            )
        requested_segments = requested_count // segment_length
        scene_tokens = [
            token for token in candidates[label] if token not in selected_scene_tokens
        ]
        rng.shuffle(scene_tokens)
        if len(scene_tokens) < requested_segments:
            raise ValueError(
                "Not enough distinct {} scenes with a contiguous {}-frame window: "
                "need {}, found {}. Lower --segment-length or sample count.".format(
                    label, segment_length, requested_segments, len(scene_tokens)
                )
            )

        for scene_token in scene_tokens[:requested_segments]:
            data = scene_data[scene_token]
            start = rng.choice(candidates[label][scene_token])
            end = start + segment_length
            ordered = data["samples"]
            warmup = ordered[:start]
            targets = ordered[start:end]
            selected_scene_tokens.add(scene_token)
            selected.append(
                {
                    "lighting": label,
                    "scene_name": data["scene"]["name"],
                    "scene_token": scene_token,
                    "location": data["log"]["location"],
                    "timezone": data["timezone"].zone,
                    "warmup_sample_tokens": [sample["token"] for sample in warmup],
                    "target_samples": [
                        {
                            "sample_token": sample["token"],
                            "prev_sample_token": sample["prev"],
                            "timestamp_us": sample["timestamp"],
                            "local_time": data["local_times"][start + index].isoformat(),
                        }
                        for index, sample in enumerate(targets)
                    ],
                }
            )

    return selected


def main():
    args = parse_args()
    if args.num_samples <= 0 or args.segment_length <= 0:
        raise ValueError("--num-samples and --segment-length must be positive")
    if not 0.0 < args.day_ratio < 1.0:
        raise ValueError("--day-ratio must be between 0 and 1")
    if not 0 <= args.day_start < args.day_end <= 24:
        raise ValueError("Require 0 <= --day-start < --day-end <= 24")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite {}".format(args.output))

    metadata_dir = args.dataroot / args.version
    required_files = ["scene.json", "log.json", "sample.json"]
    missing = [name for name in required_files if not (metadata_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing metadata under {}: {}".format(metadata_dir, ", ".join(missing))
        )

    scenes = read_json(metadata_dir / "scene.json")
    logs = read_json(metadata_dir / "log.json")
    samples = read_json(metadata_dir / "sample.json")
    splits = create_splits_scenes()
    train_names = set(splits["train"])
    train_scenes = [scene for scene in scenes if scene["name"] in train_names]
    found_train_names = {scene["name"] for scene in train_scenes}
    missing_train = train_names - found_train_names
    if missing_train:
        raise ValueError(
            "Train scenes are missing from {}: {}".format(
                args.version, ", ".join(sorted(missing_train)[:10])
            )
        )

    samples_by_token = {sample["token"]: sample for sample in samples}
    logs_by_token = {log["token"]: log for log in logs}
    day_count = int(round(args.num_samples * args.day_ratio))
    night_count = args.num_samples - day_count
    candidates, scene_data = build_candidates(
        train_scenes,
        samples_by_token,
        logs_by_token,
        args.segment_length,
        args.day_start,
        args.day_end,
    )
    segments = choose_segments(
        candidates,
        scene_data,
        day_count,
        night_count,
        args.segment_length,
        args.seed,
    )

    selected_counts = Counter(
        segment["lighting"]
        for segment in segments
        for _ in segment["target_samples"]
    )
    manifest = {
        "dataset_version": args.version,
        "split": "train",
        "dataroot": str(args.dataroot),
        "sampling": {
            "seed": args.seed,
            "num_target_samples": args.num_samples,
            "segment_length": args.segment_length,
            "day_start_local_hour_inclusive": args.day_start,
            "day_end_local_hour_exclusive": args.day_end,
            "day_target_count": day_count,
            "night_target_count": night_count,
            "timezone_source": "log.location",
            "warmup_policy": "all preceding keyframes from each selected scene",
        },
        "selected_counts": dict(selected_counts),
        "segments": segments,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(
        "Wrote {} target samples (day={}, night={}) across {} scene segments to {}".format(
            sum(selected_counts.values()),
            selected_counts["day"],
            selected_counts["night"],
            len(segments),
            args.output,
        )
    )


if __name__ == "__main__":
    main()
