# SPDX-License-Identifier: BSD-3-Clause
"""Which resize filter keeps a dataset in one model? (issue #5423)

Runs feature extraction, matching and mapping with four variants, three times
each, and prints a table to paste into the issue:

  triangle     the current filter
  placebo      the current filter at a slightly smaller image size. It should
               behave like triangle, so it shows how much is just luck.
  lanczos3     the filter of COLMAP 4.0 and 4.1
  catmull-rom  almost as sharp as lanczos3, but faster

Every repeat uses another image size and random seed, because repeating the same
features says little about luck. The variants of one repeat take turns, so the
table is already useful if you stop early. Run the same command to continue.
With other options, use another --out.

Needs only Python 3.9 and a colmap built from this branch. The images are only
read, and nothing is sent anywhere. The table contains no image names, but the
extraction.log files do, and also GPS positions.

  python3 issue_5423.py --colmap build/src/colmap/exe/colmap \\
      --images IMAGES --out OUT

If you normally use other options, pass them with an equals sign:

  --extractor_args="--ImageReader.single_camera 1"
"""

import argparse
import json
import os
import shlex
import shutil
import sqlite3
import struct
import subprocess
import time
from contextlib import closing
from pathlib import Path

# Variant: (filter, pixels taken off the image size).
VARIANTS = {
    "triangle": ("triangle", 0),
    "placebo": ("triangle", 8),
    "lanczos3": ("lanczos3", 0),
    "catmull-rom": ("catmull-rom", 0),
}
SIZE_STEP = 16
NO_MODEL_MESSAGE = "Failed to create any sparse model"


def run(cmd: list, log_path: Path, env: dict) -> float:
    """Run a command, write its output to a file and return the seconds."""
    start = time.perf_counter()
    with open(log_path, "wb") as log:
        code = subprocess.run(
            [str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, env=env
        ).returncode
    # The mapper also fails if it finds no model, which is a valid result.
    if code and NO_MODEL_MESSAGE not in log_path.read_text(errors="replace"):
        raise SystemExit(
            f"{cmd[1]} failed, see {log_path}\n"
            "Please only share the error message. The extraction logs also "
            "contain image names and GPS positions."
        )
    return time.perf_counter() - start


def check_options(args: argparse.Namespace) -> None:
    """Refuse to mix results of different options in one folder."""
    options = {
        "images": str(args.images.resolve()),
        "max_image_size": args.max_image_size,
        "matcher": args.matcher,
        "extractor_args": args.extractor_args,
        "matcher_args": args.matcher_args,
        "mapper_args": args.mapper_args,
    }
    path = args.out / "options.json"
    args.out.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(options, indent=1))
    elif json.loads(path.read_text()) != options:
        raise SystemExit(
            f"{args.out} has results of other options, use another --out"
        )


def describe_run(args: argparse.Namespace) -> str:
    """Return the version and options, which the table alone would not show."""
    output = subprocess.run(
        [args.colmap, "version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout
    version = next(
        (line for line in output.splitlines() if line.startswith("COLMAP")),
        "unknown COLMAP version",
    )
    options = [args.extractor_args, args.matcher_args, args.mapper_args]
    extra = " ".join(filter(None, options)) or "none"
    return f"{version}, {args.matcher}, extra options: {extra}"


def count_images(model_path: Path) -> int:
    """Read the number of registered images, the first entry of images.bin."""
    with open(model_path / "images.bin", "rb") as file:
        return struct.unpack("<Q", file.read(8))[0]


def run_variant(args: argparse.Namespace, variant: str, repeat: int) -> dict:
    path = args.out / f"{variant}-{repeat}"
    result_path = path / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    # Leftovers of an interrupted run.
    shutil.rmtree(path, ignore_errors=True)
    sparse_path = path / "sparse"
    sparse_path.mkdir(parents=True)
    database_path = path / "database.db"

    filter_name, delta = VARIANTS[variant]
    size = args.max_image_size - SIZE_STEP * repeat - delta
    env = {
        **os.environ,
        "GLOG_logtostderr": "1",
        "COLMAP_EXP_RESIZE_FILTER": filter_name,
        "COLMAP_EXP_SIZE_DELTA": "0",
    }
    extraction_log = path / "extraction.log"
    extraction_seconds = run(
        [
            args.colmap, "feature_extractor",
            "--database_path", database_path,
            "--image_path", args.images,
            "--FeatureExtraction.max_image_size", size,
            *shlex.split(args.extractor_args),
        ],
        extraction_log,
        env,
    )  # fmt: skip
    log = extraction_log.read_text(errors="replace")
    for expected in (
        f"EXPERIMENT resize filter: {filter_name}\n",
        f"EXPERIMENT max image size: {size}\n",
    ):
        if expected not in log:
            raise SystemExit(
                f"{extraction_log} does not contain '{expected.strip()}'. "
                "Was this colmap built from this branch?"
            )
    matching_log = path / "matching.log"
    run(
        [
            args.colmap, args.matcher,
            "--database_path", database_path,
            "--TwoViewGeometry.random_seed", repeat,
            *shlex.split(args.matcher_args),
        ],
        matching_log,
        env,
    )  # fmt: skip
    with closing(sqlite3.connect(database_path)) as connection:
        num_images, num_keypoints = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM keypoints"
        ).fetchone()
        num_pairs = connection.execute(
            "SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0"
        ).fetchone()[0]
    # The matcher reports success even if the GPU ran out of memory.
    log = matching_log.read_text(errors="replace")
    if num_pairs == 0 or "Feature matching failed" in log:
        raise SystemExit(
            f"Matching failed ({num_images} images, {num_pairs} matched "
            f"pairs), see {matching_log}. The same command tries again."
        )
    run(
        [
            args.colmap, "mapper",
            "--database_path", database_path,
            "--image_path", args.images,
            "--output_path", sparse_path,
            "--Mapper.random_seed", repeat,
            *shlex.split(args.mapper_args),
        ],
        path / "mapper.log",
        env,
    )  # fmt: skip

    result = {
        "variant": variant,
        "repeat": repeat + 1,
        "size": size,
        "input_images": num_images,
        "model_sizes": sorted(
            (count_images(p) for p in sparse_path.iterdir()), reverse=True
        ),
        "keypoints_per_image": round(num_keypoints / max(num_images, 1)),
        "verified_pairs": num_pairs,
        "extraction_seconds": round(extraction_seconds, 1),
    }
    temporary_path = path / "result.tmp"
    temporary_path.write_text(json.dumps(result, indent=1))
    temporary_path.replace(result_path)
    return result


def print_table(description: str, results: list) -> None:
    print(f"\n{description}\n")
    print(
        "| Variant | Repeat | Image size | Images per model | Input images "
        "| Keypoints per image | Verified pairs | Extraction (s) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda r: list(VARIANTS).index(r["variant"])):
        sizes = " + ".join(map(str, r["model_sizes"])) or "no model"
        print(
            f"| {r['variant']} | {r['repeat']} | {r['size']} | {sizes} "
            f"| {r['input_images']} | {r['keypoints_per_image']} "
            f"| {r['verified_pairs']} | {r['extraction_seconds']} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--colmap", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max_image_size", type=int, default=3200)
    parser.add_argument("--matcher", default="exhaustive_matcher")
    parser.add_argument("--extractor_args", default="")
    parser.add_argument("--matcher_args", default="")
    parser.add_argument("--mapper_args", default="")
    args = parser.parse_args()
    colmap = shutil.which(args.colmap)
    if colmap is None:
        raise SystemExit(f"{args.colmap} is not a program")
    args.colmap = colmap
    check_options(args)
    description = describe_run(args)

    results = []
    for repeat in range(args.repeats):
        for variant in VARIANTS:
            results.append(run_variant(args, variant, repeat))
            done = f"{len(results)}/{args.repeats * len(VARIANTS)}"
            print(done, json.dumps(results[-1]), flush=True)
        print_table(description, results)


if __name__ == "__main__":
    main()
