"""Create reduced copies of the example recordings for the JupyterLite site.

The notebooks in the browser run single-threaded in WebAssembly with limited
memory, so the brightfield and TPE recordings are binned spatially (averaging
``bin x bin`` pixels). The pixel size in the metadata is updated accordingly,
so that the results remain in physical units. The fluorescence recording is
small enough to be used as is.

Usage (from the repository root):

    python scripts/make_lite_data.py --output-dir lite/content/data
"""

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).absolute().parent.parent

# Spatial binning applied to each recording (1 means the file is copied)
BINNING = {"fl_data.npy": 1, "motion_data.npy": 2, "tpe.npy": 2}


def bin_recording(src: Path, dst: Path, factor: int) -> None:
    data = np.load(src, allow_pickle=True).item()
    frames = data["frames"]
    nx, ny = (frames.shape[0] // factor) * factor, (frames.shape[1] // factor) * factor
    binned = (
        frames[:nx, :ny]
        .reshape(nx // factor, factor, ny // factor, factor, -1)
        .mean(axis=(1, 3))
        .astype(frames.dtype)
    )
    data["frames"] = binned
    data["info"] = dict(
        data["info"],
        size_x=binned.shape[0],
        size_y=binned.shape[1],
        um_per_pixel=data["info"]["um_per_pixel"] * factor,
    )
    np.save(dst, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "lite" / "content" / "data"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, factor in BINNING.items():
        src, dst = args.data_dir / name, args.output_dir / name
        if factor == 1:
            shutil.copyfile(src, dst)
        else:
            bin_recording(src, dst, factor)
        logger.info(f"{dst}: {dst.stat().st_size / 1e6:.1f} MB (binning {factor})")


if __name__ == "__main__":
    main()
