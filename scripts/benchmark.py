"""Benchmark the Chapter 1 analysis pipeline (fluorescence and motion).

Each stage of the pipeline used for the figures in Chapter 1 is timed on the
example recordings, and on copies of the recordings that are upsampled in space
(each pixel repeated ``scale x scale`` times) and in time (the frame sequence
repeated ``tile`` times). The scaled versions are used to estimate how the cost
grows with the size of a recording, so that it can be extrapolated to larger
recordings and to a full high-throughput plate. Alternatively, the recordings can
be resampled to a given frame size (``--size``), for example the full resolution
of the camera, and shortened (``--max-frames``) to fit in memory.

Every case is run in a fresh process so that the reported peak memory belongs
to that case alone. Cases where the process is killed (typically because the
machine runs out of memory) are reported with empty timings.

Usage (from the repository root):

    python scripts/benchmark.py --threads 4 --output results.csv
"""

import argparse
import csv
import logging
import multiprocessing as mp
import os
import platform
import resource
import statistics
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).absolute().parent.parent

# Frame spacing used when computing velocities from the brightfield recording
SPACING = 2

FIELDS = [
    "modality",
    "stage",
    "scale",
    "tile",
    "nx",
    "ny",
    "nt",
    "megapixel_frames",
    "threads",
    "median_s",
    "min_s",
    "peak_rss_mb",
]


def peak_memory_mb() -> float:
    """Peak memory of this process. ``ru_maxrss`` is avoided on Linux, since it
    is inherited from the parent process."""
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024.0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0**2 if sys.platform == "darwin" else 1024.0)


def set_threads(threads: int) -> None:
    """Limit the number of threads used by dask, OpenCV and numba."""
    import cv2
    import dask

    dask.config.set(scheduler="threads", num_workers=threads)
    cv2.setNumThreads(threads)
    try:
        import numba

        numba.set_num_threads(threads)
    except ImportError:
        pass


def scaled_recording(
    path: Path,
    scale: int,
    tile: int,
    outdir: Path,
    size: tuple[int, int] | None = None,
    max_frames: int | None = None,
) -> Path:
    """Save an upsampled copy of the recording in ``path`` and return its path."""
    import numpy as np

    data = np.load(path, allow_pickle=True).item()
    frames = data["frames"][:, :, :max_frames]
    um_per_pixel = data["info"]["um_per_pixel"] / scale
    if size is not None:
        # Nearest-neighbour resampling to the given frame size
        ix = np.arange(size[0]) * frames.shape[0] // size[0]
        iy = np.arange(size[1]) * frames.shape[1] // size[1]
        um_per_pixel = data["info"]["um_per_pixel"] * frames.shape[0] / size[0]
        frames = frames[ix][:, iy]
    elif scale > 1:
        frames = np.repeat(np.repeat(frames, scale, axis=0), scale, axis=1)
    t = data["time_stamps"][: frames.shape[-1]]
    if tile > 1:
        frames = np.tile(frames, (1, 1, tile))
        dt = np.mean(np.diff(t))
        t = t[0] + dt * np.arange(frames.shape[-1])
    info = dict(data["info"])
    info.update(
        num_frames=frames.shape[-1],
        size_x=frames.shape[0],
        size_y=frames.shape[1],
        um_per_pixel=um_per_pixel,
    )
    out = outdir / f"{path.stem}_s{scale}_t{tile}.npy"
    np.save(
        out,
        {
            "frames": frames,
            "time_stamps": t,
            "info": info,
            "pacing": np.zeros_like(t),
            "metadata": data.get("metadata", {}),
        },
    )
    return out


class Timer:
    def __init__(self) -> None:
        self.times: dict[str, float] = {}

    def __call__(self, stage: str, func, *args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        self.times[stage] = time.perf_counter() - t0
        return result


def run_fluorescence(
    path: Path, workdir: Path, video: bool, motion_scale: float
) -> tuple[dict, tuple]:
    import ap_features as apf
    import mps
    import mps.analysis
    import numpy as np

    timer = Timer()
    data = timer("Load recording", mps.MPS, str(path))
    frames, t = data.frames, data.time_stamps
    F = timer("Spatial average", lambda: frames.mean(axis=(0, 1)))
    timer(
        "Local averages (10 segments)",
        mps.analysis.local_averages,
        frames,
        times=t,
        N=10,
        background_correction=True,
        parallel=False,
    )

    def features():
        trace = apf.Beats(y=F, t=t, background_correction_method="full")
        beats = trace.beats
        for beat in beats:
            beat.apd(30)
            beat.apd(80)
            beat.triangulation(low=30, high=80)
            beat.ttp()
        _ = trace.beat_rate
        return beats

    beats = timer("Baseline, segmentation and features", features)

    def ensemble():
        filtered = apf.beat.filter_beats(beats, filters=["apd80", "apd30"], x=1.0)
        return apf.beat.align_beats(filtered, apd_point=50, N=200)

    timer("Ensemble average", ensemble)
    if video:
        timer(
            "Render mp4",
            mps.utils.frames2mp4,
            frames,
            str(workdir / "fluorescence.mp4"),
            framerate=data.framerate,
        )
    return timer.times, frames.shape + (np.dtype(frames.dtype).itemsize,)


def run_motion(
    path: Path, workdir: Path, video: bool, motion_scale: float
) -> tuple[dict, tuple]:
    import ap_features as apf
    import mps
    import mps_motion

    timer = Timer()
    data = timer("Load recording", mps.MPS, str(path))
    opt_flow = mps_motion.OpticalFlow(data, flow_algorithm="farneback")

    def velocity():
        v = opt_flow.get_velocities(spacing=SPACING, scale=motion_scale)
        return v.norm().mean().compute()

    v_mean = timer("Velocity (Farneback)", velocity)
    t_v = data.time_stamps[:-SPACING]
    ref_index = timer(
        "Reference frame",
        mps_motion.motion_tracking.estimate_referece_image_from_velocity,
        t=t_v,
        v=v_mean,
    )

    def displacement():
        u = opt_flow.get_displacements(
            reference_frame=data.time_stamps[ref_index],
            recompute=True,
            scale=motion_scale,
        )
        u_norm = u.norm()
        return u_norm.mean().compute(), u_norm.max().compute()

    u_mean, _ = timer("Displacement (Farneback)", displacement)

    def features():
        u = apf.Beats(
            u_mean,
            data.time_stamps,
            background_correction_method="subtract",
            force_positive=True,
        )
        v = apf.Beats(
            v_mean,
            t_v,
            intervals=u.chopped_data.intervals,
            background_correction_method="subtract",
        )
        for ub, vb in zip(u.beats, v.beats):
            ub.apd(50)
            ub.ttp(use_pacing=False)
            mps_motion.stats.find_two_peaks(vb.y)

    timer("Contractility features", features)
    if video:
        timer(
            "Render mp4",
            mps.utils.frames2mp4,
            data.frames,
            str(workdir / "motion.mp4"),
            framerate=data.framerate,
        )
    return timer.times, data.frames.shape + (data.frames.dtype.itemsize,)


RUNNERS = {"fluorescence": run_fluorescence, "motion": run_motion}
DATASETS = {"fluorescence": "fl_data.npy", "motion": "motion_data.npy"}


def run_case(
    modality: str,
    path: str,
    threads: int,
    workdir: str,
    video: bool,
    motion_scale: float,
):
    """Run one case in a fresh process and return the stage times."""
    set_threads(threads)
    logging.disable(logging.WARNING)
    times, shape = RUNNERS[modality](Path(path), Path(workdir), video, motion_scale)
    return times, shape, peak_memory_mb()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark_results.csv")
    parser.add_argument("--modality", nargs="+", default=list(RUNNERS))
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--tiles", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("NX", "NY"),
        help="Resample the frames to this size (overrides --scales)",
    )
    parser.add_argument(
        "--no-video", action="store_true", help="Skip rendering the mp4 video"
    )
    parser.add_argument(
        "--motion-scale",
        type=float,
        default=1.0,
        help="Scale factor for down-sampling images before estimating the motion",
    )
    parser.add_argument(
        "--max-frames", type=int, help="Only use the first MAX_FRAMES frames"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    logger.info(
        f"{platform.platform()}, {platform.machine()}, {os.cpu_count()} CPUs, "
        f"Python {sys.version.split()[0]}, using {args.threads} threads"
    )
    cases = [
        (modality, scale, tile)
        for modality in args.modality
        for scale in ([1] if args.size else args.scales)
        for tile in args.tiles
        if scale == 1 or tile == 1
    ]
    ctx = mp.get_context("spawn")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for modality, scale, tile in cases:
            path = scaled_recording(
                args.data_dir / DATASETS[modality],
                scale,
                tile,
                tmpdir,
                size=args.size,
                max_frames=args.max_frames,
            )
            runs = []
            try:
                for _ in range(args.repeats):
                    with ProcessPoolExecutor(1, mp_context=ctx) as pool:
                        future = pool.submit(
                            run_case,
                            modality,
                            str(path),
                            args.threads,
                            tmp,
                            not args.no_video,
                            args.motion_scale,
                        )
                        runs.append(future.result())
            except BrokenProcessPool:
                logger.warning(
                    f"{modality} scale={scale} tile={tile}: process was killed "
                    "(most likely out of memory)"
                )
            path.unlink()
            if not runs:
                rows.append(
                    {
                        "modality": modality,
                        "stage": "FAILED",
                        "scale": scale,
                        "tile": tile,
                    }
                )
                continue
            (nx, ny, nt, _), peak = runs[0][1], max(r[2] for r in runs)
            for stage in runs[0][0]:
                samples = [r[0][stage] for r in runs]
                rows.append(
                    {
                        "modality": modality,
                        "stage": stage,
                        "scale": scale,
                        "tile": tile,
                        "nx": nx,
                        "ny": ny,
                        "nt": nt,
                        "megapixel_frames": nx * ny * nt / 1e6,
                        "threads": args.threads,
                        "median_s": statistics.median(samples),
                        "min_s": min(samples),
                        "peak_rss_mb": peak,
                    }
                )
            total = sum(statistics.median([r[0][s] for r in runs]) for s in runs[0][0])
            logger.info(
                f"{modality:13s} {nx}x{ny}x{nt}: total {total:7.2f} s, "
                f"peak memory {peak:7.0f} MB"
            )

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Saved {args.output}")


if __name__ == "__main__":
    main()
