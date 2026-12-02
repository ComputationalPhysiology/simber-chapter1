# simber-chapter1

Code and notebooks for Chapter 1 of the SIMBER book, *Advancing cardiac
microphysiological systems for characterizing human-specific cardiac physiology
and pharmacology* (Finsberg, Wall and Healy).

The chapter describes how recordings of cardiac microphysiological systems (MPS)
are converted into biomarkers: voltage and calcium fluorescence recordings are
reduced to traces, segmented into beats and summarized by action potential
features, and brightfield recordings are analyzed with optical flow to obtain
contractility features. The analyses use the open-source libraries
[cardiac-mps](https://github.com/ComputationalPhysiology/mps),
[ap_features](https://github.com/ComputationalPhysiology/ap_features) and
[mps_motion](https://github.com/ComputationalPhysiology/mps_motion).

## Run in the browser

The notebooks can be run directly in the browser, without installing anything,
at <https://computationalphysiology.github.io/simber-chapter1>. The browser
version runs on [JupyterLite](https://jupyterlite.readthedocs.io), and uses
spatially binned copies of the brightfield and high-throughput recordings to
stay within the memory available in the browser.

## Run locally

```bash
python3 -m pip install ".[notebooks]"
python3 scripts/download_data.py
jupyter lab notebooks
```

| Path | Content |
|------|---------|
| `notebooks/fluorescence.ipynb` | From fluorescence video to action potential features |
| `notebooks/motion.ipynb` | Motion and contractility from brightfield video |
| `notebooks/direction.ipynb` | Direction of contraction: principal axis and axial strain |
| `scripts/download_data.py` | Download the example recordings from Zenodo |
| `scripts/make_figures.py` | Reproduce the figures in the chapter |
| `scripts/benchmark.py` | Time and memory use of each step of the analysis |
| `scripts/make_lite_data.py` | Prepare the data for the browser version |

## Data

The example recordings are available on Zenodo
([doi:10.5281/zenodo.23211340](https://doi.org/10.5281/zenodo.23211340)), and
are also attached to each [release](https://github.com/ComputationalPhysiology/simber-chapter1/releases)
of this repository.

| File | Modality | Frames (x, y, t) | Frame rate | Pixel size |
|------|----------|------------------|------------|------------|
| `fl_data.npy` | Fluorescence | 307 x 61 x 1500 | 200 Hz | 4.52 µm |
| `motion_data.npy` | Brightfield | 511 x 293 x 267 | 84 Hz | 1.30 µm |
| `tpe.npy` | Fluorescence, one well of a high-throughput TPE plate | 286 x 286 x 750 | 100 Hz | 8.49 µm |

## Standalone executables

The command-line interface of `cardiac-mps` is also available as standalone
executables for Linux, macOS and Windows, which do not require Python. The
executables used for the chapter are attached to the
[releases](https://github.com/ComputationalPhysiology/simber-chapter1/releases)
of this repository, and the latest versions are available from the
[cardiac-mps releases](https://github.com/ComputationalPhysiology/mps/releases).

## Citation

If you use this code, please cite the chapter and the archived version of this
repository (see `CITATION.cff`).

## License

MIT
