# Portfolio validation

The four short demonstrations were executed successfully with Python 3.12.14 on Linux. The timings below describe this environment and are not performance guarantees.

| Project | Demo runtime | Result |
| --- | ---: | --- |
| 01-atmospheric-reentry | 0.70 s | Completed; figures and execution metadata generated |
| 02-electrostatics | 0.92 s | Completed; figures and execution metadata generated |
| 03-stochastic-traffic | 1.63 s | Completed; figures and execution metadata generated |
| 04-gauss-map | 1.09 s | Completed; figures and execution metadata generated |

## Checks performed

- All four archived source scripts are included byte-for-byte, with only their filenames standardized to `src/simulation.py`.
- The launcher was run once successfully for every project in `demo` mode.
- The traffic demo checked particle conservation; its conservation error was zero.
- The Gauss demo executed the original float64 and high-precision root-solver assertions.
- Every README link to a local project, report, script or figure was checked.
- All report pages after the cover were pixel-compared with their source PDFs and were unchanged. Student-number details were removed from the portfolio cover pages.

## Scope

The reduced demonstrations are illustrations. The full original workflows remain available through `--mode full`, but the complete large grids, long stochastic runs and all report calculations were not rerun as part of this packaging check. The existing report figures are labelled separately from newly generated demo figures.

## Environment

Python: `3.12.14`. Top-level dependency versions used for the checks:

- numpy: `2.3.5`
- matplotlib: `3.10.8`
- numba: `0.68.1`
- mpmath: `1.3.0`

Use `requirements.txt` for ordinary installation, or `requirements-tested.txt` for the tested top-level package versions. Each new execution records its actual versions and source-file hash in `execution.json`.
