"""CI only: a public stand-in for the private real-data baseline used by verify_frozen.py.

verify_frozen.py (and the frozen GUI check it runs) proves that the built application reproduces
the source results for one measurement. The real cube and its saved results
(validation/windows-baseline/real-cube-settings.yaml, .windows-baseline/real-cube-results/) are
private and not in the repository. On a build machine without them, this script writes the
cube of computed numbers (tests/number_cubes.py), settings for it and the results of the source code to
the same places, so the same check still runs. It never overwrites an existing baseline.

    python packaging/windows/prepare_ci_baseline.py [--model delta_p1_reflectance]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "validation/windows-baseline/real-cube-settings.yaml"
RESULTS = ROOT / ".windows-baseline/real-cube-results"
DATA = ROOT / ".windows-baseline/public-cube"


def main():
    sys.path.insert(0, str(ROOT / "tests"))
    from number_cubes import make_cube, write_mat
    from spectrafit.config import MODES, Config
    from spectrafit.pipeline import run

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="delta_p1_reflectance", choices=MODES,
                        help="model of the baseline run (default: the δ-P1 reflectance model)")
    args = parser.parse_args()
    if SETTINGS.exists() or RESULTS.exists():
        raise SystemExit(f"A baseline already exists ({SETTINGS} or {RESULTS}); this script does not replace it.")

    DATA.mkdir(parents=True, exist_ok=True)
    cube = make_cube(shape=(160, 160), mode="no_scattering", noise=0.001, seed=3, realistic=True)
    cfg = Config()
    cfg.data.file = str(write_mat(DATA / "cube.mat", cube["cube"], cube["wavelengths"]))
    cfg.reference.pixel = [0, 0]
    cfg.model.mode = args.model
    cfg.solver.cores = 2  # verify_frozen.py sets 1 and 2 cores itself; the results are identical
    cfg.output.folder = str(RESULTS)
    results = run(cfg)
    results.save(RESULTS, ["npz"])
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    cfg.save(SETTINGS)
    print(f"Public baseline: {args.model} on computed numbers ({DATA}).")
    print(f"  settings: {SETTINGS}")
    print(f"  source results: {RESULTS / 'results.npz'} ({len(results.maps)} maps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
