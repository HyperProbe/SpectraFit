"""Command line:  spectrafit gui | run | new-config | chromophores"""

from __future__ import annotations

import argparse
import copy
import shutil
import sys
import traceback
from importlib import resources
from pathlib import Path


def _progress(frac: float, msg: str) -> None:
    if sys.stdout is None:
        return
    bar = "#" * int(30 * frac)
    sys.stdout.write(f"\r[{bar:<30}] {100 * frac:5.1f}%  {msg[:60]:<60}")
    sys.stdout.flush()
    if frac >= 1:
        sys.stdout.write("\n")


def _error(e: BaseException, debug: bool = False) -> None:
    """One readable line instead of a Python traceback (which --debug adds)."""
    if debug:
        traceback.print_exception(type(e), e, e.__traceback__)
    print(f"Error: {e or type(e).__name__}", file=sys.stderr)


def _batch_names(files) -> list:
    """A result folder name for every file: its name, with the folder in front when names repeat (as in HELICOID
    data, where every recording is called 'raw')."""
    paths = [Path(f) for f in files]
    stems = [p.stem for p in paths]
    count = {s.casefold(): [x.casefold() for x in stems].count(s.casefold()) for s in stems}
    names, taken = [], set()
    for p in paths:
        base = p.stem if count[p.stem.casefold()] == 1 else f"{p.resolve().parent.name}_{p.stem}"
        name, i = base, 2
        while name.casefold() in taken:
            name, i = f"{base}_{i}", i + 1
        taken.add(name.casefold())
        names.append(name)
    return names


def _run_one(cfg, out: Path, overwrite: bool) -> None:
    from .pipeline import fresh_folder, run

    res = run(cfg, progress=_progress)
    folder = out if overwrite else fresh_folder(out)
    paths = res.save(folder)  # before anything else is printed, so that a printing problem cannot lose the results
    for n in res.notes:
        print("  -", n)
    if folder != out:
        print(f"{out} already holds a result, which was kept (use --overwrite to replace it).")
    print(f"Results written to {folder} ({len(paths)} files)")


def _references_of_a_recording(data, files) -> tuple:
    """Whether the white and the dark reference in the settings belong to one recording, rather than to all of a batch.

    The window writes the references it finds next to a recording into the settings file. They belong to that recording
    (another lamp, another day); references kept anywhere else were chosen for all recordings. A dark reference that is
    missing in the settings because that recording has none says nothing about the others; one that was taken out of
    the settings on purpose stays out."""
    from .io import find_envi_references, is_reference_of, recording_file

    owners = [f for f in [data.file, *files] if is_reference_of(data.white_reference, f)]
    if data.dark_reference:
        return bool(owners), any(is_reference_of(data.dark_reference, f) for f in [data.file, *files])
    return bool(owners), bool(owners) and find_envi_references(recording_file(owners[0]))[1] is None


def _use_own_references(data, recording: str, white_belongs: bool, dark_belongs: bool) -> None:
    """Give a recording of a batch the white and dark references stored next to it, see _references_of_a_recording."""
    from .io import find_envi_references, is_envi, is_reference_of, recording_file

    file = recording_file(recording)
    if data.is_reflectance or not white_belongs or not is_envi(file) or is_reference_of(data.white_reference, file):
        return
    white, dark = find_envi_references(file)
    if white is None:
        print(f"  - Warning: no white reference next to this recording; the one in the settings file is used "
              f"({data.white_reference}).")
        return
    data.white_reference = white
    if dark_belongs:
        data.dark_reference = dark
    without = "" if data.dark_reference else (" No dark reference is used" + (", as in the settings file." if dark else "."))
    print(f"  - The white/dark references next to this recording are used, not those in the settings file.{without}")


def cmd_run(args) -> int:
    from .config import Config
    from .io import resolve_files

    try:
        cfg = Config.load(args.config)
        if args.output:
            cfg.output.folder = str(Path(args.output).resolve())
        out = Path(cfg.output.folder)
        files = resolve_files(args.batch) if args.batch else None
        if files is None:
            _run_one(cfg, out, args.overwrite)
            return 0
    except Exception as e:
        _error(e, args.debug)
        return 1
    failed = []
    belongs = _references_of_a_recording(cfg.data, files)
    for i, (f, name) in enumerate(zip(files, _batch_names(files))):
        print(f"[{i + 1}/{len(files)}] {f}")
        one = copy.deepcopy(cfg)
        try:
            _use_own_references(one.data, f, *belongs)
            one.data.file = f
            _run_one(one, out / name, args.overwrite)
        except Exception as e:  # the other files are still processed
            print()
            _error(e, args.debug)
            failed.append((f, e))
    print(f"\n{len(files) - len(failed)} of {len(files)} files done.")
    for f, e in failed:
        print(f"  not done: {f}: {e}")
    return 1 if failed else 0


def cmd_new_config(args) -> int:
    src = Path(str(resources.files("spectrafit") / "data" / "config_template.yaml"))
    dst = Path(args.path)
    if dst.exists() and not args.force:
        print(f"{dst} already exists (use --force to overwrite)")
        return 1
    shutil.copyfile(src, dst)
    print(f"Wrote {dst}. Edit it, then run:  spectrafit run {dst}")
    return 0


def cmd_chromophores(args) -> int:
    from .chromophores import ChromophoreLibrary, user_dir

    lib = ChromophoreLibrary()
    print(f"{'name':<10} {'range (nm)':<14} {'unit':<16} {'baseline':<10} label")
    for n in lib.names():
        c = lib.get(n)
        print(f"{n:<10} {c.range[0]:>5g}–{c.range[1]:<7g} {c.unit:<16} {c.baseline:<10g} {c.label}")
    for p in lib.problems:
        print(f"Warning: {p}")
    print(f"\nAdd your own: put files in {user_dir()} (see the guide for the format).")
    return 0


def cmd_gui(args) -> int:
    try:
        import napari
    except ImportError:
        print("The graphical interface needs napari. Install with:  pip install 'spectrafit[gui]'")
        return 1
    from .napari_plugin.widget import SpectraFitWidget, simplify_window

    viewer = napari.Viewer(title="SpectraFit")
    simplify_window(viewer)
    widget = SpectraFitWidget(viewer)
    viewer.window.add_dock_widget(widget, name="SpectraFit", area="right")
    if args.config:
        widget.load_settings(args.config)
    napari.run()
    return 0


def main(argv=None) -> int:
    import multiprocessing

    multiprocessing.freeze_support()
    for stream in (sys.stdout, sys.stderr):  # a console or file that cannot write 'δ' gets '?' instead of an error
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(prog="spectrafit", description="Spectral unmixing of hyperspectral images.")
    sub = p.add_subparsers(dest="cmd")
    g = sub.add_parser("gui", help="open the graphical interface (napari)")
    g.add_argument("config", nargs="?", help="settings file to load")
    r = sub.add_parser("run", help="run an analysis from a settings file")
    r.add_argument("config")
    r.add_argument("-o", "--output", help="output folder (overrides the settings file)")
    r.add_argument("--batch", help="folder or pattern of .mat files: run the same settings on each")
    r.add_argument("--overwrite", action="store_true",
                   help="replace an earlier result in the output folder (otherwise a new, time-stamped folder is made)")
    r.add_argument("--debug", action="store_true", help="show the technical details of errors")
    n = sub.add_parser("new-config", help="write a commented settings file to edit")
    n.add_argument("path", nargs="?", default="spectrafit_settings.yaml")
    n.add_argument("--force", action="store_true")
    sub.add_parser("chromophores", help="list available chromophores")
    args = p.parse_args(argv)
    if args.cmd is None:
        args.cmd, args.config = "gui", None
    return {"gui": cmd_gui, "run": cmd_run, "new-config": cmd_new_config,
            "chromophores": cmd_chromophores}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
