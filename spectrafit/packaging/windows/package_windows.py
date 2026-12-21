"""Package only the verified production bundle and record checksums."""

import base64
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from urllib.parse import quote

from PyInstaller.archive.readers import CArchiveReader

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(os.environ.get("SPECTRAFIT_VALIDATION_DIR", ROOT / "validation/windows-step3")).resolve()
APP = ROOT / "artifacts/windows/SpectraFit"
PROBE = ROOT / "artifacts/windows/SpectraFit-verify"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def unchanged_from_wheel(path):
    """True if a package-metadata file is byte-identical to the file in the published wheel.

    pip lists every file of a wheel in the package's RECORD with its SHA-256. Such a file cannot contain
    anything from this build computer, even when it mentions a folder that looks like its home folder:
    numpy, scipy and pandas, for example, ship a DELVEWHEEL record that names the folders of the GitHub
    runner they were built on, whose user is called runneradmin, like the user of a GitHub-hosted build.
    Files the installer wrote (RECORD, INSTALLER, REQUESTED, direct_url.json) have no hash and are checked.
    """
    folder = path.parent
    record = folder / "RECORD"
    if path.name == "RECORD" or not folder.name.endswith(".dist-info") or not record.is_file():
        return False
    digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode("ascii")
    with record.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) >= 2 and row[0] == f"{folder.name}/{path.name}":
                return row[1] == f"sha256={digest}"
    return False


def personal_paths(app, home=None):
    """Files written for this build that mention the builder's home folder (and so their user name).

    Checks package metadata, the application's own files and the top-level files; third-party
    libraries are copied unchanged from their published packages, and so are package-metadata files
    whose SHA-256 matches the package's RECORD (see unchanged_from_wheel).
    """
    home = str(home or Path.home()).replace("\\", "/").rstrip("/")
    needles = set()
    for text in {home, home.replace("/", "\\"), home.replace("/", "\\\\"), quote(home, safe="/:")}:
        for encoding in ("utf-8", "utf-16-le"):
            needles.update({text.encode(encoding), text.lower().encode(encoding)})
    internal = app / "_internal"
    candidates = [path for path in app.iterdir() if path.is_file()]
    candidates += [path for folder in internal.glob("*.dist-info") for path in folder.rglob("*") if path.is_file()]
    candidates += [path for path in (internal / "spectrafit").rglob("*") if path.is_file()]

    def mentions_home(path):
        data = path.read_bytes()
        return any(needle in data or needle in data.lower() for needle in needles)

    return sorted(path.relative_to(app).as_posix() for path in candidates
                  if mentions_home(path) and not unchanged_from_wheel(path))


if __name__ == "__main__":
    verification = json.loads((EVIDENCE / "verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "passed", "Complete frozen verification before packaging"
    desktop = json.loads((EVIDENCE / "production-gui-startup.json").read_text(encoding="utf-8"))
    assert desktop["status"] == "passed"
    executable_paths = [APP / "SpectraFit.exe", APP / "SpectraFit-cli.exe", PROBE / "SpectraFit-verify.exe"]
    for path in executable_paths:
        assert sha(path) == verification["executable_sha256"][path.name], "Executable changed after verification"

    archives = [CArchiveReader(str(path)) for path in executable_paths]
    pyz_hashes = [hashlib.sha256(archive.extract("PYZ.pyz")).hexdigest() for archive in archives]
    assert len(set(pyz_hashes)) == 1, "Production and verification module archives differ"
    for archive, entry in zip(archives, ("spectrafit_gui", "spectrafit_cli", "frozen_probe")):
        application_entries = set(archive.toc) & {"spectrafit_gui", "spectrafit_cli", "frozen_probe"}
        assert application_entries == {entry}, application_entries

    # The probe was built alongside production from the same inputs. Check all
    # shared libraries/data, not just the module archive, before relying on it.
    payload = {}
    for path in sorted((APP / "_internal").rglob("*")):
        if path.is_file():
            relative = path.relative_to(APP)
            digest = sha(path)
            assert digest == sha(PROBE / relative), f"Verification payload differs: {relative}"
            payload[relative.as_posix()] = {"bytes": path.stat().st_size, "sha256": digest}
    assert len(payload) == sum(path.is_file() for path in (PROBE / "_internal").rglob("*"))

    shutil.copyfile(ROOT / "packaging/windows/PORTABLE-README.txt", APP / "README.txt")
    shutil.copyfile(ROOT / "README.html", APP / "README.html")
    shutil.copyfile(ROOT / "LICENSE", APP / "LICENSE")
    for path in APP.iterdir():
        if path.is_file() and path.name != "BUILD-MANIFEST.json":
            payload[path.name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    source_hashes = {path.relative_to(ROOT).as_posix(): sha(path)
                     for folder in (ROOT / "src/spectrafit", ROOT / "launchers", ROOT / "packaging/windows")
                     for path in sorted(folder.rglob("*"))
                     if path.is_file() and "__pycache__" not in path.parts}
    manifest = {"application": "SpectraFit", "version": metadata.version("spectrafit"),
                "platform": "Windows x64", "python_version": sys.version,
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
                "pyinstaller_version": metadata.version("pyinstaller"),
                "hooks_version": metadata.version("pyinstaller-hooks-contrib"),
                "common_python_archive_sha256": pyz_hashes[0],
                "verification_payload_matches_production": True,
                "build_environment_distributions": {d.metadata["Name"]: d.version for d in metadata.distributions()},
                "source_sha256": source_hashes, "files": payload,
                "signed": False, "clean_machine_validation": "Deferred by user; next step"}
    (APP / "BUILD-MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    leaks = personal_paths(APP)
    assert not leaks, f"Files mention this computer's home folder; rebuild with the current spec: {leaks}"

    archive_path = ROOT / "artifacts" / f"SpectraFit-{manifest['version']}-windows-x64.zip"
    print(f"Creating {archive_path}", flush=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                         strict_timestamps=False) as archive:
        for path in sorted(APP.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(APP.parent).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert not any("SpectraFit-verify" in name or "frozen_probe" in name for name in archive.namelist())
        # A nested checkout plus Jedi's autocomplete stub paths can exceed the
        # classic Windows path limit. Verify normal extraction in a short folder.
        unpacked = Path(tempfile.mkdtemp(prefix="sf-"))
        for name in archive.namelist():
            assert (unpacked / name).resolve().is_relative_to(unpacked.resolve())
        assert max(len(str(unpacked / name)) for name in archive.namelist()) < 260
        archive.extractall(unpacked)
    environment = os.environ.copy()
    windows = environment.get("SystemRoot", r"C:\Windows")
    environment.update(PATH=f"{windows}\\System32;{windows}", PYTHONHOME=r"Z:\missing-python-home",
                       PYTHONPATH=r"Z:\missing-python-modules", SPECTRAFIT_HOME=str(unpacked / "app-home"))
    smoke = subprocess.run([str(unpacked / "SpectraFit/SpectraFit-cli.exe"), "chromophores"],
                           cwd=unpacked, env=environment, capture_output=True, timeout=45)
    assert smoke.returncode == 0 and b"HbO2" in smoke.stdout, smoke.stderr
    checksum = sha(archive_path)
    archive_path.with_suffix(".zip.sha256").write_text(f"{checksum}  {archive_path.name}\n", encoding="ascii")
    result = {"status": "passed", "zip": str(archive_path), "zip_bytes": archive_path.stat().st_size,
              "zip_sha256": checksum, "file_count": len(payload) + 1,
              "uncompressed_bytes": sum(path.stat().st_size for path in APP.rglob("*") if path.is_file()),
              "verification_payload_matches_production": True,
              "relocated_zip_cli_exit_code": smoke.returncode,
              "extraction_directory": str(unpacked),
              "common_python_archive_sha256": pyz_hashes[0]}
    (EVIDENCE / "package-verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
