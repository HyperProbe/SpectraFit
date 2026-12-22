# Making a release

1. On `main`, raise the version in `spectrafit/pyproject.toml` **and** `spectrafit/src/spectrafit/__init__.py`, run
   `python tools/build_guide.py` in `spectrafit/`, and add `release-notes/v<version>.md` with the text of the release page.
2. On GitHub, open **Actions → Release → Run workflow** (branch `main`). It tests and builds for Windows, macOS and
   Linux and creates a draft release with five files. If any test fails, no draft is created.
3. Open **Releases**, check the draft and press **Publish release**.

The workflow stops if the version is already released. Running it again before publishing updates the draft.
