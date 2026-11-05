# Packaging and publishing

Run these commands in Bash on Linux or macOS from the repository root. Releases
are manual.

There are two PyPI packages:

- `pangolin`: a Python wheel and source archive, built with Hatchling.
- `pangolin-rust-backend`: a source archive only, built with Maturin. Installing
  `pangolin[rust]` compiles this extension during installation.

You need `uv`, Python 3.12 or newer, and Rust/Cargo plus the platform's linker and
build tools to test the backend installation. UV installs Hatchling and Maturin
automatically in isolated build environments. Publishing credentials must permit
uploads to both PyPI projects; use your existing authentication setup or
`UV_PUBLISH_TOKEN`.

## Prepare versions

Update the version in the root `pyproject.toml` for a new Pangolin release.
For a new backend release, update both `pangolin-rust-backend/pyproject.toml` and
`pangolin-rust-backend/Cargo.toml`, and refresh its lockfile:

```bash
cargo check --manifest-path pangolin-rust-backend/Cargo.toml
```

The root `pyproject.toml` pins the backend under
`[project.optional-dependencies].rust`; keep that pin aligned with the compatible
backend version. The two packages can have different versions. An unchanged,
already published backend does not need a new release.

## Build

Remove previous release artifacts so the upload commands select only this build:

```bash
rm -rf dist/rust dist/python
uv build --sdist pangolin-rust-backend --out-dir dist/rust
uv build --out-dir dist/python
ls -lh dist/rust dist/python
```

Expect one `.tar.gz` in `dist/rust`, and one `.whl` plus one `.tar.gz` in
`dist/python`. Do not upload backend wheels while the backend is source-only.

## Test the artifacts

Install the built Pangolin wheel with its Rust extra into a fresh environment.
The local backend source archive supplies the dependency before it is published.
`--no-cache` forces a fresh compilation rather than reusing a cached backend wheel.

```bash
release_check_dir=$(mktemp -d)
uv venv "$release_check_dir/venv" --python python3
pangolin_wheel=$(printf '%s\n' "$PWD"/dist/python/*.whl)
uv pip install --no-cache --python "$release_check_dir/venv/bin/python" \
    --find-links "$PWD/dist/rust" "$pangolin_wheel[rust]"

# Run outside the checkout so imports use the installed packages.
(
    cd "$release_check_dir"
    ./venv/bin/python - <<'PY'
import numpy as np
import pangolin
import _pangolin_rust
from pangolin import interface as pi
from pangolin.experimental import rust_backend

print(pangolin.__file__)
print(_pangolin_rust.__file__)
x = pi.normal(0, 1)
value, gradient = rust_backend.ancestor_value_and_grad(x)(0.5)
np.testing.assert_allclose(value, -0.125 - 0.5 * np.log(2 * np.pi))
np.testing.assert_allclose(gradient, -0.5)
PY
)
```

These are packaging smoke checks; also run the relevant project tests before a
release. If source changes after building, rebuild and test the new artifacts.

## Publish

Publish a new backend version first. Once that succeeds, publish Pangolin:

```bash
uv publish dist/rust/*.tar.gz
uv publish dist/python/*
```

Skip the first command if using an unchanged backend version already on PyPI.
Published filenames cannot be replaced with different contents; use a new version
for corrections.

`uv publish` only uploads existing artifacts; it does not build them. Without
explicit paths it selects artifacts from `./dist/`, so use the explicit paths
above for this repository's two-package layout.

After publication, check the installation from PyPI outside the checkout:

```bash
(
    cd "$release_check_dir"
    uv run --no-project --refresh --with 'pangolin[rust]' \
        python -c 'import pangolin, _pangolin_rust; print(pangolin.__file__)'
)
```

References: [UV packaging guide](https://docs.astral.sh/uv/guides/package/) and
[Maturin distribution guide](https://www.maturin.rs/distribution.html).
