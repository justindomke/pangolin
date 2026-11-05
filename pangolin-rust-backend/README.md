# Pangolin Rust backend

Install Pangolin with its optional Rust backend:

```sh
python -m pip install "pangolin[rust]"
```

To add the extension to an existing Pangolin installation:

```sh
python -m pip install pangolin-rust-backend
```

The backend is distributed as source and compiles during installation. It requires
Python 3.12 or newer, [Rust and Cargo](https://www.rust-lang.org/tools/install),
and the platform's build tools:

- Linux: a C compiler and linker (for example, Ubuntu's `build-essential`).
- macOS: Xcode Command Line Tools (`xcode-select --install`).
- Windows: Visual Studio Build Tools with the Desktop development with C++ workload.

Maturin is installed automatically as a build dependency.

From a Pangolin source checkout, install the local backend with:

```sh
python -m pip install ./pangolin-rust-backend
```

See [Pangolin](https://github.com/justindomke/pangolin) for usage documentation.
