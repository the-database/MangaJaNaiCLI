# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

MangaJaNaiCLI: one Rust program under two names (`src/cli.rs::main`):

- `mangajanai_upscale` is MangaJaNai GUI's upscaling backend
  ([MangaJaNaiConverterGui](https://github.com/the-database/MangaJaNaiConverterGui)). The GUI runs it
  as `mangajanai_upscale.exe` with `--settings appstate2.json --aji-dir --backend --cache-dir
  --models-dir x2 [--device <id>]`, plus `--list-devices` and `--model-info` for queries. It reads
  the stdout line protocol in `progress.rs` (`PROGRESS=`, `TOTALZIP=`, `ENGINE_BUILD`, `ENGINE_READY`,
  `BACKEND_FALLBACK`, `HINT`, `ERROR`, and since 0.9.2 `NATIVE <model>: <what>`, `NATIVE_UNUSED
  <model>: <why>` and `NATIVE_OFF`: whether each model runs on libaji's native kernels, once per model
  a run, `<model>` being the ONNX file's stem; nothing on DirectML).
  **This interface is a contract: don't change the exe name, the flags the GUI passes, or a line of
  the protocol.** Check a change by running the same `appstate2.json` through the old and new
  binaries and comparing stdout and output digests (cbz entries compare by name/CRC; zip timestamps
  differ).
- `mangajanai` is the command line: flags plus `mangajanai.ini` (`config.rs`), with human progress
  output on stderr (`progress.rs`'s Human mode). The format is deliberately forgiving plain INI, for
  non-technical users: values are taken as typed, switches accept yes/no, a list is a repeated line,
  and errors name the line. Don't move it to a typed format.

Pipeline (`run.rs`): walk inputs → parallel prepare (decode, gray detection, chain choice, pre-resize,
levels; `process.rs`) → one inference thread per GPU stream (`upscaler.rs`, libaji's image ABI) →
parallel finish (final resize, encode; `encode.rs`) → writes in input order. An animation
(`yosh_image::decode::animation`: GIF/WebP/APNG/JPEG XL/AVIF with more than one frame) skips the
pipeline: `prepare_stage` makes it a raw copy (`Done::Animated`), an archive entry under its own name,
a file under its assigned output name with the source's extension. It logs `<input>: animated <kind>,
copied unchanged ...` and prints the same `PROGRESS=` line as an upscaled image, so the GUI's counts
hold. yosh-image's decoders apply EXIF orientation, and the encoders write no metadata, so nothing
can rotate an output twice.

## Dependencies

- **yosh-image** is a git dependency pinned to a commit of
  [the-database/yosh](https://github.com/the-database/yosh). It provides decoders, archives,
  screentone-safe resizing and the runtime-loaded libaji bindings (`yosh_image::aji`). A change there
  is a yosh PR first, then a bump of `rev` in `Cargo.toml`: `bump-pins.yml` (`yosh-image`) opens
  that PR after a yosh release, or by hand for any yosh ref.
- **libaji** ([animejanai-inference](https://github.com/the-database/animejanai-inference),
  `include/aji_image.h`) is loaded at run time from `--aji-dir`. The default is next to the
  program, else (command line, Windows) an installed MangaJaNai GUI's `inference` folder.
  `AJI_VERSION` in `src/setup.rs` pins the libaji release: both archives bundle it (the release
  workflow reads it from there) and `setup` fetches TensorRT-RTX from it.

## Commands

```sh
cargo build --release
cargo test
cargo clippy --all-targets
```

## Releases

`.github/workflows/release.yml` builds and publishes on a `v*` tag, which must equal `Cargo.toml`'s
version. Assets:

- `mangajanai-cli-windows-x64.zip` holds `mangajanai_upscale.exe` alone. MangaJaNaiConverterGui's
  `BuildMangaJaNai/Program.cs` downloads it by tag (`CliVersion`). Keep its name and contents.
- `mangajanai-windows-x64.zip` holds `mangajanai.exe` + libaji + the VC++ runtime DLLs.
- `mangajanai-linux-x64.tar.zst` holds `mangajanai` + libaji.

`mangajanai setup` (`src/setup.rs`) installs the rest next to the program, tracked in `setup.json`.
It picks the components from the GPUs it finds through NVML (`src/nvml.rs`):

- The runtime packs: TensorRT's runtime, plus one builder-resource pack per GPU generation, and
  ONNX Runtime + DirectML. They live on the shared runtime release every libaji app pins,
  animejanai-inference `runtime-<n>` (its `scripts/runtime_packs.py` and `runtime-packs.yml`; this
  repo's own `runtime-1` was the CLI-only one before it). `setup.rs` pins `RUNTIME_REPO`,
  `RUNTIME_TAG` and the SHA-256 of each `packs-<platform>.json` index, for both modes. A component
  whose installed files are exactly a new release's isn't downloaded again (`refresh_unchanged`).
- TensorRT-RTX, from the libaji release.
- The models: the same archives MangaJaNai GUI installs.

TensorRT (its runtime, the builder packs and TensorRT-RTX) is optional on compute 8.0+, where the
default models all run on libaji's built-in CUDA kernels; it's only for custom models they can't run.
`setup.rs`'s `Trt` decides: `--tensorrt` / `--no-tensorrt` (remembered in `setup.json` as
`include_tensorrt` / `declined_tensorrt`, 0.10's key) win; with no choice made it's kept if setup
installed it before, else installed only where no GPU is 8.0+ (RTX 20 / GTX 16 series only), and
left out otherwise. `--no-tensorrt` removes it. Without it, `--backend cuda` (what `tensorrt` now
means too) runs on the built-in kernels alone on compute 8.0+ (`nvml::CudaSupport`,
`upscaler::CudaRuntime`); compute 7.5 needs TensorRT (DirectML on Windows; on Linux setup refuses to
leave it out). Never call it recommended.

To change a TensorRT/ORT/DirectML version:

1. Bump `TAG` and the pins in animejanai-inference `scripts/runtime_packs.py`.
2. Run its `runtime-packs.yml`.
3. Merge the PR it asks `bump-pins.yml` here for (`runtime-packs`), which updates `RUNTIME_TAG` and
   the index hashes.

`--mirror <folder>` installs from local archives, for testing before anything is published. A pack
unchanged since an earlier runtime release keeps that release's archive (its index `url`), so a
mirror needs those archives too, not just the pinned release's assets.

**Store mode** (`setup --store --app-id ID --app-path EXE`): an app's install of the CLI (yosh's
add-on) shares TensorRT, its builder packs, TensorRT-RTX and the models with the other apps
through the per-user pack store ([aji-runtime](https://github.com/the-database/aji-runtime),
a library dependency). The packs come from the shared runtime release, animejanai-inference
`runtime-<n>` (the same `RUNTIME_*` pins; test unpublished packs with `--mirror` holding that
release's assets and index). In store mode:

- Matching files already in the folder are adopted, then this folder's private copies are removed.
  libaji's files always stay.
- ONNX Runtime + DirectML stay private.
- `aji-runtime.json` beside libaji points it at the store, which needs a libaji with
  `core/runtime_packs`. TensorRT-RTX needs `aji_trtrtx.dll` in the folder (`release.yml` bundles
  it from libaji's `aji-trtrtx-backend-windows-x64.zip`).
- The model search adds the app's model packs.
- The engine cache defaults to `cache/` beside the program, since store packs are read-only.
- `setup.json` records the mode, and a plain `setup` stays in it.
- `setup --remove` drops the ref; the app's uninstaller runs it before deleting the folder.

`mangajanai store location [--json] | move FOLDER | move --default | reset` (`src/store.rs`) are
aji-runtime's `location`, `move` and `reset` through the library, with the same output and
refusals, for apps that don't link aji-runtime (yosh's Storage row). `store move --progress lines`
prints `STORE_WAIT`, `STORE_MOVE <copied> <total>`, `STORE_DONE`. While a moved store's folder is
missing, setup in store mode, `devices`, `bench` and an upscale with `aji-runtime.json` beside
libaji stop early with "isn't available. Is its drive connected?" (`store::check_available`).

`AJI_RUNTIME_STORE` points the store elsewhere: use it for tests, never the real one. Without
`--store` (a portable CLI) nothing changes.

**yosh installs its AI add-on with this program**: it downloads `mangajanai-windows-x64.zip` /
`mangajanai-linux-x64.tar.zst` from a release it pins (by SHA-256) into its add-on folder and runs
`mangajanai setup --progress lines` there, reading the `SETUP_*` stdout lines (`setup.rs`, `Lines`).
Those archives' layout (libaji at the root) and that protocol are a contract too: extend it, don't
change a line.

Releases before the move (0.1.x) are on the-database/yosh under `mangajanai-cli-v*` tags.

### Bump PRs

A `v*` release asks yosh and MangaJaNai GUI to open PRs that pin it (`notify-downstream.yml`).
Here, `bump-pins.yml` runs `scripts/bump_pins.py <source> <tag>` and opens a PR on `bump/<source>`
for a libaji release (`libaji`, sent by animejanai-inference), the runtime packs
(`runtime-packs`), yosh-image (`yosh-image`, sent by a yosh release) and the aji-runtime library's
commit (`aji-runtime`, sent by an aji-runtime release). The script downloads each
pinned asset for its SHA-256; run it locally to check a bump. Both workflows need the
`JANAI_BUMP_TOKEN` secret.

## Conventions

- Commit author is `the-database <25811902+the-database@users.noreply.github.com>`, with a short
  imperative subject and no Co-Authored-By trailer.
- Be sparing with CI runs: validate locally, and don't tag just to test.
