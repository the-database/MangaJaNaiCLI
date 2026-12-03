# MangaJaNaiCLI

Batch image and manga upscaling from the command line, with ONNX models on CUDA (NVIDIA GPUs) or,
on Windows, DirectML (any GPU). The command-line counterpart of
[MangaJaNai GUI](https://github.com/the-database/MangaJaNaiGUI) and the successor to the
Python [MangaJaNaiTRT](https://github.com/the-database/MangaJaNaiTRT). It's built from the same
parts as the GUI: [yosh](https://github.com/the-database/yosh)'s imaging core for decoding,
archives, grayscale detection and screentone-safe resizing, and
[libaji](https://github.com/the-database/animejanai-inference) for inference. Models:
[MangaJaNai](https://github.com/the-database/MangaJaNai).

The command is `mangajanai`. The same program is MangaJaNai GUI's upscaling backend,
`mangajanai_upscale`, which the GUI runs with `--settings`.

- Images (png jpg webp bmp avif tif jxl), archives (zip cbz rar cbr 7z cb7, written back as .cbz in page
  order) and folders (recursive; the output keeps the subfolders).
- Animations (WebP, APNG, JPEG XL or AVIF, and GIF inside archives, with more than one frame) are
  copied unchanged, keeping their format, instead of being upscaled as one frame. Images with an EXIF orientation (JPEG, PNG,
  WebP, TIFF) are upscaled upright.
- One model for everything, MangaJaNai's per-page rules (gray pages by height, color pages), your own
  rules, or a workflow exported from MangaJaNai GUI.
- Resize after the model to a scale, width, height or a box; webp or jxl (lossy/lossless, jxl by
  quality or distance), png, jpg, avif.
- Transparency: uniform alpha is kept as is; varying alpha is recovered with the black/white two-pass
  trick, denoised and un-premultiplied.
- Engines are built once per model, tile size and GPU, and cached; tiles are sized to the GPU's free
  memory. Several GPUs, or several streams on one, share the work.
- CUDA (`--backend cuda`, what Auto picks on an NVIDIA GPU) runs supported models on libaji's
  built-in CUDA kernels on RTX 30 series and newer, with nothing to build, and the others on
  TensorRT engines where TensorRT is installed (TensorRT-RTX on Windows where that is). The default
  models all run on the built-in kernels. Each run says which models run on the native kernels
  (`Native kernels: <model>`) and why any other doesn't. `AJI_NATIVE=off` turns them off.
  `--backend tensorrt` (the name before CUDA) still works.

## Install

1. Download `mangajanai-windows-x64.zip` or `mangajanai-linux-x64.tar.zst` from
   [Releases](https://github.com/the-database/MangaJaNaiCLI/releases) and unpack it anywhere.
2. Run `mangajanai setup`. It detects the GPU and downloads what this PC needs, into the same folder:
   - DirectML (Windows, for any GPU);
   - the MangaJaNai and IllustrationJaNai models (skip them with `--no-models`);
   - on an NVIDIA GeForce RTX 20 / GTX 16 series GPU, TensorRT: its runtime, the builder files for
     the GPU's generation and, on Windows, TensorRT-RTX (older NVIDIA GPUs, like the GTX 10 series,
     run on DirectML).

   `mangajanai setup --check` lists what it would download without downloading. Run `mangajanai setup`
   again after an update to fetch what changed. Every download is checked against a pinned SHA-256.

   On RTX 30 series and newer, TensorRT (a few GB, with TensorRT-RTX) is optional, and setup leaves
   it out: the default models all run on the built-in CUDA kernels. It's only needed for custom
   models they can't run (those fail without it; on Windows, Auto runs them on DirectML instead).
   `mangajanai setup --tensorrt` adds it, and later runs of setup keep it; an install that already
   has it keeps it too. `mangajanai setup --no-tensorrt` leaves it out and removes it if it's there;
   later runs remember that until `--tensorrt`. RTX 20 / GTX 16 series GPUs need TensorRT for CUDA,
   so setup installs it there; with `--no-tensorrt` they upscale on DirectML on Windows, and on
   Linux setup won't leave it out.
3. Run `mangajanai <input> -o <output>`.

All you need beforehand is a GPU driver. On Linux, mangajanai runs on CUDA only, so it needs an
NVIDIA GeForce RTX 20 / GTX 16 series or newer GPU (compute capability 7.5+; without TensorRT, RTX 30
series or newer, 8.0+) and driver. The runtime comes from setup; no CUDA or TensorRT install is needed.

On Windows, if you skip setup and MangaJaNai GUI is installed, mangajanai uses the GUI's inference
runtime and models. To use a runtime from elsewhere instead (e.g. an mpv-AnimeJaNai
`animejanai\inference` folder), pass `--aji-dir <folder>`. On Linux, a system TensorRT 11 from NVIDIA's
CUDA apt repository works too: `trtexec` is then found on `PATH`.

### The shared runtime folder

An app's install of mangajanai (yosh's AI add-on) can share the TensorRT runtime and the models
with your other JaNai apps, in one per-user folder (`%LOCALAPPDATA%\the-database\aji`, or
`~/.local/share/the-database/aji`). To put those few GB on another drive:

```sh
mangajanai store location            # where it is, and whether its folder is there
mangajanai store move D:\JaNai       # move it to a new or empty folder; nothing is downloaded again
mangajanai store move --default      # move it back
mangajanai store reset               # the moved folder is gone for good: start an empty one
```

Close the other JaNai apps first. The default path becomes a link to the new folder, so every app
keeps working. While that folder is missing (an unplugged drive), mangajanai stops with a message
saying so.

## Use

Keep your settings in a file so a run is just `mangajanai`:

```sh
mangajanai init          # writes a commented mangajanai.ini
# edit it in any text editor
mangajanai               # runs it
mangajanai --format png  # the same, one setting changed for this run
```

```ini
[input]
path = D:\manga\My Series
path = D:\manga\one more chapter.cbz

[output]
folder = D:\manga\upscaled
format = webp
quality = 90
suffix = _x2

[model]
file = 2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16.onnx

[resize]
height = 2400
```

The file is `-c <file>`, else `mangajanai.ini` in the current folder, else next to the program.
Flags override it, and it overrides a GUI workflow it imports. Values are written as you'd say them:
paths as they are (quotes from "Copy as path" are fine), `yes`/`no`, `2x`, `90%`; a list is the same
line repeated; an empty value means the default. Mistakes stop the run with the line number and, for
a misspelled setting, the right name. `mangajanai init` documents every setting.

Or use flags only:

```sh
mangajanai chapter.cbz -o out --model 4x_IllustrationJaNai_V3denoise_FDAT_M_47k_fp16.onnx
mangajanai manga/ -o out --preset manga --height 2400 --format webp -q 90
mangajanai manga/ -o out --workflow "Upscale Manga.mwf" --device all
mangajanai devices                       # GPUs, numbered for --device
mangajanai bench 2x_model.onnx --tile 512 --iters 20
```

`mangajanai --help` lists every flag.

### Speed

- **Tile size** (`--tile`, `[gpu] tile`) is one engine per model and tile. The default, `auto`,
  sizes tiles to the GPU's free memory (counting what other programs use), from what each model
  was measured to need:
  - On TensorRT each model splits the page into the fewest even tiles of up to 1024 (768 or
    512 when memory is short). For pages larger than 1024, models running on native kernels
    can use 1536 or 2048. The model at that tile size plus the page's tiling scratch must fit
    in a quarter of the GPU and in free memory after other workers' reservations and headroom.
    Striped ESRGAN and full-output models at 4× or higher take a larger tile only when it holds
    the entire page. Moving a join can shift ESRGAN’s generated screentone. For 4× FDAT-M the
    last join made the difference in a 64-page JPEG run. The existing per-model/GPU memory
    record rules out unsuitable probes before libaji allocates them. Each worker keeps one auto
    tile size loaded per model and can reconsider it for a later page.
  - On TensorRT-RTX and DirectML, where that kind of engine is slow or missing, pages run on 512,
    and a page size that keeps coming up (a volume, from its second or third page) gets an engine
    fitted to it, built in the background. With MangaJaNai ESRGAN 2x on 1200x1800 pages (RTX
    5090, TensorRT-RTX), the fitted 1216x992 tile ran a page in 122 ms against 242 on 512. A
    fitted engine that isn't faster than 512 on its first pages is dropped, and pages of mixed
    sizes stay on 512. A fitted engine built before (by this or yosh, recorded beside the engines
    in `aji-fitted-engines.txt`) is used from the first page.

  `--tile 512` or `--tile 1216x992` uses that one tile for everything instead, and with
  `--even-tiles` (TensorRT) splits pages into even tiles of at most that. Tiles overlap by 128 px
  and blend only at the centre of the overlap, which keeps generated screentone seamless; a
  smaller `--overlap` is faster but can show seams.
- **TensorRT-RTX** (Windows, RTX 20 series and newer; `--backend tensorrt-rtx`) builds engines in
  seconds instead of minutes. Its speed relative to TensorRT depends on the model and the pages: on
  an RTX 5090 it was 26-32% faster with MangaJaNai ESRGAN on a volume's pages and about the same
  with FDAT_M and SPAN_S, while TensorRT was 6-30% faster on mixed page sizes. A model that fails on
  it falls back to TensorRT. `setup` installs it with TensorRT (see Install). Where it's installed,
  CUDA and Auto take it on the GPUs it's the default for (RTX 20 / GTX 16 series and newer), else
  TensorRT; Auto then DirectML, as MangaJaNai GUI and yosh do.
- **`--workers <n>`** (`[output] workers`) sets how many threads decode and encode images. The
  default, half the CPU's threads up to 8 and at least 4 per GPU, keeps one GPU busy with any
  format. Several GPUs can outrun the encoders: on 4x RTX 5090 (48 threads, 1050x1500 pages at
  2x), lossless JPEG XL ran at 4.3 pages/s with 8 workers, 8.3 with 16, 11.2 with 24 and 14.3
  with 48 (WebP and lossy JPEG XL reach the GPUs' 17 pages/s at 16). Each worker holds an image,
  so more workers use more memory (about 180 MB each for 3360x4800 lossless JPEG XL pages).
- **`--streams 2`** runs two inference threads per GPU. It doubles VRAM. On TensorRT and
  TensorRT-RTX, current libaji tiles on the GPU, so this rarely helps any more. DirectML still
  tiles on the CPU, where one image's tiling can overlap the other's inference, so it may help
  there; that hasn't been measured.

## From the Python MangaJaNaiTRT

| MangaJaNaiTRT config.ini | mangajanai.ini / flag |
|---|---|
| `[paths] input_path` | `[input] path` / positional inputs |
| `[paths] input_onnx` | `[model] file` / `--model` |
| `[paths] output_dir` | `[output] folder` / `-o` |
| `[paths] engine_cache_dir` | `[gpu] engine_folder` / `--cache-dir` |
| `[output] format`, `quality`, `webp_lossless` | `[output] format`, `quality`, `lossless` |
| `[output] note` | `[output] suffix = _note` / `--suffix` |
| `[output] skip_existing` | `[output] skip_existing` / `--skip-existing`, `--overwrite` |
| `[tiling] dynamic_shape_opt` / `max` | `[gpu] tile` / `--tile` (libaji builds one static engine per tile) |
| `[tiling] tile_overlap` | `[gpu] overlap` / `--overlap` |
| `[trt] device_id = 0,1` | `[gpu] devices = 0,1` / `--device 0,1` |
| `[tiling] dynamic_shape_min`, `tile_align`; `[trt] batch_size`, `workspace_gb`, `opt_level`; `[runtime]` | not needed: libaji handles engine building, padding and pipelining |
| `--clean-engines` | not needed: stale engines are removed automatically |

Not carried over: URL inputs, DDS inputs, and the VRAM monitor.

## Build

```sh
cargo build --release                  # target/release/mangajanai(.exe) and mangajanai_upscale(.exe)
cargo build --release --features avif  # with AVIF input decoding (needs nasm + dav1d, as CI builds it)
cargo build --release --no-default-features  # without JPEG XL output (no CMake or clang-cl needed)
cargo test
```

The C/C++ dependencies are libwebp, UnRAR and libjxl, built from source by their crates (a C/C++
compiler is needed). libjxl (JPEG XL output, the default `jxl` feature) also needs CMake and, on
Windows, clang-cl: the Visual Studio component "C++ Clang tools for Windows". libaji is loaded at run
time, so building needs no CUDA or TensorRT.

## Related projects
- [mpv-AnimeJaNai](https://github.com/the-database/mpv-AnimeJaNai): Real-time anime upscaling in mpv
- [VideoJaNai](https://github.com/the-database/VideoJaNai): Upscale video files
- [MangaJaNai GUI](https://github.com/the-database/MangaJaNaiGUI): Upscale manga and images
- [yosh](https://github.com/the-database/yosh): Fast manga, comic and image reader
- [traiNNer-redux](https://github.com/the-database/traiNNer-redux): Train your own upscaling models

## License

GPL-3.0, like MangaJaNai GUI. See [LICENSE](LICENSE).
