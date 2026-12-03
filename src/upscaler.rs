//! The inference side: one libaji context on the chosen backend/device, the models loaded so far
//! (by file and tile), auto mode's tiles, and the upscale itself — including recovering alpha for
//! transparent images.
//!
//! Auto mode (`--tile auto`, the default) sizes tiles to the GPU's free memory (yosh-image's
//! `tiles::MemoryUse`, from what libaji reports about the models it loaded) and
//!
//! - on TensorRT splits each page into even tiles of up to 1024, or up to 2048 on native
//!   kernels when a large page benefits and the model fits ([`Upscaler::even_tile_for`]);
//! - on TensorRT-RTX and DirectML, where even tiles are slow or missing, runs pages on the 512
//!   square and builds engines fitted to page sizes that come up often enough ([`Fit`]).
//!
//! An engine auto mode chose that fails at inference (out of memory, say) is dropped for the run
//! and its pages go to the 512 square.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use yosh_image::aji::{Aji, Backend, Context, ContextParams, Device, LoadParams, Memory, Model, ModelState, Pixels, PixelsMut, Upscaled};
use yosh_image::tiles::{Budget, EVEN_TILES, big_tiles_for, even_tile, fits_memory, scratch};

use crate::tiles::{self, FALLBACK, MemoryUse, Shape, Tile};
use crate::{nvml, precision, progress};

/// Auto mode's state for one model and fitted shape (TensorRT-RTX and DirectML).
///
/// An engine fitted to a page size is loaded at once when it's been built before (in the engine
/// record, yosh-image's `tiles::fitted_known`, which yosh's upscaler shares). Otherwise pages of
/// that size first run on the square tile, adding up the time the fitted shape would have saved
/// (`lost`), and its build starts in the background (pages keep going on the square) when either
///
/// - `lost` reaches what a build costs ([`BUILD_COST`]): the ski-rental rule, which never loses
///   more than one build's worth per size whatever comes next, or
/// - the run's pages still to come, at the share of this size seen so far, would save that much:
///   a volume's pages are all one size, so its engine starts building on its second or third page.
///
/// The fitted shape is the largest that fits the GPU's free memory (measured with the square's
/// engine loaded). Once ready, the engine has to beat the square on its first [`CHECK_PAGES`]
/// pages, or it's dropped. So a volume gets its engine within a few pages, and a folder of mixed
/// sizes builds nothing.
enum Fit {
    /// `seen`: pages of this size so far; `ran`: of those, the ones timed on the square, which took
    /// `square` seconds in all, of which the fitted shape would have saved `lost`.
    Renting { lost: f64, square: f64, seen: u32, ran: u32 },
    /// `bytes`: the memory it's predicted to take, held in [`RESERVED`] until it's loaded.
    /// `square`: seconds per page on the square, for the check.
    Building { model: Model, bytes: u64, square: Option<f64> },
    Ready { model: Model, last_use: u64, check: Option<Check> },
    Failed,
}

/// A ready fitted engine's first pages (`runs`, which took `took` seconds), against the square's
/// `square` seconds per page.
struct Check {
    square: f64,
    runs: u32,
    took: f64,
}

/// A ready fitted engine is timed on this many pages, and kept if it's at least [`CHECK_GAIN`]
/// faster per page than the square was.
const CHECK_PAGES: u32 = 3;
const CHECK_GAIN: f64 = 0.05;

/// Fitted engines kept loaded per model; past it, the least recently used is unloaded.
const MAX_FITTED: usize = 2;

/// What building a fitted engine costs, in seconds of square-tile time to lose before buying it.
/// TensorRT-RTX and DirectML build in seconds; the build runs in the background while pages
/// continue, and its engine is cached for later runs, so this is below the build's own duration.
const BUILD_COST: f64 = 3.0;

/// Fitted engines some upscaler is building, so threads on several GPUs don't build one twice.
static FITTING: Mutex<Vec<(PathBuf, Shape)>> = Mutex::new(Vec::new());

fn fitting_done(key: &(PathBuf, Shape)) {
    FITTING.lock().unwrap_or_else(|p| p.into_inner()).retain(|k| k != key);
}

/// Memory, by device id, of engines decided on but not loaded yet: streams on one GPU would each
/// see it as free.
static RESERVED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

fn reserved(device: u64) -> u64 {
    RESERVED.lock().unwrap_or_else(|p| p.into_inner()).iter().filter(|r| r.0 == device).map(|r| r.1).sum()
}

fn reserve(device: u64, bytes: u64) {
    RESERVED.lock().unwrap_or_else(|p| p.into_inner()).push((device, bytes));
}

fn unreserve(device: u64, bytes: u64) {
    let mut r = RESERVED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(i) = r.iter().position(|&x| x == (device, bytes)) {
        r.remove(i);
    }
}

/// The active even-tile limit. Reconsider it when a page enters a different size range.
#[derive(Clone, Copy)]
struct EvenTile {
    size: u32,
    /// Upper end of the last page-size range. None once this run is on a fixed fallback.
    checked: Option<u32>,
    /// A larger tile for this model is worthwhile only if it holds the whole page.
    whole_page: bool,
}

/// Striped models can shift screentone phase at a new join. A partial 4x transformer
/// promotion also costs several GiB for little end-to-end benefit.
fn needs_whole_page(scale: u32, striped: bool) -> bool {
    striped || scale >= 4
}

/// Screen a candidate using the model/GPU memory record (or the ordinary first 512 probe).
/// Full-output models grow with tile area. Strip buffers grow more slowly, so use only
/// their known minimum until libaji measures that precise tile.
fn native_tile_estimate(page: Shape, t: u32, use_: MemoryUse) -> Option<u64> {
    let full_io = 6 * (1 + u64::from(use_.scale).pow(2));
    let striped = use_.buffers_per_px != full_io as f64;
    if needs_whole_page(use_.scale, striped) && page.0.max(page.1) > t {
        return None;
    }
    let model = if striped { use_.weights + 6 * u64::from(t).pow(2) } else { use_.added((t, t), page, 0, 0) };
    Some(model + scratch(page, t, use_.scale))
}

/// libaji 0.33 allocates a model during a probe. First rule out impossible promotions
/// from data auto mode already has, then reserve the exact result including page scratch.
fn big_native_tile(page: Shape, candidates: &[u32], budget: &Budget, mut probe: impl FnMut(Shape) -> Option<Memory>) -> Option<(u32, u64, bool)> {
    let &largest = candidates.first()?;
    // Even a stale engine record carries its measured output scale. No 4x layout may
    // promote this page if the largest candidate still leaves a join.
    if budget.use_.scale >= 4 && page.0.max(page.1) > largest {
        return None;
    }
    let use_ = if budget.use_.shared {
        // A record from a TensorRT engine run cannot predict a native model's allocations.
        let tile = (FALLBACK, FALLBACK);
        MemoryUse::probed(&probe(tile)?, tile)?
    } else {
        budget.use_
    };
    let fits = |bytes, m: &Memory| {
        bytes <= m.device_total / 4 && fits_memory(bytes, m.device_free.saturating_sub(budget.reserved), m.device_total)
    };
    if !candidates.iter().any(|&t| {
        native_tile_estimate(page, t, use_).is_some_and(|bytes| budget.mem.is_none_or(|m| fits(bytes, &m)))
    }) {
        return None;
    }
    // A striped output buffer can understate scale in a record made by an older probe.
    // Only pay for a short, full-height reference if a candidate survived the cheap checks.
    let rows = std::env::var("AJI_IMG_TAIL_ROWS").ok().and_then(|s| s.parse::<i32>().ok())
        .filter(|&n| n > 0).map_or(32, |n| n.min(32) as u32);
    let reference = (256, rows);
    let small = probe(reference)?;
    let scale = MemoryUse::probed(&small, reference)?.scale;
    let full_io = 6 * (1 + u64::from(scale).pow(2));
    if small.model_buffers != u64::from(reference.0) * u64::from(rows) * full_io {
        return None;
    }
    candidates.iter().copied().find_map(|t| {
        if !fits(native_tile_estimate(page, t, MemoryUse { scale, ..use_ })?, &small) {
            return None;
        }
        let mem = probe((t, t))?;
        let bytes = mem.model_weights + mem.model_activations + mem.model_buffers + scratch(page, t, scale);
        // The earlier geometry check avoids an allocation. Check the actual layout too:
        // the cached record can describe another tile or an earlier native setting.
        let whole_page = needs_whole_page(scale, mem.model_buffers < full_io * u64::from(t).pow(2));
        (fits(bytes, &mem) && (!whole_page || page.0.max(page.1) <= t)).then_some((t, bytes, whole_page))
    })
}

/// A loaded model's key: file, tile (with even tiles, the largest), even tiles.
type Key = (PathBuf, Shape, bool);

/// The engine a page runs on.
#[derive(Clone, Copy)]
struct Pick {
    shape: Shape,
    /// An even-tiles engine: tiles of at most `shape`.
    even: bool,
    /// A fitted engine (in `Upscaler::fitted`), not one of `Upscaler::models`.
    fitted: bool,
    /// Auto mode chose it over the square: if it fails, the page is retried on the square.
    auto: bool,
    /// Running on the square while renting this fitted shape, which would save this share.
    rent: Option<(Shape, f64)>,
}

impl Pick {
    fn tile(shape: Shape) -> Self {
        Pick { shape, even: false, fitted: false, auto: false, rent: None }
    }
}

/// TensorRT's main library, of the major libaji's TensorRT backend (`aji_trt`) is built against.
pub const NVINFER_LIB: &str = if cfg!(windows) { "nvinfer_11.dll" } else { "libnvinfer.so.11" };

/// Load libaji from `dir`. On Linux, first load the CUDA and TensorRT libraries `mangajanai setup`
/// put beside it, by full path and globally: libaji_trt.so asks for them by soname, which then
/// resolves to these without LD_LIBRARY_PATH or a system install. (Its engine builds run trtexec,
/// which gets LD_LIBRARY_PATH from `trtexec()`.) A system TensorRT works as before.
pub fn load_aji(dir: &Path) -> Result<Aji, String> {
    #[cfg(unix)]
    for lib in ["libcudart.so.13", NVINFER_LIB, "libnvinfer_plugin.so.11", "libnvonnxparser.so.11"] {
        use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
        let path = dir.join(lib);
        if path.is_file() {
            // SAFETY: NVIDIA's libraries; their initializers only set up their own state. Kept
            // loaded for the process's life (libaji uses them until exit).
            if let Ok(l) = unsafe { Library::open(Some(&path), RTLD_NOW | RTLD_GLOBAL) } {
                std::mem::forget(l);
            }
        }
    }
    Aji::load(dir)
}

/// Which backend to run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    /// On Windows, CUDA ([`BackendChoice::Cuda`]) if an NVIDIA GPU it runs on is there, else
    /// DirectML: the order MangaJaNai GUI's and yosh's Auto use. Off Windows, CUDA.
    Auto,
    /// CUDA (`--backend cuda`): libaji's built-in CUDA kernels for the models they run, engines
    /// for the rest. The engines are TensorRT-RTX's on a GPU where it's the default
    /// (`nvml::trtrtx_default`), or wherever TensorRT isn't installed, if TensorRT-RTX is
    /// (Windows); else TensorRT's. Without TensorRT, a GPU from compute 8.0 still runs the native
    /// kernels alone ([`nvml::CudaSupport::NativeOnly`]).
    Cuda,
    /// CUDA with TensorRT engines (`--backend tensorrt`, the name before CUDA).
    TensorRt,
    DirectMl,
    /// CUDA with TensorRT-RTX engines (opt-in; needs aji_trtrtx.dll beside aji.dll), falling back
    /// to TensorRT when it can't start, and per model when one fails to load or build, except for
    /// lack of GPU memory.
    TensorRtRtx,
}

impl BackendChoice {
    /// The backends `Upscaler::open` tries, in order. Off Windows there is only CUDA on TensorRT's
    /// library, so Auto reports its own error there instead of a DirectML one. Auto's and CUDA's
    /// TensorRT-RTX is tried only where it suits ([`BackendChoice::runs_on`]).
    pub fn candidates(self) -> &'static [Backend] {
        match self {
            BackendChoice::Auto if cfg!(windows) => &[Backend::TensorRtRtx, Backend::TensorRt, Backend::DirectMl],
            BackendChoice::Auto => &[Backend::TensorRt],
            BackendChoice::Cuda if cfg!(windows) => &[Backend::TensorRtRtx, Backend::TensorRt],
            BackendChoice::Cuda => &[Backend::TensorRt],
            BackendChoice::TensorRt => &[Backend::TensorRt],
            BackendChoice::DirectMl => &[Backend::DirectMl],
            BackendChoice::TensorRtRtx => &[Backend::TensorRtRtx, Backend::TensorRt],
        }
    }

    /// Whether this choice runs `backend` on `device`: Auto and CUDA take TensorRT-RTX only where
    /// it's the default ([`nvml::trtrtx_default`]), or, when TensorRT isn't installed (`!trt`), on
    /// any GPU TensorRT-RTX supports ([`nvml::trtrtx_supported`]); elsewhere they go on to TensorRT
    /// without a word.
    pub fn runs_on(self, backend: Backend, device: &Device, trt: bool) -> bool {
        if !matches!(self, BackendChoice::Auto | BackendChoice::Cuda) || backend != Backend::TensorRtRtx {
            return true;
        }
        device.compute_capability.is_some_and(|(major, minor)| nvml::trtrtx_default(major, minor) || (!trt && nvml::trtrtx_supported(major, minor)))
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let choice = match s.to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "cuda" | "cuda-native" => Self::Cuda,
            "trt" | "tensorrt" => Self::TensorRt,
            "dml" | "directml" => Self::DirectMl,
            "tensorrt-rtx" | "trt-rtx" | "trtrtx" => Self::TensorRtRtx,
            _ => return Err(format!("unknown backend '{s}' (auto, cuda, directml, tensorrt, tensorrt-rtx)")),
        };
        if !cfg!(windows) && matches!(choice, Self::DirectMl | Self::TensorRtRtx) {
            return Err(format!("the {s} backend is Windows only; use cuda (or auto)"));
        }
        Ok(choice)
    }
}

/// The name users see for a backend libaji runs: "CUDA" for TensorRT's library (native kernels,
/// TensorRT engines for the rest), "CUDA (TensorRT-RTX)", "DirectML". Engine builds keep the
/// engine's own name (`Backend::label`).
pub fn backend_name(b: Backend) -> &'static str {
    match b {
        Backend::TensorRt => "CUDA",
        Backend::TensorRtRtx => "CUDA (TensorRT-RTX)",
        Backend::DirectMl => b.label(),
    }
}

/// What libaji in `aji_dir` has for the CUDA backend: an engine runtime (TensorRT) and the
/// built-in CUDA kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaRuntime {
    pub trt: bool,
    pub native: bool,
}

impl CudaRuntime {
    pub fn probe(aji_dir: &Path) -> Self {
        CudaRuntime { trt: trt_installed(aji_dir), native: cuda_native_available(aji_dir) }
    }

    /// [`nvml::CudaSupport`] for one GPU of compute capability `cc`.
    pub fn support(self, cc: Option<(i32, i32)>) -> nvml::CudaSupport {
        nvml::cuda_support(cc, self.trt, self.native)
    }
}

/// Whether the TensorRT runtime libaji's TensorRT backend loads is installed for libaji in
/// `aji_dir`: [`NVINFER_LIB`] in the pack folder `aji-runtime.json` names for it, else beside
/// libaji, else where the system loader finds it as libaji would ([`system_nvinfer`]: a system
/// TensorRT of that major; a `trtexec` alone, another major's TensorRT, or on Windows one only on
/// `PATH`, doesn't count).
pub fn trt_installed(aji_dir: &Path) -> bool {
    let json = crate::store::runtime_json(aji_dir, std::env::var_os("AJI_RUNTIME_JSON"));
    trt_installed_in(aji_dir, &json, system_nvinfer)
}

/// [`trt_installed`] with the `aji-runtime.json` path and the system loader's answer given.
fn trt_installed_in(aji_dir: &Path, json: &Path, system: impl FnOnce() -> bool) -> bool {
    let dir = crate::store::runtime_pack_in(json, "trt").unwrap_or_else(|| aji_dir.to_path_buf());
    dir.join(NVINFER_LIB).is_file() || system()
}

/// Whether the system loader finds [`NVINFER_LIB`] where libaji's TensorRT backend would (loaded
/// and unloaded again). On Windows libaji loads `aji_trt.dll` with
/// `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`, so its TensorRT comes
/// from beside it (checked before this), the program's folder, System32 or a folder added with
/// `AddDllDirectory`, never from `PATH`: this searches the same default folders, so a TensorRT on
/// `PATH` doesn't count. On Linux, `dlopen`'s own search is libaji's.
fn system_nvinfer() -> bool {
    #[cfg(windows)]
    {
        use libloading::os::windows::{Library, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS};
        // SAFETY: NVIDIA's library; its initializers only set up its own state.
        unsafe { Library::load_with_flags(NVINFER_LIB, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) }.is_ok()
    }
    #[cfg(not(windows))]
    {
        // SAFETY: as above.
        unsafe { libloading::Library::new(NVINFER_LIB) }.is_ok()
    }
}

/// Whether libaji's built-in CUDA kernels are beside it (`aji_cuda.dll` / `libaji_cuda.so`).
pub fn cuda_native_available(aji_dir: &Path) -> bool {
    aji_dir.join(if cfg!(windows) { "aji_cuda.dll" } else { "libaji_cuda.so" }).is_file()
}

/// A backend's devices split into the ones it can upscale on and the ones it can't: CUDA on
/// TensorRT's library runs where [`CudaRuntime::support`] says it's usable (from compute 7.5 with
/// TensorRT, from 8.0 on the native kernels alone), TensorRT-RTX from compute 7.5
/// (`nvml::TRT_MIN_COMPUTE`). A GPU it can't run on counts as no NVIDIA GPU there (Auto goes on to
/// DirectML). DirectML runs on every device it lists.
pub fn split_devices(backend: Backend, devices: Vec<Device>, rt: CudaRuntime) -> (Vec<Device>, Vec<Device>) {
    match backend {
        Backend::DirectMl => (devices, Vec::new()),
        Backend::TensorRtRtx => devices.into_iter().partition(|d| d.compute_capability.is_none_or(|(major, minor)| nvml::trt_capable(major, minor))),
        Backend::TensorRt => devices.into_iter().partition(|d| rt.support(d.compute_capability).usable()),
    }
}

/// The GPUs in `unusable` that only miss TensorRT ([`nvml::CudaSupport::NeedsTensorRt`]).
fn needing_trt(unusable: &[Device], rt: CudaRuntime) -> Vec<&Device> {
    unusable.iter().filter(|d| rt.support(d.compute_capability) == nvml::CudaSupport::NeedsTensorRt).collect()
}

/// "A is compute 6.1, B is compute 7.0" (`is`), or "A (compute 7.5), B (compute 7.5)".
fn gpu_list(devices: &[&Device], is: bool) -> String {
    let found: Vec<String> = devices
        .iter()
        .map(|d| match d.compute_capability {
            Some((major, minor)) if is => format!("{} is compute {major}.{minor}", d.name),
            Some((major, minor)) => format!("{} (compute {major}.{minor})", d.name),
            None => d.name.clone(),
        })
        .collect();
    found.join(", ")
}

/// Why the CUDA backend can't run on `unusable` without what's missing, as a clause: the GPUs
/// that need TensorRT, which isn't installed, else the ones too old for it.
fn unusable_reason(unusable: &[Device], rt: CudaRuntime) -> String {
    let needs = needing_trt(unusable, rt);
    if needs.is_empty() {
        return format!("{}; {}", nvml::trt_needs(), gpu_list(&unusable.iter().collect::<Vec<_>>(), true));
    }
    let (major, minor) = nvml::NATIVE_MIN_COMPUTE;
    let native = if rt.native { format!("the built-in CUDA kernels need compute {major}.{minor}+") } else { "the built-in CUDA kernels aren't beside libaji".into() };
    let verb = if needs.len() > 1 { "need" } else { "needs" };
    let how = if progress::gui() { "install it from Components" } else { "`mangajanai setup --tensorrt`" };
    format!("{} {verb} the TensorRT component ({how}); {native}", gpu_list(&needs, false))
}

/// Why CUDA (or TensorRT-RTX) can't run on the GPUs in `unusable`, none of which it runs on.
pub fn unusable_message(unusable: &[Device], rt: CudaRuntime) -> String {
    let instead = if cfg!(windows) { "Use DirectML instead." } else { "On Linux mangajanai runs on CUDA only." };
    format!("{}. {instead}", unusable_reason(unusable, rt))
}

/// The NVIDIA GPUs NVML finds, as devices (ids are only positions) for the messages.
fn nvml_devices() -> Vec<Device> {
    nvml::gpus()
        .into_iter()
        .enumerate()
        .map(|(i, g)| Device { id: i as u64, name: g.name, vram_bytes: 0, compute_capability: Some((g.major, g.minor)) })
        .collect()
}

/// What [`Upscaler::open`] does with one backend's device list.
#[derive(Debug, PartialEq)]
enum DevicePick {
    /// Run on this device.
    Device(Device),
    /// Go on to the next backend. `err`: the error to report if none runs (None: keep the one
    /// before); `unusable`: it lists GPUs, but not one it runs on (or not the one asked for);
    /// `needs_trt`: why CUDA can't run here without TensorRT, for Auto's switch to DirectML.
    Next { err: Option<String>, unusable: bool, needs_trt: Option<String> },
}

/// The device `backend` runs on from what libaji `listed`, the one with `device_id` if not 0.
/// libaji's own error is reported as it is. Without TensorRT, libaji (v0.35.1 on) lists the
/// GPUs through its native kernels (`aji_cuda`), with their compute capability, so the ones that
/// need TensorRT are filtered out here. Only when CUDA lists no device at all without TensorRT
/// (an older libaji from `--aji-dir`) does `nvml` (the GPUs NVML finds) say which need it.
fn pick_device(backend: Backend, listed: Result<Vec<Device>, String>, device_id: u64, rt: CudaRuntime, nvml: impl FnOnce() -> Vec<Device>) -> DevicePick {
    let listed = match listed {
        Ok(d) => d,
        Err(e) => return DevicePick::Next { err: Some(format!("{}: {e}", backend.label())), unusable: false, needs_trt: None },
    };
    if listed.is_empty() {
        if backend == Backend::TensorRt && !rt.trt {
            let need: Vec<Device> = nvml().into_iter().filter(|d| rt.support(d.compute_capability) == nvml::CudaSupport::NeedsTensorRt).collect();
            if !need.is_empty() {
                return DevicePick::Next { err: Some(unusable_message(&need, rt)), unusable: false, needs_trt: Some(unusable_reason(&need, rt)) };
            }
        }
        return DevicePick::Next { err: None, unusable: false, needs_trt: None };
    }
    let (devices, old) = split_devices(backend, listed, rt);
    // The GPU asked for, or every GPU there, is one this backend can't run on: Auto goes on to
    // DirectML, and CUDA on its own says why it can't run.
    let chosen_old = old.iter().find(|d| device_id != 0 && d.id == device_id);
    if chosen_old.is_some() || devices.is_empty() {
        let unusable = chosen_old.map_or(&old[..], std::slice::from_ref);
        let needs_trt = (backend == Backend::TensorRt && !needing_trt(unusable, rt).is_empty()).then(|| unusable_reason(unusable, rt));
        return DevicePick::Next { err: Some(unusable_message(unusable, rt)), unusable: true, needs_trt };
    }
    DevicePick::Device(devices.iter().find(|d| d.id == device_id).unwrap_or(&devices[0]).clone())
}

/// For an upscaler on `backend` (chosen by `choice`) and a GPU of compute capability `cc`:
/// whether it runs on the native kernels alone ([`nvml::CudaSupport::NativeOnly`]), and whether a
/// model they can't run then goes to DirectML (Auto on Windows, `windows`).
fn native_only_plan(choice: BackendChoice, backend: Backend, cc: Option<(i32, i32)>, rt: CudaRuntime, windows: bool) -> (bool, bool) {
    let native_only = backend.is_cuda() && rt.support(cc) == nvml::CudaSupport::NativeOnly;
    (native_only, native_only && windows && choice == BackendChoice::Auto)
}

/// How to get TensorRT, for the hints: the GUI's Components when MangaJaNai GUI runs this
/// program (`gui`), else `mangajanai setup`.
fn install_trt(gui: bool) -> &'static str {
    if gui { "Install it from Components." } else { "Install it with `mangajanai setup --tensorrt`." }
}

/// The note on a native-kernels-only GPU ([`nvml::CudaSupport::NativeOnly`]).
fn native_only_note(dml: bool, gui: bool) -> String {
    let rest = if dml { "run on DirectML" } else { "fail" };
    format!("TensorRT isn't installed; models the built-in CUDA kernels can't run will {rest}. {}", install_trt(gui))
}

/// [`native_only_note`], said once a run.
fn note_native_only(dml: bool) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        progress::info(&native_only_note(dml, progress::gui()));
    }
}

/// Added to a model's load error on a native-kernels-only GPU when they can't run it.
fn native_only_hint(gui: bool) -> String {
    format!("TensorRT isn't installed, and the built-in CUDA kernels can't run this model. {}", install_trt(gui))
}

/// libaji's load error for a model the native kernels can't run, on its CUDA backend without
/// TensorRT (`aji_cuda`): "... the native kernels can't run this model ... has no TensorRT".
/// Any other error (a file that can't be read, say) is the model's own.
fn native_unsupported(err: &str) -> bool {
    err.contains("the native kernels can't run this model") || err.contains("has no TensorRT")
}

/// A chain's model file: as given if it's a path that exists, else looked up by name in the models
/// folders (the user's first, then the bundled ones). Exactly that file: no variant is swapped in.
fn resolve_in(model: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    let p = Path::new(model);
    if p.is_absolute() && p.is_file() {
        return Some(p.to_path_buf());
    }
    dirs.iter().map(|d| d.join(model)).find(|p| p.is_file())
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

pub struct Upscaler {
    ctx: Context,
    /// For [`Upscaler::close`]'s device release.
    aji: Aji,
    backend: Backend,
    /// The device `ctx` runs on, for the precision hints.
    device: Device,
    /// The model files whose precision hint was already given (once per file, not per tile).
    hinted: HashSet<PathBuf>,
    /// On TensorRT-RTX: where to open the TensorRT context a failed model falls back to.
    fallback: Option<Fallback>,
    /// The GPU runs CUDA without TensorRT ([`nvml::CudaSupport::NativeOnly`]): a model the native
    /// kernels can't run fails to load on TensorRT's library.
    native_only: bool,
    /// Auto on Windows, native kernels only: where to open the DirectML context such a model
    /// falls back to.
    dml_fallback: Option<Fallback>,
    model_dirs: Vec<PathBuf>,
    models: HashMap<Key, Model>,
    /// Auto mode's fitted engines, by model file and shape.
    fitted: HashMap<(PathBuf, Shape), Fit>,
    /// Auto mode's fitted shape (and the share of the square's work it saves) by model file and
    /// page size, decided on the first page of that size whose model's memory use is known.
    shapes: HashMap<(PathBuf, Shape), Option<(Shape, f64)>>,
    /// Auto mode on TensorRT: one even-tiles model per file. A size of 0 selects the fallback.
    even: HashMap<PathBuf, EvenTile>,
    /// What [`Upscaler::even_tile_for`] reserved for an even-tiles engine not loaded yet.
    even_reserved: HashMap<PathBuf, u64>,
    /// Each model's memory use, measured from its engines (see yosh-image's `tiles::Budget`).
    memory: HashMap<PathBuf, MemoryUse>,
    /// Models libaji's native probe found to build TensorRT engines (not probed again).
    not_native: std::collections::HashSet<PathBuf>,
    /// Pages picked so far, for the fitted engines' least-recently-used order.
    clock: u64,
    /// The largest fitted tile area by the GPU's size, for a libaji that can't report memory.
    area_budget: u64,
    /// Where engines are cached (`None`: next to each model), for the engine records.
    cache_dir: Option<PathBuf>,
    /// Pages the run still has for this upscaler ([`Upscaler::set_pages_left`]), and the pages
    /// auto mode has seen, for guessing how many more of a size will come.
    pages_left: u64,
    pages_seen: u64,
    /// Input-pixel tile overlap; `None` = libaji's default (128 since its seam fix).
    overlap: Option<u32>,
    /// With a fixed tile, split images into even tiles from a shape-range engine
    /// (`LoadParams::even_tiles`; auto mode does on TensorRT anyway).
    even_tiles: bool,
    pub description: String,
}

/// Held while a model loads, so inference threads on several GPUs never build the same engine (same
/// model, tile and GPU kind share one cache file) at once: the second waits, then loads the engine
/// the first one built. Uncontended with one GPU.
static LOAD_LOCK: Mutex<()> = Mutex::new(());

impl Upscaler {
    /// Open the backend: the requested one, or for Auto the first that has a usable device. A
    /// device id of 0 means the backend's first device.
    pub fn open(
        aji_dir: &Path,
        choice: BackendChoice,
        device_id: u64,
        cache_dir: Option<PathBuf>,
        model_dirs: Vec<PathBuf>,
        overlap: Option<u32>,
        even_tiles: bool,
    ) -> Result<Self, String> {
        let aji = load_aji(aji_dir)?;
        let trtexec_env = trtexec(aji_dir);
        let rt = CudaRuntime::probe(aji_dir);
        let mut err = String::from("no compatible GPU found");
        let mut too_old = false;
        // Auto, CUDA: why TensorRT-RTX, tried first, didn't start (reported once another backend has)
        let mut rtx_failed: Option<String> = None;
        // Auto: why CUDA can't run here without TensorRT (reported once DirectML has started)
        let mut needs_trt: Option<String> = None;
        for &backend in choice.candidates() {
            if choice == BackendChoice::TensorRtRtx && backend == Backend::TensorRt {
                if too_old {
                    break; // TensorRT doesn't run on these GPUs either
                }
                progress::backend_fallback("TensorRT-RTX", None, &err, "TensorRT");
            }
            let device = match pick_device(backend, aji.devices(backend), device_id, rt, nvml_devices) {
                DevicePick::Device(d) => d,
                DevicePick::Next { err: e, unusable, needs_trt: n } => {
                    if let Some(e) = e {
                        err = e;
                    }
                    too_old |= unusable;
                    if n.is_some() {
                        needs_trt = n;
                    }
                    continue;
                }
            };
            let device = &device;
            if !choice.runs_on(backend, device, rt.trt) {
                continue;
            }
            match open_context(&aji, backend, device.id, &cache_dir, &trtexec_env) {
                Ok(ctx) => {
                    if let Some(why) = &rtx_failed {
                        progress::backend_fallback("TensorRT-RTX", None, why, backend.label());
                    }
                    if backend == Backend::DirectMl
                        && let Some(why) = &needs_trt
                    {
                        progress::fallback(&format!("{why}; using DirectML instead"));
                    }
                    let description = format!("{} on {}", backend_name(backend), device.name);
                    let fallback = (backend == Backend::TensorRtRtx).then(|| Fallback {
                        backend: Backend::TensorRt,
                        aji: aji.clone(),
                        device_id: device.id,
                        device_name: device.name.clone(),
                        cache_dir: cache_dir.clone(),
                        trtexec_env: trtexec_env.clone(),
                        ctx: None,
                    });
                    let (native_only, dml) = native_only_plan(choice, backend, device.compute_capability, rt, cfg!(windows));
                    let dml_fallback = dml.then(|| Fallback {
                        backend: Backend::DirectMl,
                        aji: aji.clone(),
                        device_id: device.id,
                        device_name: device.name.clone(),
                        cache_dir: cache_dir.clone(),
                        trtexec_env: trtexec_env.clone(),
                        ctx: None,
                    });
                    if native_only && backend == Backend::TensorRt {
                        note_native_only(dml_fallback.is_some());
                    }
                    return Ok(Self {
                        ctx,
                        aji: aji.clone(),
                        backend,
                        device: device.clone(),
                        hinted: HashSet::new(),
                        fallback,
                        native_only,
                        dml_fallback,
                        model_dirs,
                        models: HashMap::new(),
                        fitted: HashMap::new(),
                        shapes: HashMap::new(),
                        even: HashMap::new(),
                        even_reserved: HashMap::new(),
                        memory: HashMap::new(),
                        not_native: Default::default(),
                        clock: 0,
                        area_budget: tiles::area_budget(device.vram_bytes),
                        cache_dir: cache_dir.clone(),
                        pages_left: 0,
                        pages_seen: 0,
                        overlap,
                        even_tiles,
                        description,
                    });
                }
                Err(e) => {
                    err = format!("{}: {e}", backend.label());
                    if matches!(choice, BackendChoice::Auto | BackendChoice::Cuda) && backend == Backend::TensorRtRtx {
                        rtx_failed = Some(err.clone());
                    }
                }
            }
        }
        Err(err)
    }

    /// Closes the models and contexts, then has libaji release the device: on the CUDA backends
    /// that frees the CUDA context TensorRT's runtime would otherwise keep until the process exits
    /// (a few hundred MB), so a pause gives back all of its GPU memory. Nothing else in this
    /// process uses CUDA. The release waits for the last context on the GPU (another stream's),
    /// and an older libaji without it just keeps that memory, as before.
    pub fn close(self) {
        let (aji, id) = (self.aji.clone(), self.device.id);
        let mut backends = vec![self.backend];
        for f in [&self.fallback, &self.dml_fallback].into_iter().flatten() {
            if matches!(f.ctx, Some(Ok(_))) {
                backends.push(f.backend);
            }
        }
        drop(self);
        for backend in backends {
            let _ = aji.release_device(backend, id);
        }
    }

    /// Say (once a run) that native kernels are off, if `AJI_NATIVE` turns them off and the
    /// backend has them (not DirectML). With them on, each model's load reports its own status.
    pub fn note_native_off(&self) {
        if self.backend != Backend::DirectMl
            && let Some(value) = native_off()
        {
            progress::native_off(&value, self.backend.label());
        }
    }

    /// A chain's model file (see [`resolve_in`]).
    pub fn resolve(&self, model: &str) -> Option<PathBuf> {
        resolve_in(model, &self.model_dirs)
    }

    /// The loaded model for `path` at `tile` (`even`: an even-tiles engine of at most `tile`),
    /// loading it (and waiting out a first-use TensorRT engine build, reported on stdout) if
    /// needed. On TensorRT-RTX, a model that fails to load or build is retried on TensorRT (that
    /// context opens the first time it's needed), unless it ran out of GPU memory: a second CUDA
    /// context and another copy of the model would need more, and libaji's message (what it
    /// needed, how much is free) is the useful error. The first load of a file prints its
    /// precision hint, if it has one, before anything else about it.
    fn model(&mut self, path: &Path, tile: Shape, even: bool) -> Result<&Model, String> {
        let key = (path.to_path_buf(), tile, even);
        if !self.models.contains_key(&key) {
            let name = file_name(path);
            if self.hinted.insert(path.to_path_buf()) {
                // A file that can't be read is reported by the load below.
                let p = precision::model_weights(path).map_or(precision::Precision::Unknown, |w| w.precision());
                let d = &self.device;
                if let Some(h) = precision::hint(self.backend, d.compute_capability, &d.name, p) {
                    progress::hint(&name, &h);
                }
            }
            let _loading = LOAD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let loaded = load_model(&self.ctx, self.backend, path, tile, self.overlap, even, &name);
            if even && let Some(bytes) = self.even_reserved.remove(path) {
                unreserve(self.device.id, bytes);
            }
            let model = match loaded {
                Ok(m) => {
                    self.measure(path, &m, tile);
                    m
                }
                Err(e) => self.load_fallback(path, tile, even, &name, e)?,
            };
            if !even {
                self.record_engine(&(key.0.clone(), tile));
            }
            self.models.insert(key.clone(), model);
        }
        Ok(&self.models[&key])
    }

    /// `path` failed to load with `e`. On TensorRT-RTX it's retried on TensorRT (unless it ran out
    /// of GPU memory, see [`Upscaler::model`]). Where TensorRT isn't installed
    /// ([`nvml::CudaSupport::NativeOnly`]) and libaji says the native kernels can't run it
    /// ([`native_unsupported`]), Auto on Windows runs it on DirectML; otherwise the error says how
    /// to install TensorRT. Any other error is reported as it is.
    fn load_fallback(&mut self, path: &Path, tile: Shape, even: bool, name: &str, mut e: String) -> Result<Model, String> {
        let oom = |e: &str| yosh_image::aji::is_out_of_memory(e);
        let mut on = self.backend;
        if let Some(fb) = self.fallback.as_mut().filter(|_| !oom(&e)) {
            progress::backend_fallback("TensorRT-RTX", Some(name), &e, "TensorRT");
            let ctx = fb.context()?;
            match load_model(&ctx, Backend::TensorRt, path, tile, self.overlap, even, name) {
                Ok(m) => return Ok(m),
                Err(err) => (e, on) = (err, Backend::TensorRt),
            }
        }
        if !self.native_only || on != Backend::TensorRt || !native_unsupported(&e) {
            return Err(format!("{name}: {e}"));
        }
        let Some(fb) = self.dml_fallback.as_mut() else {
            return Err(format!("{name}: {e}. {}", native_only_hint(progress::gui())));
        };
        progress::backend_fallback(backend_name(Backend::TensorRt), Some(name), &e, "DirectML");
        let ctx = fb.context()?;
        // DirectML tiles on the host: the square, whatever the CUDA engine's tile would have been
        load_model(&ctx, Backend::DirectMl, path, (FALLBACK, FALLBACK), self.overlap, false, name).map_err(|e| format!("{name}: {e}"))
    }

    /// How many pages the run still has for this upscaler (its share, with several GPUs), for
    /// auto mode's guess at how many more pages of a size will come (0, the default: unknown).
    pub fn set_pages_left(&mut self, pages: u64) {
        self.pages_left = pages;
    }

    /// Note `path`'s memory use from its loaded engine with tiles of `tile`, here and in the
    /// record beside the engines (yosh-image's `tiles::record_memory`).
    fn measure(&mut self, path: &Path, model: &Model, tile: Shape) {
        let Ok(info) = model.info() else { return };
        let Some(m) = model.memory().and_then(|mem| MemoryUse::measured(&mem, tile, info.scale)) else { return };
        if let (Some(dir), Some(file)) = (self.record_dir(path), path.file_name()) {
            tiles::tiles::record_memory(&dir, &file.to_string_lossy(), self.backend.label(), &self.device.name, &m);
        }
        self.memory.insert(path.to_path_buf(), m);
    }

    /// Before `path`'s first tile decision with nothing measured or recorded: if libaji (0.29.0)
    /// would run it on native kernels, note the memory its probe reports, here and in the record,
    /// so its tiles are sized from that rather than the TensorRT guess. Models that would build
    /// an engine keep the guess.
    fn probe_native(&mut self, path: &Path) {
        if self.memory_use(path).is_some() || self.not_native.contains(path) {
            return;
        }
        let params = LoadParams { tile: Some((FALLBACK, FALLBACK)), ..LoadParams::new(path) };
        let Some(m) = self.ctx.native_probe(&params).and_then(|mem| MemoryUse::probed(&mem, (FALLBACK, FALLBACK))) else {
            self.not_native.insert(path.to_path_buf());
            return;
        };
        if let (Some(dir), Some(file)) = (self.record_dir(path), path.file_name()) {
            tiles::tiles::record_memory(&dir, &file.to_string_lossy(), self.backend.label(), &self.device.name, &m);
        }
        self.memory.insert(path.to_path_buf(), m);
    }

    /// `path`'s memory use as measured this run or recorded by an earlier one.
    fn memory_use(&self, path: &Path) -> Option<MemoryUse> {
        self.memory.get(path).copied().or_else(|| {
            let (dir, file) = (self.record_dir(path)?, path.file_name()?);
            tiles::tiles::known_memory(&dir, &file.to_string_lossy(), self.backend.label(), &self.device.name)
        })
    }

    /// The GPU's free memory now, to check `path`'s engines against (its memory use guessed if
    /// nothing is known yet).
    fn budget(&self, path: &Path) -> Budget {
        Budget {
            mem: self.ctx.memory(),
            reserved: reserved(self.device.id),
            area_budget: self.area_budget,
            use_: self.memory_use(path).unwrap_or_else(MemoryUse::guess),
        }
    }

    /// On TensorRT, keep the ordinary even-tile engine or promote a native model when a later
    /// page can use a larger tile. A promotion must fit while the current model is still loaded.
    fn even_tile_for(&mut self, path: &Path, page: Shape) -> u32 {
        let candidates = big_tiles_for(page);
        let side = page.0.max(page.1);
        let largest = candidates.first().copied().unwrap_or(EVEN_TILES[0]);
        let range = if side <= largest { largest } else { u32::MAX };
        let previous = self.even.get(path).copied();
        if let Some(prev) = previous && (prev.checked.is_none() || prev.checked == Some(range) || side <= prev.size) {
            return prev.size;
        }

        let _deciding = LOAD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        self.probe_native(path);
        let budget = self.budget(path);
        let usable = previous.filter(|prev| !prev.whole_page || side <= prev.size);
        let current = usable.map_or_else(|| even_tile(|t| budget.fits((t, t), page).0), |prev| prev.size);
        // The live probe decides native eligibility. A disk record can come from a previous
        // run with native kernels disabled. Avoid re-probing known refusals or a tight GPU.
        let try_big = current >= EVEN_TILES[0] && !self.not_native.contains(path) && native_off().is_none();
        let bigger = if try_big {
            let larger = candidates.partition_point(|&t| t > current);
            big_native_tile(page, &candidates[..larger], &budget, |tile| {
                self.ctx.native_probe(&LoadParams { tile: Some(tile), overlap: self.overlap, even_tiles: true, ..LoadParams::new(path) })
            })
        } else {
            None
        };
        let (size, bytes, whole_page) = bigger.unwrap_or_else(|| {
            (current, budget.fits((current, current), page).1, usable.is_some_and(|p| p.whole_page))
        });
        if previous.is_none_or(|prev| prev.size != size) {
            if let Some(prev) = previous {
                self.models.remove(&(path.to_path_buf(), (prev.size, prev.size), true));
            }
            if !self.models.contains_key(&(path.to_path_buf(), (size, size), true)) {
                reserve(self.device.id, bytes);
                self.even_reserved.insert(path.to_path_buf(), bytes);
            }
        }
        self.even.insert(path.to_path_buf(), EvenTile { size, checked: try_big.then_some(range), whole_page });
        size
    }

    /// The engine for a `w`x`h` page: a fixed tile as is; in auto mode on TensorRT the model's
    /// even-tiles engine, elsewhere a ready fitted engine for the page's size, else the square
    /// (see [`Fit`]), starting the fitted engine's load once it's worth it.
    fn pick(&mut self, path: &Path, tile: Tile, w: u32, h: u32) -> Pick {
        let square = Pick::tile((FALLBACK, FALLBACK));
        if let Tile::Fixed(tw, th) = tile {
            return Pick { even: self.even_tiles, ..Pick::tile((tw, th)) };
        }
        if self.backend == Backend::TensorRt {
            let t = self.even_tile_for(path, (w, h));
            return if t > 0 { Pick { even: true, auto: true, ..Pick::tile((t, t)) } } else { square };
        }
        let page = (path.to_path_buf(), (w, h));
        if !self.shapes.contains_key(&page) {
            self.probe_native(path);
        }
        let fitted = match self.shapes.get(&page) {
            Some(&f) => f,
            // decided once the model's memory use is known: from the square's engine after its
            // first page, or from an earlier run
            None if self.memory_use(path).is_none() && self.ctx.memory().is_some() => return square,
            None => {
                let overlap = self.overlap.unwrap_or(tiles::DEFAULT_OVERLAP);
                let budget = self.budget(path);
                let f = tiles::fit(w, h, overlap, |s| budget.fits(s, (w, h)).0, FALLBACK);
                self.shapes.insert(page, f);
                f
            }
        };
        let Some((shape, gain)) = fitted else { return square };
        self.clock += 1;
        self.pages_seen += 1;
        let key = (path.to_path_buf(), shape);
        let name = file_name(path);
        let state = match self.fitted.remove(&key) {
            Some(state) => state,
            None if self.engine_known(&key) => self.start_fitted(&key, &name, (w, h), Fit::Renting { lost: 0.0, square: 0.0, seen: 0, ran: 0 }),
            None => Fit::Renting { lost: 0.0, square: 0.0, seen: 0, ran: 0 },
        };
        let state = match state {
            Fit::Building { model, bytes, square } => match model.state() {
                ModelState::Building => Fit::Building { model, bytes, square },
                ModelState::Ready => {
                    fitting_done(&key);
                    unreserve(self.device.id, bytes);
                    self.record_engine(&key);
                    self.measure(path, &model, shape);
                    progress::fitted_engine(&name, &tiles::shape_label(shape), self.backend.label(), true);
                    Fit::Ready { model, last_use: 0, check: square.map(|square| Check { square, runs: 0, took: 0.0 }) }
                }
                _ => {
                    fitting_done(&key);
                    unreserve(self.device.id, bytes);
                    let e = self.ctx.last_error();
                    progress::log(&format!("{name}: no engine fitted to tile {} ({e}); staying on tile {FALLBACK}", tiles::shape_label(shape)));
                    Fit::Failed
                }
            },
            Fit::Renting { lost, square, seen, ran } => {
                let seen = seen + 1;
                let renting = Fit::Renting { lost, square, seen, ran };
                // pages of this size still to come, at its share of the pages so far
                let coming = self.pages_left.saturating_sub(1) as f64 * seen as f64 / self.pages_seen as f64;
                let per_page = if ran > 0 { lost / ran as f64 } else { 0.0 };
                if lost >= BUILD_COST || (seen >= 2 && coming * per_page >= BUILD_COST) {
                    self.start_fitted(&key, &name, (w, h), renting)
                } else {
                    renting
                }
            }
            other => other,
        };
        let (state, pick) = match state {
            Fit::Ready { model, check, .. } => (Fit::Ready { model, last_use: self.clock, check }, Pick { fitted: true, auto: true, ..Pick::tile(shape) }),
            Fit::Renting { lost, square: sq, seen, ran } => (Fit::Renting { lost, square: sq, seen, ran }, Pick { rent: Some((shape, gain)), ..square }),
            other => (other, square),
        };
        self.fitted.insert(key, state);
        pick
    }

    /// Start loading the fitted engine `key` for `page`-size pages: at once if it's cached, else
    /// built in the background. Unloads the least recently used fitted engines of the model past
    /// [`MAX_FITTED`], or while it wouldn't fit in the GPU's free memory. `renting`: the state to
    /// stay in while another GPU's upscaler builds it.
    fn start_fitted(&mut self, key: &(PathBuf, Shape), name: &str, page: Shape, renting: Fit) -> Fit {
        {
            let mut building = FITTING.lock().unwrap_or_else(|p| p.into_inner());
            if building.contains(key) {
                // another GPU's upscaler is building it: load it from the cache once that's done
                return renting;
            }
            building.push(key.clone());
        }
        let square = match renting {
            Fit::Renting { square, ran, .. } if ran > 0 => Some(square / ran as f64),
            _ => None,
        };
        let label = tiles::shape_label(key.1);
        let mut room = self.budget(&key.0).fits(key.1, page);
        loop {
            let loaded: Vec<_> = self
                .fitted
                .iter()
                .filter_map(|(k, f)| match f {
                    Fit::Ready { last_use, .. } if k.0 == key.0 => Some((*last_use, k.clone())),
                    _ => None,
                })
                .collect();
            if loaded.is_empty() || (room.0 && loaded.len() < MAX_FITTED) {
                break;
            }
            let (_, oldest) = loaded.into_iter().min_by_key(|(t, _)| *t).expect("not empty");
            // in the engine record, so its size coming back loads it at once
            self.fitted.remove(&oldest);
            room = self.budget(&key.0).fits(key.1, page);
        }
        let (fits, bytes) = room;
        if !fits {
            fitting_done(key);
            progress::log(&format!("{name}: no room in GPU memory for tile {label} (~{} MB); staying on tile {FALLBACK}", bytes >> 20));
            return Fit::Failed;
        }
        let params = LoadParams { onnx: &key.0, tile: Some(key.1), overlap: self.overlap, async_build: true, even_tiles: false };
        let _loading = LOAD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let loaded = self.ctx.load_model(&params);
        if let Ok(model) = &loaded
            && model.state() != ModelState::Failed
        {
            note_native(&self.ctx, self.backend, &key.0);
        }
        match loaded {
            Ok(model) => match model.state() {
                ModelState::Building => {
                    progress::fitted_engine(name, &label, self.backend.label(), false);
                    reserve(self.device.id, bytes);
                    return Fit::Building { model, bytes, square };
                }
                ModelState::Ready => {
                    fitting_done(key);
                    self.record_engine(key);
                    self.measure(&key.0, &model, key.1);
                    return Fit::Ready { model, last_use: 0, check: square.map(|square| Check { square, runs: 0, took: 0.0 }) };
                }
                _ => progress::log(&format!("{name}: no engine fitted to tile {label} ({}); staying on tile {FALLBACK}", self.ctx.last_error())),
            },
            Err(e) => progress::log(&format!("{name}: no engine fitted to tile {label} ({e}); staying on tile {FALLBACK}")),
        }
        fitting_done(key);
        Fit::Failed
    }

    /// Upscale `w`x`h` pixels with `channels` 1 (gray) or 3 (RGB) through the model, on `tile`
    /// (auto: see [`Upscaler::pick`]). Returns the output and its scale.
    pub fn upscale(&mut self, path: &Path, tile: Tile, w: u32, h: u32, channels: u8, pixels: &[u8]) -> Result<(Vec<u8>, u32), String> {
        let pick = self.pick(path, tile, w, h);
        let (out, took) = match self.upscale_on(path, &pick, w, h, channels, pixels) {
            Ok(done) => done,
            Err(e) if pick.auto && e != "cancelled" => {
                self.drop_auto(path, &pick, &e);
                self.upscale_on(path, &Pick::tile((FALLBACK, FALLBACK)), w, h, channels, pixels)?
            }
            Err(e) => return Err(e),
        };
        let secs = took.as_secs_f64();
        if let Some((shape, gain)) = pick.rent
            && let Some(Fit::Renting { lost, square, ran, .. }) = self.fitted.get_mut(&(path.to_path_buf(), shape))
        {
            *lost += secs * gain;
            *square += secs;
            *ran += 1;
        }
        if pick.fitted {
            self.check_fitted(path, pick.shape, secs);
        }
        Ok(out)
    }

    /// Time a ready fitted engine's first pages against the square's, and drop it if it isn't
    /// faster ([`CHECK_PAGES`]).
    fn check_fitted(&mut self, path: &Path, shape: Shape, secs: f64) {
        let key = (path.to_path_buf(), shape);
        let Some(Fit::Ready { check: Some(c), .. }) = self.fitted.get_mut(&key) else { return };
        c.runs += 1;
        c.took += secs;
        if c.runs < CHECK_PAGES {
            return;
        }
        let (mean, square) = (c.took / c.runs as f64, c.square);
        if mean > square * (1.0 - CHECK_GAIN) {
            progress::log(&format!(
                "{}: tile {} ran a page in {:.0} ms against {:.0} on tile {FALLBACK}; staying on tile {FALLBACK}",
                file_name(path),
                tiles::shape_label(shape),
                mean * 1e3,
                square * 1e3
            ));
            self.fitted.insert(key, Fit::Failed);
        } else if let Some(Fit::Ready { check, .. }) = self.fitted.get_mut(&key) {
            *check = None;
        }
    }

    /// An engine auto mode chose failed on a page (`e`): drop it for the run; its pages go to the
    /// square from now on.
    fn drop_auto(&mut self, path: &Path, pick: &Pick, e: &str) {
        progress::log(&format!("{}: tile {} failed ({e}); using tile {FALLBACK} instead", file_name(path), tiles::shape_label(pick.shape)));
        if pick.fitted {
            self.fitted.insert((path.to_path_buf(), pick.shape), Fit::Failed);
        } else if pick.even {
            self.models.remove(&(path.to_path_buf(), pick.shape, true));
            self.even.insert(path.to_path_buf(), EvenTile { size: 0, checked: None, whole_page: false });
        }
    }

    /// Auto mode's engine for `w`x`h` pages of `path` once it has settled: `Some` of its tile
    /// (`"512"`, `"1216x992"`, `"1024 (even)"`), `None` while a fitted engine may still come
    /// (renting or building).
    pub fn settled(&self, path: &Path, w: u32, h: u32) -> Option<String> {
        if self.backend == Backend::TensorRt {
            return Some(match self.even.get(path) {
                Some(t) if t.size > 0 => format!("{} (even)", t.size),
                _ => FALLBACK.to_string(),
            });
        }
        match self.shapes.get(&(path.to_path_buf(), (w, h)))? {
            None => Some(FALLBACK.to_string()),
            Some((shape, _)) => match self.fitted.get(&(path.to_path_buf(), *shape))? {
                Fit::Ready { check: None, .. } => Some(tiles::shape_label(*shape)),
                Fit::Failed => Some(FALLBACK.to_string()),
                _ => None,
            },
        }
    }

    /// The engine record's folder for a model: where its engines are cached.
    fn record_dir(&self, model: &Path) -> Option<PathBuf> {
        self.cache_dir.clone().or_else(|| model.parent().map(Path::to_path_buf))
    }

    /// Whether `key`'s engine (model, tile shape) was built before on this backend and GPU.
    fn engine_known(&self, (model, shape): &(PathBuf, Shape)) -> bool {
        let (Some(dir), Some(file)) = (self.record_dir(model), model.file_name()) else { return false };
        tiles::tiles::fitted_known(&dir, &file.to_string_lossy(), self.backend.label(), &self.device.name, *shape)
    }

    /// Note `key`'s engine in the record (best effort: a record that can't be written only costs a
    /// later run its head start).
    fn record_engine(&self, (model, shape): &(PathBuf, Shape)) {
        let (Some(dir), Some(file)) = (self.record_dir(model), model.file_name()) else { return };
        tiles::tiles::record_fitted(&dir, &file.to_string_lossy(), self.backend.label(), &self.device.name, *shape);
    }

    /// Upscale on the picked engine; with the time the inference itself took (not a model load).
    fn upscale_on(&mut self, path: &Path, pick: &Pick, w: u32, h: u32, channels: u8, pixels: &[u8]) -> Result<((Vec<u8>, u32), Duration), String> {
        let key = (path.to_path_buf(), pick.shape);
        let model = if pick.fitted
            && let Some(Fit::Ready { model, .. }) = self.fitted.get(&key)
        {
            model
        } else {
            self.model(path, pick.shape, pick.even)?
        };
        let scale = model.info()?.scale;
        let (ow, oh) = (w * scale, h * scale);
        let mut out = vec![0u8; ow as usize * oh as usize * channels as usize];
        let start = Instant::now();
        match model.upscale(
            Pixels::packed(w, h, channels as u32, pixels),
            PixelsMut::packed(ow, oh, channels as u32, &mut out),
            None,
        )? {
            Upscaled::Done => Ok(((out, scale), start.elapsed())),
            Upscaled::Cancelled => Err("cancelled".into()),
        }
    }

    /// Upscale an image with alpha (`channels` 2 = gray + alpha, 4 = RGBA, straight alpha).
    ///
    /// Uniform alpha (every pixel equally transparent) skips the trick below: the color is upscaled
    /// once and the alpha rebuilt at the output size. Otherwise the color is composited once onto
    /// black and once onto white, both are upscaled, and alpha is recovered per channel from how far
    /// apart they come out (1 − (white − black)); on color the channels' estimates are blended toward
    /// their extremes (`max·mean + min·(1 − mean)`, chaiNNer's denoise, which suppresses model noise
    /// in semi-transparent areas). The color is the black pass un-premultiplied.
    pub fn upscale_with_alpha(&mut self, path: &Path, tile: Tile, w: u32, h: u32, channels: u8, pixels: &[u8]) -> Result<(Vec<u8>, u32), String> {
        let cc = (channels - 1) as usize;
        let n = channels as usize;
        if let Some(a) = uniform_alpha(pixels, n) {
            let color: Vec<u8> = pixels.chunks_exact(n).flat_map(|px| px[..cc].iter().copied()).collect();
            let (up, scale) = self.upscale(path, tile, w, h, cc as u8, &color)?;
            let out = up.chunks_exact(cc).flat_map(|px| px.iter().copied().chain([a])).collect();
            return Ok((out, scale));
        }
        let (on_black, on_white) = on_black_and_white(pixels, n);
        let (black, scale) = self.upscale(path, tile, w, h, cc as u8, &on_black)?;
        let (white, _) = self.upscale(path, tile, w, h, cc as u8, &on_white)?;
        Ok((recover_alpha(&black, &white, cc), scale))
    }
}

/// The alpha value every pixel has, if they all have the same one (`n` channels, alpha last).
fn uniform_alpha(pixels: &[u8], n: usize) -> Option<u8> {
    let mut it = pixels.chunks_exact(n).map(|px| px[n - 1]);
    let first = it.next()?;
    it.all(|a| a == first).then_some(first)
}

/// The color channels of straight-alpha `pixels` (`n` channels, alpha last) composited onto black
/// and onto white.
fn on_black_and_white(pixels: &[u8], n: usize) -> (Vec<u8>, Vec<u8>) {
    let cc = n - 1;
    let mut on_black = Vec::with_capacity(pixels.len() / n * cc);
    let mut on_white = Vec::with_capacity(on_black.capacity());
    for px in pixels.chunks_exact(n) {
        let a = px[cc] as u32;
        for &v in &px[..cc] {
            on_black.push(((v as u32 * a + 127) / 255) as u8);
            on_white.push(((v as u32 * a + 255 * (255 - a) + 127) / 255) as u8);
        }
    }
    (on_black, on_white)
}

/// Straight-alpha pixels (`cc` color channels + alpha) from the upscaled black and white passes.
fn recover_alpha(black: &[u8], white: &[u8], cc: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(black.len() / cc * (cc + 1));
    for (b, wh) in black.chunks_exact(cc).zip(white.chunks_exact(cc)) {
        let est = |i: usize| (255 - (wh[i] as i32 - b[i] as i32)).clamp(0, 255) as f32 / 255.0;
        let a = if cc == 1 {
            est(0)
        } else {
            let (mut lo, mut hi, mut sum) = (1.0f32, 0.0f32, 0.0f32);
            for i in 0..cc {
                let e = est(i);
                lo = lo.min(e);
                hi = hi.max(e);
                sum += e;
            }
            let mean = sum / cc as f32;
            hi * mean + lo * (1.0 - mean)
        };
        let a = (a * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
        for &v in b {
            out.push((v as u32 * 255 + a / 2).checked_div(a).map_or(0, |c| c.min(255) as u8));
        }
        out.push(a as u8);
    }
    out
}

/// The `trtexec` that builds TensorRT engines, and an environment prefix for it: `(None, None)`
/// lets libaji use the one beside its backend library (always so on Windows, where the TensorRT
/// runtime ships next to it).
type Trtexec = (Option<PathBuf>, Option<String>);

/// On Linux, a `trtexec` bundled beside libaji finds its TensorRT libraries there (the engine
/// builds it runs get `LD_LIBRARY_PATH` pointing at that folder); without one, the system
/// TensorRT's is used: NVIDIA's apt package (libnvinfer-bin) installs it in
/// /usr/src/tensorrt/bin, which isn't on PATH, else whatever `trtexec` is on PATH.
fn trtexec(aji_dir: &Path) -> Trtexec {
    if cfg!(windows) {
        return (None, None);
    }
    if aji_dir.join("trtexec").is_file() {
        let dir = std::fs::canonicalize(aji_dir).unwrap_or_else(|_| aji_dir.to_path_buf());
        // single-quoted for the shell; a ' inside becomes '\''
        let quoted = dir.to_string_lossy().replace('\'', r"'\''");
        return (None, Some(format!("LD_LIBRARY_PATH='{quoted}'${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}")));
    }
    let on_path = std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join("trtexec")).find(|t| t.is_file()));
    let system = [PathBuf::from("/usr/src/tensorrt/bin/trtexec")].into_iter().find(|t| t.is_file()).or(on_path);
    (system, None)
}

/// The context a failed model falls back to, opened on first need: TensorRT for a TensorRT-RTX
/// upscaler, DirectML for one on the native kernels alone. `device_id`/`device_name`: the GPU the
/// upscaler runs on.
struct Fallback {
    backend: Backend,
    aji: Aji,
    device_id: u64,
    device_name: String,
    cache_dir: Option<PathBuf>,
    trtexec_env: Trtexec,
    ctx: Option<Result<Context, String>>,
}

impl Fallback {
    fn context(&mut self) -> Result<Context, String> {
        let (aji, backend, cache, env) = (&self.aji, self.backend, &self.cache_dir, &self.trtexec_env);
        let (id, name) = (self.device_id, &self.device_name);
        self.ctx
            .get_or_insert_with(|| {
                // DirectML's id for the same GPU is normally the CUDA one (its PCI address); else
                // the adapter of the same name, else its first
                let id = if backend == Backend::DirectMl {
                    let list = aji.devices(backend)?;
                    let d = list.iter().find(|d| d.id == id).or_else(|| list.iter().find(|d| d.name == *name)).or(list.first());
                    d.ok_or_else(|| "no DirectML device".to_string())?.id
                } else {
                    id
                };
                open_context(aji, backend, id, cache, env)
            })
            .clone()
            .map_err(|e| format!("{} fallback: {e}", backend.label()))
    }
}

fn open_context(aji: &Aji, backend: Backend, device_id: u64, cache_dir: &Option<PathBuf>, trtexec: &Trtexec) -> Result<Context, String> {
    aji.context(&ContextParams {
        backend,
        device_id,
        cache_dir: cache_dir.clone(),
        trtexec: trtexec.0.clone(),
        trtexec_env: trtexec.1.clone(),
        log: Some(std::sync::Arc::new(|level, msg| {
            if level <= 2 {
                // a native probe's answer that a model builds an engine, which libaji logs as an
                // error: the model's load reports it as its native status
                if probe_refusal(msg).is_none() {
                    progress::backend_log(msg);
                }
            } else if let Some(n) = native_message(msg) {
                progress::native(n);
            }
        })),
    })
}

/// libaji's info line about a model and the native kernels (its image path, `aji_img_load`):
/// `native kernels: <model> (<what>)` when the model runs on them, `native kernels not used for
/// <model>: <why>; using <TensorRT or TensorRT-RTX>` when it builds an engine instead. `<model>` is
/// the ONNX file's stem.
fn native_message(msg: &str) -> Option<progress::Native<'_>> {
    if let Some(rest) = msg.strip_prefix("native kernels not used for ") {
        let (model, rest) = rest.split_once(": ")?;
        let (why, using) = rest.rsplit_once("; using ").unwrap_or((rest, "TensorRT"));
        return Some(progress::Native::Unused { model, why, using });
    }
    let rest = msg.strip_prefix("native kernels: ")?;
    Some(match rest.strip_suffix(')').and_then(|r| r.split_once(" (")) {
        Some((model, what)) => progress::Native::Used { model, what },
        None => progress::Native::Used { model: rest, what: "" },
    })
}

/// `AJI_NATIVE`'s value when it turns libaji's native kernels off (`off`, `0`, `no`, `false`, as
/// libaji reads it), else `None`.
fn native_off_value(value: Option<&str>) -> Option<&str> {
    value.filter(|v| matches!(*v, "off" | "0" | "no" | "false"))
}

/// The `AJI_NATIVE` value turning native kernels off for this process, if any.
fn native_off() -> Option<String> {
    let v = std::env::var("AJI_NATIVE").ok()?;
    native_off_value(Some(&v)).map(str::to_string)
}

/// After `path` loaded on `ctx`: if libaji said nothing about native kernels for it, it is a model
/// libaji doesn't try on them (one channel, a fixed input size), reported as not used with the
/// reason libaji's probe gives, so every model of a run has a status. Nothing on DirectML (no
/// native kernels) or with them off (said once at the start).
fn note_native(ctx: &Context, backend: Backend, path: &Path) {
    if backend == Backend::DirectMl || native_off().is_some() {
        return;
    }
    let model = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    if progress::native_reported(&model) {
        return;
    }
    let params = LoadParams { tile: Some((FALLBACK, FALLBACK)), ..LoadParams::new(path) };
    let why = match ctx.native_probe(&params) {
        Some(_) => return, // a load would run it on them (libaji said so, unless it's older)
        None => probe_refusal(&ctx.last_error()).unwrap_or("not a model the native kernels run").to_string(),
    };
    progress::native(progress::Native::Unused { model: &model, why: &why, using: backend.label() });
}

/// The reason in libaji's probe error for a model it doesn't try on native kernels:
/// `<model>: not for native kernels (<why>)` or `<model>: native kernels not used: <why>`.
fn probe_refusal(err: &str) -> Option<&str> {
    if let Some((_, why)) = err.split_once(": not for native kernels (") {
        return why.strip_suffix(')');
    }
    err.split_once(": native kernels not used: ").map(|(_, why)| why)
}

/// Load `path` at `tile` on `ctx`, waiting out a background engine build (reported on stdout).
fn load_model(ctx: &Context, backend: Backend, path: &Path, tile: Shape, overlap: Option<u32>, even_tiles: bool, name: &str) -> Result<Model, String> {
    let model = ctx.load_model(&LoadParams { onnx: path, tile: Some(tile), overlap, async_build: true, even_tiles })?;
    if model.state() == ModelState::Building {
        progress::engine_build(name, &tiles::shape_label(tile), backend.label());
        while model.state() == ModelState::Building {
            std::thread::sleep(Duration::from_millis(250));
        }
        if model.state() == ModelState::Ready {
            progress::engine_ready(name);
        }
    }
    if model.state() == ModelState::Failed {
        return Err(ctx.last_error());
    }
    note_native(ctx, backend, path);
    Ok(model)
}

/// The devices of one backend, as JSON for the GUI's device list:
/// `[{"id", "name", "vram", "compute_capability"}]` (`id` as a decimal string — it's a full 64-bit
/// value; `compute_capability` as "major.minor", null on DirectML). An unloadable backend is an
/// empty list, and GPUs CUDA can't run on aren't on its lists ([`split_devices`]).
pub fn devices_json(aji_dir: &Path, backend: Backend) -> Result<String, String> {
    let aji = load_aji(aji_dir)?;
    let (devices, _) = split_devices(backend, aji.devices(backend).unwrap_or_default(), CudaRuntime::probe(aji_dir));
    let list: Vec<_> = devices
        .iter()
        .map(|d| {
            serde_json::json!({
                "id": d.id.to_string(),
                "name": d.name,
                "vram": d.vram_bytes,
                "compute_capability": d.compute_capability.map(|(major, minor)| format!("{major}.{minor}")),
            })
        })
        .collect();
    serde_json::to_string(&list).map_err(|e| e.to_string())
}

/// `--model-info`'s JSON object, fields in the documented order.
#[derive(serde::Serialize)]
struct ModelInfo {
    precision: &'static str,
    weights: precision::Weights,
    hint: Option<String>,
}

/// The precision of the ONNX model at `path`, as JSON:
/// `{"precision", "weights": {"fp32", "fp16", "bf16"}, "hint"}`. With a `backend`, `hint` is
/// [`precision::hint`] for the device an upscale would run on (see [`hint_device`]); without one,
/// or when no device is found, it is null.
pub fn model_info_json(path: &Path, aji_dir: &Path, backend: Option<BackendChoice>, device_id: u64) -> Result<String, String> {
    let weights = precision::model_weights(path)?;
    let p = weights.precision();
    let hint = backend.and_then(|choice| {
        let (backend, device) = hint_device(aji_dir, choice, device_id)?;
        precision::hint(backend, device.compute_capability, &device.name, p)
    });
    serde_json::to_string(&ModelInfo { precision: p.as_str(), weights, hint }).map_err(|e| e.to_string())
}

/// The backend and device an upscale with `choice` and `device_id` would run on, as far as the
/// device lists tell (no context is opened): the first of [`BackendChoice::candidates`] that lists
/// a device, and on it the device with that id, else its first.
fn hint_device(aji_dir: &Path, choice: BackendChoice, device_id: u64) -> Option<(Backend, Device)> {
    let aji = match load_aji(aji_dir) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("no hint: {e}");
            return None;
        }
    };
    let rt = CudaRuntime::probe(aji_dir);
    choice.candidates().iter().find_map(|&b| {
        let (devices, old) = split_devices(b, aji.devices(b).ok()?, rt);
        if old.iter().any(|d| device_id != 0 && d.id == device_id) {
            return None; // as in Upscaler::open: on to the next backend
        }
        let device = devices.iter().find(|d| d.id == device_id).or(devices.first())?;
        choice.runs_on(b, device, rt.trt).then(|| (b, device.clone()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn big_tiles_charge_full_page_scratch_for_a_striped_model() {
        let page = (1131, 1600);
        let candidates = big_tiles_for(page);
        let gib = 1_u64 << 30;
        let probe = |(w, h): Shape| Some(Memory {
            device_total: 32 * gib,
            device_free: 32 * gib,
            model_weights: 100 << 20,
            model_activations: if w == 2048 { 5 * gib } else { 3 * gib },
            model_buffers: 6 * u64::from(w) * u64::from(h + h.min(256) * 4 * 4),
            ..Memory::default()
        });
        let use_ = MemoryUse::probed(&probe((512, 512)).unwrap(), (512, 512)).unwrap();
        let mut budget = Budget { mem: None, reserved: 0, area_budget: 0, use_ };
        let bytes = |t| {
            let m = probe((t, t)).unwrap();
            m.model_weights + m.model_activations + m.model_buffers + scratch(page, t, 4)
        };
        assert_eq!(big_native_tile(page, &candidates, &budget, probe), Some((2048, bytes(2048), true)));
        budget.reserved = 25 * gib;
        // 1536 would fit memory, but it would introduce a new seam in this 1600-high page.
        assert_eq!(big_native_tile(page, &candidates, &budget, probe), None);
        let shorter = (1131, 1500);
        assert_eq!(big_native_tile(shorter, &big_tiles_for(shorter), &budget, probe).unwrap().0, 1536);
        budget.reserved = 30 * gib;
        assert_eq!(big_native_tile(page, &candidates, &budget, probe), None);
        assert_eq!(big_native_tile((1024, 1024), &[], &budget, |_| panic!("small page probed")), None);
    }

    #[test]
    fn impossible_promotions_skip_every_extra_probe() {
        let device = Memory { device_total: 32 << 30, device_free: 32 << 30, ..Memory::default() };
        let mut budget = Budget {
            mem: Some(device), reserved: 0, area_budget: 0,
            use_: MemoryUse { weights: 32 << 20, activations_per_px: 364.0, buffers_per_px: 12.0, shared: false, scale: 2 },
        };
        let tall = (1131, 2160);
        assert_eq!(big_native_tile(tall, &big_tiles_for(tall), &budget, |_| panic!("oversize striped page probed")), None);

        // The recorded full-output 4x model cannot afford 2048, and 1536 still splits this page.
        budget.use_ = MemoryUse { weights: 10 << 20, activations_per_px: 2300.0, buffers_per_px: 102.0, shared: false, scale: 4 };
        let page = (1131, 1600);
        assert_eq!(big_native_tile(page, &big_tiles_for(page), &budget, |_| panic!("no affordable whole tile")), None);

        // The same 1536 tile pays when it removes the last join.
        let landscape = (1200, 1000);
        let pick = big_native_tile(landscape, &big_tiles_for(landscape), &budget, |(w, h)| {
            let area = u64::from(w) * u64::from(h);
            Some(Memory { model_weights: 10 << 20, model_activations: 2300 * area, model_buffers: 102 * area, ..device })
        });
        assert!(matches!(pick, Some((1536, _, true))));
    }

    #[test]
    fn exact_native_footprint_is_limited_to_one_quarter() {
        let page = (1131, 1600);
        let t = 2048;
        let total = 32_u64 << 30;
        let cap = 8_u64 << 30;
        let device = Memory { device_total: total, device_free: total, ..Memory::default() };
        let budget = Budget {
            mem: Some(device), reserved: 0, area_budget: 0,
            use_: MemoryUse { weights: 32 << 20, activations_per_px: 300.0, buffers_per_px: 30.0, shared: false, scale: 2 },
        };
        let pick = |required: u64| big_native_tile(page, &[t], &budget, |(w, h)| {
            let model_buffers = 30 * u64::from(w) * u64::from(h);
            let model_weights = budget.use_.weights;
            let model_activations = if w == t {
                required - model_weights - model_buffers - scratch(page, t, 2)
            } else {
                1 << 20
            };
            Some(Memory { model_weights, model_buffers, model_activations, ..device })
        });
        assert_eq!(pick(cap), Some((t, cap, false)));
        assert_eq!(pick(cap + 1), None);
    }

    #[test]
    fn native_messages_are_parsed() {
        let used = |m| match native_message(m) {
            Some(progress::Native::Used { model, what }) => Some((model, what)),
            _ => None,
        };
        let unused = |m| match native_message(m) {
            Some(progress::Native::Unused { model, why, using }) => Some((model, why, using)),
            _ => None,
        };
        assert_eq!(
            used("native kernels: 2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16 (FDAT 2x, 4 groups x 3 blocks, 96 channels, 4 heads, 8x8 windows (shifted))"),
            Some((
                "2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16",
                "FDAT 2x, 4 groups x 3 blocks, 96 channels, 4 heads, 8x8 windows (shifted)"
            ))
        );
        assert_eq!(used("native kernels: m"), Some(("m", "")));
        assert_eq!(
            unused("native kernels not used for 4x_Model: no kernel for op GridSample; using TensorRT-RTX"),
            Some(("4x_Model", "no kernel for op GridSample", "TensorRT-RTX"))
        );
        assert_eq!(
            unused("native kernels not used for 4x_Model: out of memory for the tile buffers; using TensorRT"),
            Some(("4x_Model", "out of memory for the tile buffers", "TensorRT"))
        );
        assert_eq!(unused("native kernels not used for m: why"), Some(("m", "why", "TensorRT")));
        for other in [
            "building TensorRT engine for m (512x512)",
            "removed stale engine x",
            "native kernels failed: x",
            "m: model changed since its engine was built, rebuilding",
        ] {
            assert!(native_message(other).is_none(), "{other}");
        }
    }

    #[test]
    fn native_off_values() {
        for v in ["off", "0", "no", "false"] {
            assert_eq!(native_off_value(Some(v)), Some(v));
        }
        for v in [None, Some("on"), Some("1"), Some(""), Some("OFF")] {
            assert_eq!(native_off_value(v), None, "{v:?}");
        }
    }

    #[test]
    fn probe_refusals() {
        assert_eq!(probe_refusal("m: not for native kernels (not 3-channel)"), Some("not 3-channel"));
        assert_eq!(probe_refusal("m: not for native kernels (fixed input size)"), Some("fixed input size"));
        assert_eq!(probe_refusal("m: native kernels not used: tile size not accepted"), Some("tile size not accepted"));
        assert_eq!(probe_refusal("something else"), None);
    }

    #[test]
    fn uniform_alpha_is_detected() {
        assert_eq!(uniform_alpha(&[1, 2, 3, 128, 4, 5, 6, 128], 4), Some(128));
        assert_eq!(uniform_alpha(&[1, 2, 3, 128, 4, 5, 6, 127], 4), None);
        assert_eq!(uniform_alpha(&[9, 0, 8, 0], 2), Some(0));
    }

    #[test]
    fn alpha_survives_an_identity_model() {
        // With a model that changes nothing, the two passes give the alpha back (to rounding) and
        // the color un-premultiplied (exact where alpha is high, coarser where it's low).
        let px = [200u8, 100, 50, 255, 200, 100, 50, 128, 10, 20, 30, 0, 255, 255, 255, 64];
        let (b, w) = on_black_and_white(&px, 4);
        let out = recover_alpha(&b, &w, 3);
        for (o, i) in out.as_chunks::<4>().0.iter().zip(px.as_chunks::<4>().0) {
            assert!((o[3] as i32 - i[3] as i32).abs() <= 1, "alpha {} vs {}", o[3], i[3]);
            if i[3] >= 64 {
                for c in 0..3 {
                    assert!((o[c] as i32 - i[c] as i32).abs() <= 4, "color {} vs {}", o[c], i[c]);
                }
            }
        }
        let gray = [100u8, 200, 30, 0];
        let (b, w) = on_black_and_white(&gray, 2);
        let out = recover_alpha(&b, &w, 1);
        assert!((out[1] as i32 - 200).abs() <= 1 && out[3] == 0);
    }

    #[test]
    fn resolve_takes_the_first_models_folder_that_has_the_file() {
        let root = std::env::temp_dir().join(format!("mangajanai-cli-resolve-test-{}", std::process::id()));
        let (user, bundled) = (root.join("user"), root.join("bundled"));
        for d in [&user, &bundled] {
            std::fs::create_dir_all(d).unwrap();
        }
        let touch = |p: PathBuf| {
            std::fs::write(&p, b"").unwrap();
            p
        };
        let a = touch(bundled.join("a.onnx"));
        let b = touch(user.join("b.onnx"));
        touch(bundled.join("b.onnx"));
        let dirs = [user.clone(), bundled.clone()];

        assert_eq!(resolve_in("a.onnx", &dirs), Some(a.clone()));
        // The user's folder comes first.
        assert_eq!(resolve_in("b.onnx", &dirs), Some(b));
        // A path the user picked is used as is.
        assert_eq!(resolve_in(a.to_str().unwrap(), &dirs), Some(a));
        assert_eq!(resolve_in("missing.onnx", &dirs), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    // ---- the CUDA backend: who runs it, with and without TensorRT ----------------------------

    fn device(id: u64, name: &str, cc: Option<(i32, i32)>) -> Device {
        Device { id, name: name.into(), vram_bytes: 8 << 30, compute_capability: cc }
    }

    const FULL: CudaRuntime = CudaRuntime { trt: true, native: true };
    const NATIVE_ONLY: CudaRuntime = CudaRuntime { trt: false, native: true };
    const NEITHER: CudaRuntime = CudaRuntime { trt: false, native: false };

    #[test]
    fn backend_names_parse() {
        for s in ["cuda", "CUDA", "cuda-native", "Cuda-Native"] {
            assert_eq!(BackendChoice::parse(s), Ok(BackendChoice::Cuda), "{s}");
        }
        // the names before CUDA: CUDA with TensorRT's engines
        for s in ["tensorrt", "TensorRT", "trt"] {
            assert_eq!(BackendChoice::parse(s), Ok(BackendChoice::TensorRt), "{s}");
        }
        assert_eq!(BackendChoice::parse("auto"), Ok(BackendChoice::Auto));
        for s in ["tensorrt-rtx", "TensorRT-RTX", "trt-rtx", "trtrtx"] {
            let want = if cfg!(windows) { Ok(BackendChoice::TensorRtRtx) } else { Err(()) };
            assert_eq!(BackendChoice::parse(s).map_err(|_| ()), want, "{s}");
        }
        for s in ["directml", "dml"] {
            let want = if cfg!(windows) { Ok(BackendChoice::DirectMl) } else { Err(()) };
            assert_eq!(BackendChoice::parse(s).map_err(|_| ()), want, "{s}");
        }
        let e = BackendChoice::parse("vulkan").unwrap_err();
        assert!(e.contains("auto, cuda, directml, tensorrt, tensorrt-rtx"), "{e}");
        if !cfg!(windows) {
            assert!(BackendChoice::parse("directml").unwrap_err().contains("use cuda"));
        }
    }

    #[test]
    fn cuda_candidates_and_names() {
        let cuda = BackendChoice::Cuda.candidates();
        if cfg!(windows) {
            assert_eq!(cuda, [Backend::TensorRtRtx, Backend::TensorRt]);
        } else {
            assert_eq!(cuda, [Backend::TensorRt]);
        }
        assert_eq!(BackendChoice::TensorRt.candidates(), [Backend::TensorRt]);
        assert_eq!(BackendChoice::TensorRtRtx.candidates(), [Backend::TensorRtRtx, Backend::TensorRt]);
        assert_eq!(BackendChoice::DirectMl.candidates(), [Backend::DirectMl]);
        assert_eq!(backend_name(Backend::TensorRt), "CUDA");
        assert_eq!(backend_name(Backend::TensorRtRtx), "CUDA (TensorRT-RTX)");
        assert_eq!(backend_name(Backend::DirectMl), "DirectML");

        // CUDA, like Auto, takes TensorRT-RTX where it's the default, with or without TensorRT
        let (a100, rtx3080) = (device(1, "", Some((8, 0))), device(2, "", Some((8, 6))));
        for choice in [BackendChoice::Cuda, BackendChoice::Auto] {
            for trt in [true, false] {
                assert!(choice.runs_on(Backend::TensorRtRtx, &rtx3080, trt));
                assert!(!choice.runs_on(Backend::TensorRtRtx, &a100, trt));
                assert!(choice.runs_on(Backend::TensorRt, &a100, trt));
            }
        }
        // an explicit TensorRT-RTX runs wherever it lists
        assert!(BackendChoice::TensorRtRtx.runs_on(Backend::TensorRtRtx, &a100, true));
    }

    #[test]
    fn without_tensorrt_auto_and_cuda_still_skip_gpus_tensorrt_rtx_does_not_support() {
        // the data-center and embedded parts TensorRT-RTX doesn't run on, pre-Turing, and a device
        // that reports no compute capability: never TensorRT-RTX under Auto or CUDA
        for choice in [BackendChoice::Cuda, BackendChoice::Auto] {
            for cc in [Some((8, 0)), Some((8, 7)), Some((9, 0)), Some((10, 0)), Some((11, 0)), Some((7, 0)), None] {
                assert!(!choice.runs_on(Backend::TensorRtRtx, &device(1, "", cc), false), "{choice:?} {cc:?}");
            }
            for cc in [(7, 5), (8, 6), (8, 9), (12, 0)] {
                assert!(choice.runs_on(Backend::TensorRtRtx, &device(1, "", Some(cc)), false), "{choice:?} {cc:?}");
            }
        }
    }

    #[test]
    fn cuda_support_follows_tensorrt_and_the_native_kernels() {
        use nvml::CudaSupport::*;
        let s = |cc, rt: CudaRuntime| rt.support(cc);
        for cc in [(7, 5), (8, 0), (8, 6), (12, 0)] {
            assert_eq!(s(Some(cc), FULL), Full, "{cc:?}");
            assert_eq!(s(Some(cc), CudaRuntime { native: false, ..FULL }), Full, "{cc:?}");
            assert_eq!(s(Some(cc), NEITHER), NeedsTensorRt, "{cc:?}");
        }
        assert_eq!(s(Some((7, 5)), NATIVE_ONLY), NeedsTensorRt);
        assert_eq!(s(Some((7, 9)), NATIVE_ONLY), NeedsTensorRt);
        for cc in [(8, 0), (8, 6), (8, 9), (12, 0), (13, 0)] {
            assert_eq!(s(Some(cc), NATIVE_ONLY), NativeOnly, "{cc:?}");
        }
        for rt in [FULL, NATIVE_ONLY, NEITHER] {
            assert_eq!(s(Some((6, 1)), rt), TooOld);
            assert_eq!(s(Some((7, 0)), rt), TooOld);
        }
        // an unknown compute capability isn't judged with TensorRT, and needs it without
        assert_eq!(s(None, FULL), Full);
        assert_eq!(s(None, NATIVE_ONLY), NeedsTensorRt);
        assert_eq!(nvml::cuda_min_compute(true, true), Some((7, 5)));
        assert_eq!(nvml::cuda_min_compute(false, true), Some((8, 0)));
        assert_eq!(nvml::cuda_min_compute(false, false), None);
    }

    #[test]
    fn the_cuda_device_split_follows_what_is_installed() {
        let list = || vec![device(1, "GTX 1080", Some((6, 1))), device(2, "RTX 2080", Some((7, 5))), device(3, "RTX 3080", Some((8, 6))), device(4, "?", None)];
        let ids = |v: &[Device]| v.iter().map(|d| d.id).collect::<Vec<_>>();
        let split = |b, rt| {
            let (ok, no) = split_devices(b, list(), rt);
            (ids(&ok), ids(&no))
        };
        assert_eq!(split(Backend::TensorRt, FULL), (vec![2, 3, 4], vec![1]));
        assert_eq!(split(Backend::TensorRt, NATIVE_ONLY), (vec![3], vec![1, 2, 4]));
        assert_eq!(split(Backend::TensorRt, NEITHER), (vec![], vec![1, 2, 3, 4]));
        // TensorRT-RTX builds its own engines: from 7.5 whatever TensorRT is; DirectML runs on all
        for rt in [FULL, NATIVE_ONLY] {
            assert_eq!(split(Backend::TensorRtRtx, rt), (vec![2, 3, 4], vec![1]));
            assert_eq!(split(Backend::DirectMl, rt), (vec![1, 2, 3, 4], vec![]));
        }
    }

    #[test]
    fn an_rtx_20_without_tensorrt_is_told_to_install_it() {
        let m = unusable_message(&[device(1, "NVIDIA GeForce RTX 2080", Some((7, 5)))], NATIVE_ONLY);
        assert!(m.starts_with("NVIDIA GeForce RTX 2080 (compute 7.5) needs the TensorRT component (`mangajanai setup --tensorrt`); the built-in CUDA kernels need compute 8.0+. "), "{m}");
        assert!(!m.contains("too old"), "{m}");
        // a GPU that is too old stays too old, also next to one that only needs TensorRT
        let old = device(2, "NVIDIA GeForce GTX 1080", Some((6, 1)));
        assert!(unusable_message(std::slice::from_ref(&old), NATIVE_ONLY).starts_with("TensorRT needs an NVIDIA GeForce RTX 20"));
        let both = unusable_message(&[old, device(1, "RTX 2080", Some((7, 5)))], NATIVE_ONLY);
        assert!(both.starts_with("RTX 2080 (compute 7.5) needs the TensorRT component"), "{both}");
        // no native kernels beside libaji: an RTX 30 needs TensorRT too
        let m = unusable_message(&[device(3, "RTX 3080", Some((8, 6)))], NEITHER);
        assert!(m.contains("needs the TensorRT component") && m.contains("aren't beside libaji"), "{m}");
    }

    #[test]
    fn tensorrt_and_the_native_kernels_are_found_beside_libaji() {
        let dir = std::env::temp_dir().join(format!("mangajanai-cuda-runtime-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let native = if cfg!(windows) { "aji_cuda.dll" } else { "libaji_cuda.so" };
        assert!(!cuda_native_available(&dir));
        std::fs::write(dir.join(native), b"").unwrap();
        assert!(cuda_native_available(&dir));
        // the aji-runtime.json beside libaji, whatever AJI_RUNTIME_JSON says in this process, and
        // no system TensorRT
        let json = crate::store::runtime_json(&dir, None);
        let installed = || trt_installed_in(&dir, &json, || false);
        assert!(!installed(), "neither nvinfer nor a pack");
        // trtexec alone isn't TensorRT
        std::fs::write(dir.join(if cfg!(windows) { "trtexec.exe" } else { "trtexec" }), b"").unwrap();
        assert!(!installed());
        std::fs::write(dir.join(NVINFER_LIB), b"").unwrap();
        assert!(installed());
        // in the pack folder aji-runtime.json names (relative to the file's folder)
        std::fs::remove_file(dir.join(NVINFER_LIB)).unwrap();
        std::fs::create_dir_all(dir.join("trt-pack")).unwrap();
        std::fs::write(&json, r#"{"trt": "trt-pack"}"#).unwrap();
        assert!(!installed());
        std::fs::write(dir.join("trt-pack").join(NVINFER_LIB), b"").unwrap();
        assert!(installed());
        // the system loader's answer counts when nothing is beside libaji
        std::fs::remove_dir_all(dir.join("trt-pack")).unwrap();
        assert!(!installed());
        assert!(trt_installed_in(&dir, &json, || true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_picks_a_device_or_says_why_not() {
        let nvml_none = Vec::new;
        let (rtx2080, rtx3080, gtx1080) = (device(1, "RTX 2080", Some((7, 5))), device(2, "RTX 3080", Some((8, 6))), device(3, "GTX 1080", Some((6, 1))));
        let next = |p: DevicePick| match p {
            DevicePick::Next { err, unusable, needs_trt } => (err, unusable, needs_trt),
            DevicePick::Device(d) => panic!("picked {}", d.name),
        };

        // libaji's own error stays its own, even where NVML would find a GPU that needs TensorRT
        let (err, unusable, needs) = next(pick_device(Backend::TensorRt, Err("the TensorRT backend could not be loaded".into()), 0, NATIVE_ONLY, || vec![rtx2080.clone()]));
        assert_eq!(err.as_deref(), Some("TensorRT: the TensorRT backend could not be loaded"));
        assert!(!unusable && needs.is_none());

        // nothing listed without TensorRT: NVML's GPUs that need it
        let (err, unusable, needs) = next(pick_device(Backend::TensorRt, Ok(vec![]), 0, NATIVE_ONLY, || vec![rtx2080.clone(), rtx3080.clone()]));
        assert!(err.unwrap().starts_with("RTX 2080 (compute 7.5) needs the TensorRT component"));
        assert!(!unusable && needs.unwrap().starts_with("RTX 2080 (compute 7.5) needs"));
        // ... but not with TensorRT, nor when NVML finds none that needs it
        assert_eq!(next(pick_device(Backend::TensorRt, Ok(vec![]), 0, FULL, || vec![rtx2080.clone()])), (None, false, None));
        assert_eq!(next(pick_device(Backend::TensorRt, Ok(vec![]), 0, NATIVE_ONLY, || vec![rtx3080.clone()])), (None, false, None));
        assert_eq!(next(pick_device(Backend::TensorRt, Ok(vec![]), 0, NATIVE_ONLY, nvml_none)), (None, false, None));

        // an RTX 2080 alone, without TensorRT: filtered out, and it's the one to blame
        let (err, unusable, needs) = next(pick_device(Backend::TensorRt, Ok(vec![rtx2080.clone()]), 0, NATIVE_ONLY, nvml_none));
        assert!(err.unwrap().contains("needs the TensorRT component") && unusable && needs.is_some());
        // next to an RTX 3080 the 3080 runs, and the 2080 isn't blamed for anything
        let both = || Ok(vec![rtx2080.clone(), rtx3080.clone()]);
        assert_eq!(pick_device(Backend::TensorRt, both(), 0, NATIVE_ONLY, nvml_none), DevicePick::Device(rtx3080.clone()));
        assert_eq!(pick_device(Backend::TensorRt, both(), 1, FULL, nvml_none), DevicePick::Device(rtx2080.clone()));
        // ... unless the 2080 is the GPU asked for
        let (err, unusable, needs) = next(pick_device(Backend::TensorRt, both(), 1, NATIVE_ONLY, nvml_none));
        assert!(err.unwrap().starts_with("RTX 2080 (compute 7.5) needs") && unusable && needs.is_some());
        // too old is too old: no "needs TensorRT" for Auto's switch to DirectML
        let (err, unusable, needs) = next(pick_device(Backend::TensorRt, Ok(vec![gtx1080.clone()]), 0, NATIVE_ONLY, nvml_none));
        assert!(err.unwrap().starts_with("TensorRT needs an NVIDIA GeForce RTX 20") && unusable && needs.is_none());
        // TensorRT-RTX and DirectML: no TensorRT reasons
        let (_, unusable, needs) = next(pick_device(Backend::TensorRtRtx, Ok(vec![gtx1080.clone()]), 0, NATIVE_ONLY, nvml_none));
        assert!(unusable && needs.is_none());
        assert_eq!(pick_device(Backend::DirectMl, Ok(vec![gtx1080.clone()]), 0, NATIVE_ONLY, nvml_none), DevicePick::Device(gtx1080));
    }

    #[test]
    fn native_only_and_the_directml_fallback() {
        let (sm86, sm75) = (Some((8, 6)), Some((7, 5)));
        // native kernels alone: on TensorRT's library, and on TensorRT-RTX (its fallback is TensorRT's)
        for backend in [Backend::TensorRt, Backend::TensorRtRtx] {
            assert_eq!(native_only_plan(BackendChoice::Auto, backend, sm86, NATIVE_ONLY, true), (true, true));
            assert_eq!(native_only_plan(BackendChoice::Auto, backend, sm86, NATIVE_ONLY, false), (true, false), "DirectML is Windows only");
            for choice in [BackendChoice::Cuda, BackendChoice::TensorRt] {
                assert_eq!(native_only_plan(choice, backend, sm86, NATIVE_ONLY, true), (true, false), "{choice:?}: only Auto switches");
            }
            // with TensorRT, or a GPU that wouldn't have been picked without it
            assert_eq!(native_only_plan(BackendChoice::Auto, backend, sm86, FULL, true), (false, false));
            assert_eq!(native_only_plan(BackendChoice::Auto, backend, sm75, NATIVE_ONLY, true), (false, false));
        }
        assert_eq!(native_only_plan(BackendChoice::Auto, Backend::DirectMl, None, NATIVE_ONLY, true), (false, false));
    }

    #[test]
    fn only_the_native_kernels_refusal_falls_back() {
        assert!(native_unsupported("2x_m.onnx: the native kernels can't run this model (op GridSample), and this backend (aji_cuda) has no TensorRT"));
        assert!(native_unsupported("the native kernels can't run this model"));
        assert!(native_unsupported("this backend (aji_cuda) has no TensorRT"));
        for other in ["m.onnx: not a valid ONNX file", "out of GPU memory: needed 3 GB", "cannot open m.onnx"] {
            assert!(!native_unsupported(other), "{other}");
        }
    }

    #[test]
    fn hints_point_the_gui_at_components() {
        for gui in [false, true] {
            let (note, hint) = (native_only_note(false, gui), native_only_hint(gui));
            for text in [&note, &hint] {
                assert_eq!(text.contains("mangajanai setup --tensorrt"), !gui, "{text}");
                assert_eq!(text.contains("Install it from Components."), gui, "{text}");
            }
        }
        assert!(native_only_note(true, false).contains("will run on DirectML"));
        assert!(native_only_note(false, false).contains("will fail"));
    }

    // ---- GPUs too old for TensorRT (compute capability below 7.5) ----------------------------

    #[test]
    fn pre_turing_gpus_are_off_the_tensorrt_lists() {
        let list = || vec![device(1, "GTX 1080", Some((6, 1))), device(2, "RTX 3080", Some((8, 6))), device(3, "Titan V", Some((7, 0)))];
        let ids = |v: &[Device]| v.iter().map(|d| d.id).collect::<Vec<_>>();
        for b in [Backend::TensorRt, Backend::TensorRtRtx] {
            let (ok, old) = split_devices(b, list(), FULL);
            assert_eq!((ids(&ok), ids(&old)), (vec![2], vec![1, 3]), "{b:?}");
        }
        // DirectML runs on all of them (it lists no compute capability, but don't rely on that)
        let (ok, old) = split_devices(Backend::DirectMl, list(), FULL);
        assert_eq!((ids(&ok), ids(&old)), (vec![1, 2, 3], vec![]));
        // a device without a compute capability isn't judged
        let (ok, _) = split_devices(Backend::TensorRt, vec![device(4, "?", None)], FULL);
        assert_eq!(ids(&ok), [4]);
    }

    #[test]
    fn auto_tries_tensorrt_rtx_first_on_windows_where_it_is_the_default() {
        let auto = BackendChoice::Auto.candidates();
        if cfg!(windows) {
            assert_eq!(auto, [Backend::TensorRtRtx, Backend::TensorRt, Backend::DirectMl]);
        } else {
            assert_eq!(auto, [Backend::TensorRt]);
        }
        // the GPUs MangaJaNai GUI and yosh default to TensorRT-RTX on
        for cc in [(7, 5), (8, 6), (8, 9), (12, 0), (12, 1), (13, 0)] {
            assert!(BackendChoice::Auto.runs_on(Backend::TensorRtRtx, &device(1, "", Some(cc)), true), "{cc:?}");
        }
        // pre-Turing, the data-center parts TensorRT-RTX doesn't support, and a device that
        // reports no compute capability
        for cc in [Some((6, 1)), Some((7, 0)), Some((8, 0)), Some((8, 7)), Some((9, 0)), Some((10, 0)), Some((11, 0)), None] {
            assert!(!BackendChoice::Auto.runs_on(Backend::TensorRtRtx, &device(1, "", cc), true), "{cc:?}");
        }
        // Auto's other backends, and every explicit choice, run on whatever they list
        for cc in [Some((9, 0)), None] {
            let d = device(1, "", cc);
            assert!(BackendChoice::Auto.runs_on(Backend::TensorRt, &d, true) && BackendChoice::Auto.runs_on(Backend::DirectMl, &d, true));
            assert!(BackendChoice::TensorRtRtx.runs_on(Backend::TensorRtRtx, &d, true));
            assert!(BackendChoice::TensorRt.runs_on(Backend::TensorRt, &d, true));
        }
    }

    #[test]
    fn too_old_message_says_why() {
        let m = unusable_message(&[device(1, "NVIDIA GeForce GTX 1080", Some((6, 1)))], FULL);
        assert!(m.starts_with("TensorRT needs an NVIDIA GeForce RTX 20 / GTX 16 series or newer GPU (compute capability 7.5+); NVIDIA GeForce GTX 1080 is compute 6.1. "), "{m}");
        assert!(m.ends_with(if cfg!(windows) { "Use DirectML instead." } else { "On Linux mangajanai runs on CUDA only." }), "{m}");
    }
}
