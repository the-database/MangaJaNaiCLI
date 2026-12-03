//! `mangajanai store`: where the shared pack store is, and moving it to another drive, for an app's
//! install of the CLI (yosh's add-on) to offer what MangaJaNai GUI's App Settings > Storage does.
//! It runs aji-runtime's `location`, `move` and `reset` through the library, with the same output:
//!
//! - `store location [--json]`: `default <root>`, or `moved <root> -> <target> (available|missing)`;
//!   with `--json`, `{"root", "moved", "target", "available"}`. Changes nothing.
//! - `store move FOLDER [--progress lines]`: move the store to a new or empty folder on a local
//!   drive. The default path becomes a link to it (a directory junction on Windows, a symlink on
//!   Linux), so every app keeps reaching it there. Nothing is downloaded again.
//! - `store move --default [--progress lines]`: move it back to the default path.
//! - `store reset`: drop a moved store whose folder is gone for good. Only the link goes; the next
//!   setup starts an empty store at the default path. Refused while the folder is there.
//!
//! The stdout lines of `--progress lines`, one event per line, fields separated by single spaces:
//!
//! - `STORE_WAIT`: another installer holds the store; the move waits for it.
//! - `STORE_MOVE <copied> <total>`: bytes copied so far, while `move` copies.
//! - `STORE_DONE`: the move finished.
//!
//! A failure prints `error: ...` on stderr and exits 1 without `STORE_DONE`, like setup. Nothing is
//! changed then: aji-runtime puts everything back (on Windows a store with a file loaded by any app
//! doesn't move: "close the apps that use it... Nothing was changed.").

use std::cell::RefCell;
use std::io::Write;
use std::path::{Path, PathBuf};

use aji_runtime::location::{self, Location};

/// What `store` was asked to do.
#[derive(Debug, PartialEq)]
pub enum Command {
    Location { json: bool },
    Move(PathBuf),
    MoveBack,
    Reset,
}

const USAGE: &str = "store location [--json] | store move FOLDER | store move --default | store reset";

impl Command {
    /// `args` are the words after `store`; `json` and `to_default` the `--json` and `--default`
    /// flags.
    pub fn parse(args: &[String], json: bool, to_default: bool) -> Result<Command, String> {
        let words: Vec<&str> = args.iter().map(String::as_str).collect();
        let c = match (words.as_slice(), to_default) {
            (["location"], false) => Command::Location { json },
            (["move", folder], false) => Command::Move(PathBuf::from(folder)),
            (["move"], true) => Command::MoveBack,
            (["reset"], false) => Command::Reset,
            (["move"], false) => return Err(format!("store move needs a folder, or --default (usage: {USAGE})")),
            _ => return Err(format!("usage: mangajanai {USAGE}")),
        };
        if json && !matches!(c, Command::Location { .. }) {
            return Err("--json goes with store location".into());
        }
        Ok(c)
    }
}

/// The store's default path, where the apps reach it (`AJI_RUNTIME_STORE` for tests).
pub fn root() -> Result<PathBuf, String> {
    aji_runtime::Store::default_root().map_err(|e| e.to_string())
}

/// When the store at `root` was moved to a folder that's missing now (an unplugged drive): the
/// message to stop with, instead of the missing-runtime error that would follow.
pub fn missing(root: &Path) -> Option<String> {
    match location::location(root) {
        Location::Moved { target, available: false } => Some(format!(
            "the shared runtime's folder {} isn't available. Is its drive connected? Reconnect it, or reset the location with `mangajanai store reset`.",
            target.display()
        )),
        _ => None,
    }
}

/// [`missing`] for the per-user store, as an error.
pub fn check_available() -> Result<(), String> {
    match missing(&root()?) {
        Some(m) => Err(m),
        None => Ok(()),
    }
}

/// The pack folders `aji-runtime.json` in `aji_dir` names (TensorRT, its builder resources,
/// TensorRT-RTX, the models), relative ones resolved against `aji_dir` as libaji does. None when
/// the file isn't there or can't be read.
pub fn runtime_dirs(aji_dir: &Path) -> Option<Vec<PathBuf>> {
    let text = std::fs::read_to_string(aji_dir.join("aji-runtime.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let mut dirs = Vec::new();
    for key in ["trt", "trt_builder", "trtrtx", "models"] {
        match &v[key] {
            serde_json::Value::String(s) => dirs.push(s.as_str()),
            serde_json::Value::Array(a) => dirs.extend(a.iter().filter_map(|x| x.as_str())),
            _ => {}
        }
    }
    Some(dirs.into_iter().map(|s| if Path::new(s).is_absolute() { PathBuf::from(s) } else { aji_dir.join(s) }).collect())
}

/// The `aji-runtime.json` libaji in `aji_dir` reads: the file `AJI_RUNTIME_JSON` names when it's
/// set (`env`; MangaJaNai GUI's AppImage sets it), else the one beside libaji.
pub fn runtime_json(aji_dir: &Path, env: Option<std::ffi::OsString>) -> PathBuf {
    env.filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| aji_dir.join("aji-runtime.json"))
}

/// The one pack folder `key` (`trt`, `trtrtx`) names in the `aji-runtime.json` libaji in `aji_dir`
/// reads ([`runtime_json`]), if that folder exists.
pub fn runtime_pack(aji_dir: &Path, key: &str) -> Option<PathBuf> {
    runtime_pack_in(&runtime_json(aji_dir, std::env::var_os("AJI_RUNTIME_JSON")), key)
}

/// [`runtime_pack`] from the file `json`. A relative folder resolves against the file's own folder,
/// as libaji resolves it (beside libaji, that's `aji_dir`).
pub fn runtime_pack_in(json: &Path, key: &str) -> Option<PathBuf> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(json).ok()?).ok()?;
    let s = match &v[key] {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Array(a) => a.iter().find_map(|x| x.as_str())?,
        _ => return None,
    };
    let dir = if Path::new(s).is_absolute() { PathBuf::from(s) } else { json.parent()?.join(s) };
    dir.is_dir().then_some(dir)
}

/// Before libaji loads from `aji_dir`: when a folder its `aji-runtime.json` names is missing, why,
/// instead of a missing-runtime error later. Only the folders this copy uses count, so a GUI copy
/// that keeps its runtime inside itself still runs while the shared store's drive is unplugged.
/// `shared` is the per-user store's default path.
pub fn check_runtime(aji_dir: &Path, shared: &Path) -> Result<(), String> {
    let Some(dirs) = runtime_dirs(aji_dir) else {
        // unreadable: libaji reports it
        return Ok(());
    };
    let Some(gone) = dirs.iter().find(|d| !d.is_dir()) else {
        return Ok(());
    };
    if let Some(m) = missing(shared).filter(|_| aji_runtime::paths::inside(gone, shared)) {
        return Err(m);
    }
    Err(format!(
        "the GPU runtime folder {} (named in {}) isn't there. Is its drive connected? Otherwise set the runtime up again (`mangajanai setup`, or in MangaJaNai GUI, App Settings > Storage).",
        gone.display(),
        aji_dir.join("aji-runtime.json").display()
    ))
}

/// `store location`'s output for the store at `root`.
pub fn location_text(root: &Path, json: bool) -> String {
    let loc = location::location(root);
    if json {
        let (moved, target, available) = match &loc {
            Location::Default => (false, None, true),
            Location::Moved { target, available } => (true, Some(target.to_string_lossy().into_owned()), *available),
        };
        let out = serde_json::json!({"root": root.to_string_lossy(), "moved": moved, "target": target, "available": available});
        serde_json::to_string_pretty(&out).unwrap()
    } else {
        match loc {
            Location::Default => format!("default {}", root.display()),
            Location::Moved { target, available } => {
                format!("moved {} -> {} ({})", root.display(), target.display(), if available { "available" } else { "missing" })
            }
        }
    }
}

fn mb(b: u64) -> String {
    format!("{:.0} MB", b as f64 / 1e6)
}

/// Runs `c` on the store at `root`, writing `location`'s output and the `--progress lines` (when
/// `lines`) to `out`, human output to stderr. Err is aji-runtime's message.
pub fn run_at(root: &Path, c: &Command, lines: bool, out: &mut dyn Write) -> Result<(), String> {
    // `waiting` and `progress` both write lines, so they share `out`.
    let out = RefCell::new(out);
    let say = |s: std::fmt::Arguments| {
        if lines {
            let mut o = out.borrow_mut();
            let _ = writeln!(o, "{s}");
            let _ = o.flush();
        }
    };
    let moved = match c {
        Command::Location { json } => {
            let _ = writeln!(out.borrow_mut(), "{}", location_text(root, *json));
            return Ok(());
        }
        Command::Reset => {
            // aji-runtime's refusal names its own command
            location::reset(root).map_err(|e| e.to_string().replace("aji-runtime move --default", "mangajanai store move --default"))?;
            eprintln!("The store is at the default path {} (empty until an app installs its packs again).", root.display());
            return Ok(());
        }
        Command::Move(dest) => Some(dest),
        Command::MoveBack => None,
    };
    let mut waiting = || {
        say(format_args!("STORE_WAIT"));
        eprintln!("Waiting for another installer to finish with the store...");
    };
    let mut last = 0u64;
    let mut progress = |done: u64, total: u64| {
        say(format_args!("STORE_MOVE {done} {total}"));
        if done == 0 || done == total || done - last >= 100_000_000 {
            last = done;
            eprintln!("Copying the store: {} of {}", mb(done), mb(total));
        }
    };
    match moved {
        Some(dest) => location::move_to(root, dest, &mut waiting, &mut progress),
        None => location::move_back(root, &mut waiting, &mut progress),
    }
    .map_err(|e| e.to_string())?;
    match location::location(root) {
        Location::Moved { target, .. } => eprintln!("The store is now in {} ({} links there).", target.display(), root.display()),
        Location::Default => eprintln!("The store is in {}.", root.display()),
    }
    say(format_args!("STORE_DONE"));
    Ok(())
}

/// `mangajanai store ...`: 0, or 1 after printing `error: ...` (a usage error is Err, exit 2).
pub fn run(args: &[String], json: bool, to_default: bool, lines: bool) -> Result<i32, String> {
    let c = Command::parse(args, json, to_default)?;
    let root = root()?;
    match run_at(&root, &c, lines, &mut std::io::stdout().lock()) {
        Ok(()) => Ok(0),
        Err(e) => {
            eprintln!("error: {e}");
            Ok(1)
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn runtime_packs_resolve_like_libaji() {
        let root = std::env::temp_dir().join(format!("mangajanai-runtime-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (aji, data) = (root.join("inference"), root.join("data"));
        for d in [aji.join("packs").join("trt"), data.join("packs").join("trt"), root.join("abs-trt")] {
            std::fs::create_dir_all(d).unwrap();
        }
        // the default file beside libaji: relative to aji_dir, which is its folder
        let beside = runtime_json(&aji, None);
        assert_eq!(beside, aji.join("aji-runtime.json"));
        assert_eq!(runtime_json(&aji, Some("".into())), beside, "an empty AJI_RUNTIME_JSON doesn't count");
        std::fs::write(&beside, r#"{"trt": "packs/trt"}"#).unwrap();
        assert_eq!(runtime_pack_in(&beside, "trt"), Some(aji.join("packs").join("trt")));
        // a file AJI_RUNTIME_JSON names elsewhere: relative to that file's folder, not aji_dir
        let named = data.join("aji-runtime.json");
        assert_eq!(runtime_json(&aji, Some(named.clone().into_os_string())), named);
        std::fs::write(&named, r#"{"trt": ["packs/trt"], "trtrtx": "missing"}"#).unwrap();
        assert_eq!(runtime_pack_in(&named, "trt"), Some(data.join("packs").join("trt")));
        assert_eq!(runtime_pack_in(&named, "trtrtx"), None, "a folder that isn't there");
        // an absolute folder as it is
        let abs = root.join("abs-trt");
        std::fs::write(&named, serde_json::json!({ "trt": abs.to_string_lossy() }).to_string()).unwrap();
        assert_eq!(runtime_pack_in(&named, "trt"), Some(abs));
        // no file, or no such key
        assert_eq!(runtime_pack_in(&root.join("none.json"), "trt"), None);
        assert_eq!(runtime_pack_in(&beside, "trtrtx"), None);
        let _ = std::fs::remove_dir_all(&root);
    }
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mangajanai-store-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    fn run_lines(root: &Path, c: &Command) -> (Result<(), String>, Vec<String>) {
        let mut out = Vec::new();
        let r = run_at(root, c, true, &mut out);
        (r, String::from_utf8(out).unwrap().lines().map(str::to_string).collect())
    }

    /// A store with a pack in it, at `root`.
    fn store_at(root: &Path) {
        let s = aji_runtime::Store::open(root).unwrap();
        let p = s.pack_dir("trt", "1");
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join("nvinfer.dll"), vec![7u8; 1000]).unwrap();
    }

    #[test]
    fn commands_parse() {
        assert_eq!(Command::parse(&args(&["location"]), false, false), Ok(Command::Location { json: false }));
        assert_eq!(Command::parse(&args(&["location"]), true, false), Ok(Command::Location { json: true }));
        assert_eq!(Command::parse(&args(&["move", "D:/x"]), false, false), Ok(Command::Move("D:/x".into())));
        assert_eq!(Command::parse(&args(&["move"]), false, true), Ok(Command::MoveBack));
        assert_eq!(Command::parse(&args(&["reset"]), false, false), Ok(Command::Reset));
        for (a, json, def) in [
            (&["move"][..], false, false),
            (&["move", "D:/x"][..], false, true),
            (&["reset"][..], true, false),
            (&["location", "x"][..], false, false),
            (&[][..], false, false),
            (&["bogus"][..], false, false),
        ] {
            assert!(Command::parse(&args(a), json, def).is_err(), "{a:?} {json} {def}");
        }
    }

    #[test]
    fn location_reads_like_aji_runtime() {
        let dir = temp("location");
        let root = dir.join("aji");
        assert_eq!(location_text(&root, false), format!("default {}", root.display()));
        let j: serde_json::Value = serde_json::from_str(&location_text(&root, true)).unwrap();
        assert_eq!(j["moved"], false);
        assert_eq!(j["available"], true);
        assert!(j["target"].is_null());
        assert_eq!(j["root"], root.to_string_lossy().as_ref());
        assert!(missing(&root).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn move_away_and_back_with_progress_lines() {
        let dir = temp("move");
        let root = dir.join("aji");
        let dest = dir.join("elsewhere");
        store_at(&root);

        let (r, lines) = run_lines(&root, &Command::Move(dest.clone()));
        r.unwrap();
        // STORE_MOVE 0 <total>, ..., STORE_MOVE <total> <total>, STORE_DONE
        let moves: Vec<(u64, u64)> = lines
            .iter()
            .filter_map(|l| l.strip_prefix("STORE_MOVE "))
            .map(|l| l.split_once(' ').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap())
            .collect();
        let total = moves[0].1;
        assert!(total >= 1000);
        assert_eq!(moves.first(), Some(&(0, total)));
        assert_eq!(moves.last(), Some(&(total, total)));
        assert_eq!(lines.last().map(String::as_str), Some("STORE_DONE"));
        assert_eq!(lines.len(), moves.len() + 1, "{lines:?}");
        // reached through the default path
        assert_eq!(std::fs::read(root.join("packs/trt/1/nvinfer.dll")).unwrap(), vec![7u8; 1000]);
        let j: serde_json::Value = serde_json::from_str(&location_text(&root, true)).unwrap();
        assert_eq!(j["moved"], true);
        assert_eq!(j["available"], true);
        assert!(location_text(&root, false).ends_with("(available)"));

        // reset is refused while the folder is there, with nothing changed
        let (r, lines) = run_lines(&root, &Command::Reset);
        let e = r.unwrap_err();
        assert!(e.contains("move it back instead (mangajanai store move --default)"), "{e}");
        assert!(lines.is_empty());

        let (r, lines) = run_lines(&root, &Command::MoveBack);
        r.unwrap();
        assert_eq!(lines.last().map(String::as_str), Some("STORE_DONE"));
        assert_eq!(location_text(&root, false), format!("default {}", root.display()));
        assert!(!dest.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refusals_change_nothing_and_print_no_done() {
        let dir = temp("refuse");
        let root = dir.join("aji");
        store_at(&root);
        let full = dir.join("full");
        std::fs::create_dir_all(&full).unwrap();
        std::fs::write(full.join("x"), b"x").unwrap();
        for dest in [full.clone(), PathBuf::from("relative"), root.join("packs")] {
            let (r, lines) = run_lines(&root, &Command::Move(dest.clone()));
            assert!(r.is_err(), "{}", dest.display());
            assert!(!lines.contains(&"STORE_DONE".to_string()));
            assert_eq!(location::location(&root), Location::Default);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_folder_says_so_until_reset() {
        let dir = temp("missing");
        let root = dir.join("aji");
        let dest = dir.join("drive");
        store_at(&root);
        run_lines(&root, &Command::Move(dest.clone())).0.unwrap();
        // the drive is unplugged
        std::fs::rename(&dest, dir.join("unplugged")).unwrap();
        assert!(location_text(&root, false).ends_with("(missing)"));
        let j: serde_json::Value = serde_json::from_str(&location_text(&root, true)).unwrap();
        assert_eq!((j["moved"].as_bool(), j["available"].as_bool()), (Some(true), Some(false)));
        let m = missing(&root).unwrap();
        assert!(m.contains("isn't available. Is its drive connected?") && m.contains("mangajanai store reset"), "{m}");
        // moving back can't, reset can
        assert!(run_lines(&root, &Command::MoveBack).0.is_err());
        run_lines(&root, &Command::Reset).0.unwrap();
        assert_eq!(location::location(&root), Location::Default);
        assert!(missing(&root).is_none());
        assert!(dir.join("unplugged").join("packs").is_dir(), "reset never touches the folder");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_runtime_json(aji_dir: &Path, v: serde_json::Value) {
        std::fs::create_dir_all(aji_dir).unwrap();
        std::fs::write(aji_dir.join("aji-runtime.json"), serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    }

    #[test]
    fn runtime_dirs_resolve_relative_paths_against_the_aji_folder() {
        let dir = temp("dirs");
        let aji = dir.join("app");
        assert!(runtime_dirs(&aji).is_none());
        let abs = dir.join("abs-trt");
        write_runtime_json(
            &aji,
            serde_json::json!({"format": 1, "trt": abs.to_string_lossy(), "trt_builder": ["runtime/packs/b/1", "runtime/packs/b/2"],
                               "trtrtx": "../rtx", "models": ["runtime/packs/m/1"], "other": "ignored"}),
        );
        assert_eq!(
            runtime_dirs(&aji).unwrap(),
            vec![abs, aji.join("runtime/packs/b/1"), aji.join("runtime/packs/b/2"), aji.join("../rtx"), aji.join("runtime/packs/m/1")]
        );
        std::fs::write(aji.join("aji-runtime.json"), b"not json").unwrap();
        assert!(runtime_dirs(&aji).is_none());
        assert!(check_runtime(&aji, &dir.join("aji")).is_ok(), "an unreadable file is libaji's to report");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A GUI copy that keeps its runtime inside itself: the shared store's drive being unplugged
    /// doesn't matter to it; its own folder going missing does.
    #[test]
    fn only_the_folders_this_copy_uses_count() {
        let dir = temp("copy");
        let shared = dir.join("aji");
        store_at(&shared);
        run_lines(&shared, &Command::Move(dir.join("drive"))).0.unwrap();
        std::fs::rename(dir.join("drive"), dir.join("unplugged")).unwrap();
        assert!(missing(&shared).is_some());

        let copy = dir.join("portable");
        let own = copy.join("runtime/packs/trt/1");
        std::fs::create_dir_all(&own).unwrap();
        write_runtime_json(&copy, serde_json::json!({"format": 1, "trt": "runtime/packs/trt/1"}));
        check_runtime(&copy, &shared).unwrap();

        std::fs::remove_dir_all(copy.join("runtime")).unwrap();
        let e = check_runtime(&copy, &shared).unwrap_err();
        assert!(e.contains("isn't there. Is its drive connected?") && e.contains("runtime"), "{e}");
        assert!(!e.contains("store reset"), "not the shared store's message: {e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_runtime_in_the_unplugged_shared_store_says_so() {
        let dir = temp("shared");
        let shared = dir.join("aji");
        store_at(&shared);
        run_lines(&shared, &Command::Move(dir.join("drive"))).0.unwrap();
        let app = dir.join("app");
        write_runtime_json(&app, serde_json::json!({"format": 1, "trt": shared.join("packs/trt/1").to_string_lossy()}));
        check_runtime(&app, &shared).unwrap();
        std::fs::rename(dir.join("drive"), dir.join("unplugged")).unwrap();
        let e = check_runtime(&app, &shared).unwrap_err();
        assert!(e.contains("shared runtime's folder") && e.contains("mangajanai store reset"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
