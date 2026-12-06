//! Offscreen Studio check on lavapipe: the full UI + simulation frame path renders a
//! screenshot, and two identical runs produce byte-identical state dumps.

use std::fs::File;
use std::path::Path;
use std::process::Command;

/// Run `caustic --software <args> --headless <dir>` and return the state dump.
fn run_headless(args: &[&str], dir: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_caustic"))
        .arg("--software")
        .args(args)
        .arg("--headless")
        .arg(dir)
        .output()
        .expect("spawn caustic");
    assert!(
        out.status.success(),
        "caustic {args:?} failed: {}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read_to_string(dir.join("studio-state.txt")).expect("read state dump")
}

/// Decode `studio.png`, check its size, and return the number of distinct pixels.
fn distinct_pixels(path: &Path, width: u32, height: u32) -> usize {
    let file = File::open(path).expect("open studio.png");
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0; reader.output_buffer_size().expect("PNG buffer size fits")];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    assert_eq!((info.width, info.height), (width, height));
    assert_eq!(info.color_type, png::ColorType::Rgba);
    let mut pixels: Vec<&[u8; 4]> = buf[..info.buffer_size()]
        .as_chunks::<4>()
        .0
        .iter()
        .collect();
    pixels.sort_unstable();
    pixels.dedup();
    pixels.len()
}

fn check_deterministic(args: &[&str], width: u32, height: u32, expect_mode: &str) {
    let a = tempfile::tempdir().expect("create temp dir");
    let b = tempfile::tempdir().expect("create temp dir");
    let state_a = run_headless(args, a.path());
    let state_b = run_headless(args, b.path());
    assert_eq!(
        state_a, state_b,
        "state dumps differ between identical runs"
    );
    assert!(
        state_a.contains(&format!("size: {width}x{height}\n")),
        "{state_a}"
    );
    assert!(state_a.contains(expect_mode), "{state_a}");
    assert!(state_a.contains("show_ui: true\n"), "{state_a}");
    // The egui overlay must have produced geometry and uploaded the font atlas.
    let egui = state_a
        .lines()
        .find(|l| l.starts_with("egui: "))
        .expect("egui line in state dump");
    assert!(!egui.contains("shapes=0 "), "{egui}");
    assert!(!egui.ends_with("textures_set=0"), "{egui}");
    // Simulation plus UI text and panels give a frame far from uniform.
    let distinct = distinct_pixels(&a.path().join("studio.png"), width, height);
    assert!(
        distinct > 64,
        "only {distinct} distinct colors in screenshot"
    );
}

#[test]
fn photon_studio_headless_is_deterministic() {
    check_deterministic(
        &[
            "photons",
            "view",
            "--scene",
            "prism",
            "--photons",
            "20000",
            "--exposure",
            "1.239",
            "--width",
            "400",
            "--height",
            "260",
            "--frames",
            "24",
        ],
        400,
        260,
        "mode: Dispersive Prism [prism]\n",
    );
}

#[test]
fn photon_edit_debounce_uses_synthetic_clock() {
    // The first-frame exposure edit holds the interactive (lean) mode for 120 ms, which
    // is 8 synthetic frames; the remaining 16 of 24 frames then accumulate.
    let dir = tempfile::tempdir().expect("create temp dir");
    let state = run_headless(
        &[
            "photons",
            "view",
            "--scene",
            "prism",
            "--photons",
            "20000",
            "--exposure",
            "1.239",
            "--width",
            "200",
            "--height",
            "130",
            "--frames",
            "24",
        ],
        dir.path(),
    );
    assert!(state.contains("interactive_drag: false"), "{state}");
    assert!(state.contains("photon_accum_frames: 16\n"), "{state}");
}

#[test]
fn headless_rejects_oversized_target() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let out = Command::new(env!("CARGO_BIN_EXE_caustic"))
        .args(["--software", "view", "--width", "100000", "--height", "1"])
        .args(["--frames", "1", "--headless"])
        .arg(dir.path())
        .output()
        .expect("spawn caustic");
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("texture limit"), "{stderr}");
}

#[test]
fn black_hole_studio_headless_is_deterministic() {
    check_deterministic(
        &[
            "view",
            "--width",
            "240",
            "--height",
            "160",
            "--max-steps",
            "512",
            "--frames",
            "3",
        ],
        240,
        160,
        "[blackhole-3d]\n",
    );
}
