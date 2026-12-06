//! Offscreen Studio rendering for verification without a window.
//!
//! Steps the same frame path as the interactive Studio (egui UI pass, simulation, egui
//! overlay) into an offscreen texture on a synthetic fixed-step clock, then writes a PNG
//! screenshot and a deterministic text state dump. Two runs with the same arguments on
//! the same adapter produce byte-identical state dumps.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use egui::{Pos2, Rect, Vec2};

use caustic_core::gpu::{GpuContext, block_on};
use caustic_core::post::{readback_rgba8_texture, write_atomic, write_rgba8_png};

use super::{StudioApp, StudioConfig, apply_minimal_theme};

/// Synthetic frame step of the headless clock (60 Hz).
const FRAME_DT: Duration = Duration::from_nanos(16_666_667);

/// Offscreen target format; matches the sRGB swapchain formats the window prefers.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Files written by [`run_studio_headless`].
#[derive(Debug)]
pub struct HeadlessOutput {
    /// Screenshot of the final frame, simulation and UI overlay included.
    pub png: PathBuf,
    /// Deterministic text dump of the Studio state after the final frame.
    pub state: PathBuf,
}

/// Egui geometry of the last frame, recorded for the state dump.
#[derive(Debug, Default)]
struct UiStats {
    shapes: usize,
    textures_set: usize,
}

/// Render `frames` Studio frames offscreen and write `studio.png` and `studio-state.txt`
/// into `out_dir`.
///
/// Uses a headless GPU context (lavapipe when `cfg.force_fallback` is set) at
/// `cfg.width` x `cfg.height` physical pixels and a pixels-per-point of 1.
pub fn run_studio_headless(
    cfg: StudioConfig,
    frames: u32,
    out_dir: &Path,
) -> Result<HeadlessOutput> {
    if frames == 0 {
        bail!("headless studio needs at least one frame");
    }
    let width = cfg.width.max(1);
    let height = cfg.height.max(1);
    let gpu = GpuContext::new_headless(cfg.force_fallback)?;
    log::info!(
        "headless studio on {} ({:?}, {})",
        gpu.adapter_info.name,
        gpu.adapter_info.device_type,
        gpu.adapter_info.driver_info
    );
    let max_side = gpu.device.limits().max_texture_dimension_2d;
    if width > max_side || height > max_side {
        bail!("headless size {width}x{height} exceeds the adapter's {max_side} px texture limit");
    }
    // Per-pixel simulation buffers can still exceed buffer limits below the texture limit;
    // capture those validation and allocation errors instead of letting wgpu panic.
    let oom_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Only differences between clock readings matter, so any base instant gives the
    // same simulation; every later reading is base + n * FRAME_DT.
    let start = super::wall_now();
    let mut app = StudioApp::new(cfg, start);
    let egui_ctx = egui::Context::default();
    apply_minimal_theme(&egui_ctx);
    let gfx = app.create_gfx(gpu, egui_ctx, None, width, height, FORMAT);

    let target = gfx.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("studio-headless-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    if let Some(err) = block_on(validation_scope.pop()) {
        bail!("allocate {width}x{height} headless studio: {err}");
    }
    if let Some(err) = block_on(oom_scope.pop()) {
        bail!("allocate {width}x{height} headless studio: {err}");
    }
    app.gfx = Some(gfx);

    let mut stats = UiStats::default();
    for frame in 1..=frames {
        let elapsed = FRAME_DT * frame;
        let now = start + elapsed;
        let raw_input = frame_input(width, height, elapsed);
        let Some(output) = app.step_frame(raw_input, 1.0, now) else {
            bail!("studio GPU state missing after initialization");
        };
        let egui::FullOutput {
            mut textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = output;
        stats.shapes = shapes.len();
        stats.textures_set += textures_delta.set.len();

        if let Some(gfx) = &mut app.gfx {
            gfx.apply_texture_uploads(&mut textures_delta);
        }
        let submits = app.encode_frame(&view, shapes, pixels_per_point);
        let Some(gfx) = &mut app.gfx else {
            bail!("studio GPU state missing after encoding");
        };
        gfx.gpu.queue.submit(submits);
        gfx.apply_texture_frees(&mut textures_delta);
    }

    let Some(gfx) = &app.gfx else {
        bail!("studio GPU state missing before readback");
    };
    let rgba = readback_rgba8_texture(&gfx.gpu, &target, width, height)
        .context("read back headless studio frame")?;

    let png = out_dir.join("studio.png");
    let state = out_dir.join("studio-state.txt");
    write_rgba8_png(&png, width, height, &rgba)
        .with_context(|| format!("write {}", png.display()))?;
    let dump = state_dump(&app, frames, &stats);
    write_atomic(&state, dump.as_bytes()).with_context(|| format!("write {}", state.display()))?;
    Ok(HeadlessOutput { png, state })
}

/// Egui input for one headless frame: full-target screen rect, no events.
fn frame_input(width: u32, height: u32, elapsed: Duration) -> egui::RawInput {
    let mut input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(width as f32, height as f32),
        )),
        time: Some(elapsed.as_secs_f64()),
        predicted_dt: FRAME_DT.as_secs_f32(),
        focused: true,
        ..Default::default()
    };
    input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .native_pixels_per_point = Some(1.0);
    input
}

/// Deterministic text dump of the Studio state; adapter and driver names stay out so the
/// dump does not depend on the host.
fn state_dump(app: &StudioApp, frames: u32, stats: &UiStats) -> String {
    let mut s = String::new();
    let scene = &app.photon_scene;
    let (width, height, accum_frames) = app.gfx.as_ref().map_or((0, 0, 0), |g| {
        (g.width, g.height, g.photon_pipeline.accum_frames())
    });
    // Writing to a String cannot fail.
    let _ = writeln!(
        s,
        "caustic {} studio headless state",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(s, "frames: {frames}");
    let _ = writeln!(s, "size: {width}x{height}");
    let _ = writeln!(s, "mode: {} [{}]", app.mode.display_name(), app.mode.slug());
    let _ = writeln!(s, "show_ui: {}", app.show_ui);
    let _ = writeln!(s, "show_inspector: {}", app.show_inspector);
    let _ = writeln!(s, "selection: {:?}", app.selection);
    let _ = writeln!(s, "camera: {:?}", app.camera);
    let _ = writeln!(s, "bh_params: {:?}", app.bh_params);
    let _ = writeln!(s, "bh_settings: {:?}", app.bh_settings);
    let _ = writeln!(s, "bh_full_res: {}", app.bh_full_res);
    let _ = writeln!(s, "photon_settings: {:?}", app.photon_settings);
    let _ = writeln!(s, "photon_accum_frames: {accum_frames}");
    let _ = writeln!(s, "scene: {}", scene.id.name());
    let _ = writeln!(
        s,
        "scene_view: center={:?} half_height={:?}",
        scene.view_center, scene.view_half_height
    );
    let _ = writeln!(
        s,
        "scene_counts: emitters={} elements={} segments={} circles={}",
        scene.emitters.len(),
        scene.elements.len(),
        scene.segments.len(),
        scene.circles.len()
    );
    if scene.id.is_solar_system() {
        let _ = writeln!(
            s,
            "solar: time_s={:?} warp={:?} view_half_height_au={:?} paused={}",
            scene.solar.sim_time_s,
            scene.solar.time_warp,
            scene.solar.view_half_height_au,
            app.orbit_paused
        );
    }
    let _ = writeln!(
        s,
        "egui: shapes={} textures_set={}",
        stats.shapes, stats.textures_set
    );
    s
}
