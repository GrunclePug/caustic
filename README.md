# caustic

GPU-accelerated photon playground and general-relativistic physics studio in pure safe Rust, unifying a Solar System photon simulator (both exact `1:1` NASA scale and an exaggerated all-in-one Orrery mode), a verified 3D rotating Kerr black hole tracer, an interactive multi-emitter optical sandbox, and continuous graded-index (GRIN) optics.

![Exaggerated Orrery Solar System with 5778K Sun, all 8 planets, moons, Rayleigh skies, and Saturn rings](docs/solar-system.png)

![Binary star system with Red Dwarf and Blue Giant casting real dual-colored overlapping shadows behind Earth](docs/binary-stars.png)

![Rogue Schwarzschild black hole dropped in front of Earth bending sunlight into crossed lensed shadows](docs/blackhole-lensing.png)

![True-ratio 1:1 Solar Eclipse with Moon at exact 363,300 km perigee casting a tapering umbra onto Earth](docs/solar-eclipse.png)

![Saturn at exact 1:1 scale with 1.28-2.35 R icy rings casting translucent shadows in 5778K sunlight](docs/saturn-rings.png)

![Multi-emitter photon sandbox with green laser, white beam, beam splitter, diamond prism, and planetary atmosphere](docs/sandbox.png)

![Dispersive prism and concave mirror spectral caustic](docs/photons-prism.png)

![Rotating Kerr black hole rendered by caustic](docs/kerr-blackhole.png)

## Overview

`caustic` is a modular GPU physics engine built on `wgpu` (Vulkan) and WGSL compute shaders with zero `unsafe` code. Launching `caustic` opens a unified dark-glass interactive studio where every named mode sits one click away in a minimal floating pill bar (`H` or `Tab` hides all UI for a full-bleed canvas):

* **caustic-core**: Shared Vulkan/WGSL GPU context, timestamp profiling, CIE 1931 2-degree spectral/blackbody LUTs, and Troy Sobotka AgX Punchy presentation pass.
* **caustic-blackhole**: Backward-traced 3D rotating Kerr black hole renderer verified against an independent Boyer-Lindquist CPU `f64` oracle.
* **caustic-photons**: Real-time forward-in-time spectral (`380..780 nm`) photon engine supporting a true-ratio `f64` Keplerian Solar System, multi-emitter optical sandboxes, continuous GRIN eikonal fields, and curved equatorial Ingoing Kerr-Schild spacetime.
* **caustic-app**: Unified minimal `egui` studio and headless CLI for rendering, benchmarking, and physics verification.

## Features

* **Real (1:1) & Orrery Solar System modes**: Switch live between exact `1:1` NASA radii, J2000 mean semi-major axes, eccentricities, Kepler's Third Law periods, and Bond albedos for the Sun, all 8 planets, Moon, Io, Europa, and Saturn's rings (`1.28-2.35 R`), or an exaggerated `Orrery` view where the Sun, every planet, moon, Rayleigh atmosphere, and ring shadow fit together on one screen — all rendered with real 2K spacecraft textures, mipmapped 3D sphere lighting, live axial rotation, Cassini ring banding, and eclipse umbra/penumbra shading.
* **Floating-origin camera & frustum-sampled sunlight**: Computes camera-relative `f64` coordinates before GPU upload and switches automatically to frustum importance-sampled finite-angular-disk `5778 K` sunlight (`0.533 deg` at Earth, `0.056 deg` at Saturn, `0.018 deg` at Neptune), enabling seamless zoom across more than six orders of magnitude (`90 AU` down to `7,500 km`) with true total/annular solar eclipses, Rayleigh-refracted lunar eclipses, Saturn ring shadows, and Io transits.
* **Editable Space (Star Classes, Binary Stars & Rogue Black Hole)**: Swap the Sun's Planck spectrum live between **Red Dwarf (`3,100 K`)**, **Sun (`5,778 K`)**, and **Blue Giant (`12,500 K`)**; spawn a draggable orbiting **Binary Companion Star** that casts real dual-colored overlapping shadows across every planet; or drop a draggable **Schwarzschild Black Hole** into the Solar System to bend sunlight and planet shadows via exact isotropic General Relativity (`n(r) = (1+u)^3/(1-u)` with Shapiro delay in Wavefront mode).
* **KSP/KSA map view & staged astronomical events**: Draws live Keplerian orbit ellipses, clickable body reticles, logarithmic time warp (`1x` to `30d/s`), live telemetry (view height, Sun distance, solar angular diameter, and light-travel delay), and one-click presets for `Lunar Eclipse`, `Solar Eclipse`, `Saturn Rings`, `Io Transit`, `Binary Shadows`, and `BH Lensing`.
* **Multi-emitter physical light sources**: Combine up to 16 simultaneous emitters (`Beam`, `Point`, `Spotlight`, `Star Disk`) with equal-energy white, true Planck blackbody temperatures (`2000-15000 K`), or monochromatic lasers (`400-700 nm`).
* **Interactive photon sandbox & real glass catalog**: Click to move, `Shift+drag` to rotate, add (`Prism`, `Lens`, `Mirror`, `Arc`, `Beam Splitter`, `Matte Wall`, `Planet`, `Stop`), or delete elements live using published refractive dispersion (`Water`, `BK7 Glass`, `SF11 Flint`, `Diamond`, plus studio `High-Disp`), exact unpolarized Fresnel reflection/refraction, TIR, and Lambertian albedo scattering.
* **Continuous GRIN eikonal optics**: Integrates Fermat's eikonal Hamiltonian `H = 1/2 (|p|^2 - n(x, lambda)^2) = 0` via RK4 across an aberration-free **Luneburg Lens**, a chromatic inverse-square **Optical Black Hole**, and a **Thermal Mirage** caustic.
* **Exact rotating Kerr geodesics (3D & 2D)**: Traces 3D Outgoing Kerr-Schild geodesics with a Page-Thorne (1974) accretion disk and 2D forward Ingoing Kerr-Schild photon wavefronts with Shapiro delay and frame-dragging asymmetry across `a in [-0.998, +0.998]`.
* **High-FPS stochastic strided spectral splatting**: Accumulates strictly non-negative fixed-point CIE 1931 XYZ with unbiased strided arc-length splatting, smooth temporal EMA for animated orbits, and automatic idle convergence.
* **Independent verification**: Tests GPU black hole outputs against a CPU `f64` Boyer-Lindquist DOPRI5 oracle, alongside unit tests for NASA radii/Kepler's Third Law/eclipse geometry, Fresnel/prism refraction, Planck/Rayleigh physics, GRIN lensing, and headless `lavapipe` determinism.
* **Deterministic simulation crates**: `clippy.toml` bans hash maps, wall-clock reads, and platform float transcendentals in `caustic-blackhole` and `caustic-photons`, which use `libm` instead.
* **Pure safe Rust**: Compiles with `unsafe_code = "forbid"`, embedded WGSL shaders, and no C/C++ build toolchain.

## Installation

### Requirements

* Rust `1.100` or newer (edition 2024)
* GNU Make
* A Vulkan 1.2+ driver (NVIDIA, AMD, Intel, or Mesa `lavapipe` for software headless verification; `make test` requires `lavapipe`)

### Build

```sh
git clone https://github.com/grunclepug/caustic
cd caustic
make build
sudo make install
```

## Usage

### Unified Interactive Studio

Launch the unified studio — it opens in the **Space** tab on the exaggerated **Orrery** Solar System view, with a minimal two-tab top bar (**Space** and **Sandbox**, defaulting to **Prism**) and presets inside each tab's controls panel:

```sh
caustic
caustic photons view --scene solar-system --solar-scale real --solar-focus solar-eclipse
caustic photons view --scene solar-system --solar-scale orrery
caustic photons view --scene prism
caustic view --spin 0.95 --radius 22 --inclination 82
```

Tabs & built-in presets:

* **Space**: `Solar System` (`Orrery` & `Real (1:1)`, `4`), `Black Hole 3D` (`0`), `Kerr Beam` (`9`), `Kerr Pulsar`
* **Sandbox**: `Prism` (`1`, default), `Cavity` (`2`), `Lens` (`3`), `Multi-Lab` (`5`), `Luneburg` (`6`), `Optical BH` (`7`), `Mirage` (`8`)

### Headless Rendering, Benchmarks & Verification

```sh
caustic photons render --scene solar-system --solar-focus solar-eclipse --frames 120 --output solar-eclipse.png
caustic photons render --scene solar-system --solar-focus lunar-eclipse --frames 120 --output lunar-eclipse.png
caustic photons render --scene solar-system --solar-focus saturn --frames 120 --output saturn.png
caustic photons render --scene solar-system --solar-focus io-transit --frames 120 --output io-transit.png
caustic photons render --scene solar-system --solar-focus solar-eclipse --mode pulse --frames 72 --output solar-pulse.png
caustic photons bench --scene solar-system --solar-focus lunar-eclipse --width 1920 --height 1080

caustic render --spin 0.998 --radius 20 --inclination 82 --output kerr.png
caustic bench --spin 0.998
caustic verify --width 512 --height 512

caustic --software photons view --scene prism --width 640 --height 400 --headless out/
caustic --software view --width 640 --height 400 --headless out/ --frames 4
```

`--headless DIR` renders the full studio (simulation plus UI overlay) offscreen on a fixed 60 Hz clock instead of opening a window, and writes `studio.png` and a deterministic `studio-state.txt` into `DIR`. Identical runs on the same adapter produce byte-identical state dumps.

### Interactive controls

| Key / Input | Action |
| --- | --- |
| `0` / `1`-`9` | Switch named mode (`0` = Kerr Black Hole 3D, `1`-`9` = forward photon presets) |
| `H` / `Tab` | Toggle minimal floating HUD visibility |
| `P` | Pause / resume orbital clock in Solar System mode |
| Left click / drag | Focus clicked body or pan (Solar System), orbit (3D Black Hole), or drag emitter / optical element |
| `Shift` + Left drag | Rotate selected optical element |
| Right drag | Aim active photon emitter beam angle |
| Scroll wheel | Seamless zoom across 6+ orders of magnitude (Solar System) or adjust camera field of view |
| `M` | Toggle Steady accumulation vs Wavefront pulse mode |
| `Space` | Fire synchronized photon wavefront pulse (Wavefront mode) |
| `[` / `]` | Halve / double Solar System time warp, or decrease / increase Kerr spin `a` / dispersion scale |
| `Q` / `E` | Rotate selected object or emitter angle |
| `Delete` / `Backspace` | Delete selected object or extra emitter |
| `-` / `=` | Decrease / increase exposure |
| `S` | Save full-resolution PNG screenshot |
| `R` | Reset current mode |
| `Esc` | Quit |

### Configuration (Forward Photons, Solar System & GRIN)

| Flag | Default | Description |
| --- | --- | --- |
| `--scene` | `prism` | Preset: `prism`, `cardioid`, `lens`, `solar-system`, `sandbox`, `luneburg`, `optical-bh`, `mirage`, `kerr-beam`, `kerr-pulsar` |
| `--solar-focus` | `system` | Solar System focus or event: `system`, `inner`, `lunar-eclipse`, `solar-eclipse`, `saturn`, `io-transit`, `sun`, `mercury`, `venus`, `earth`, `moon`, `mars`, `jupiter`, `io`, `uranus`, `neptune` |
| `--solar-scale` | `orrery` | Solar System scale: `orrery` / `cartoon` (exaggerated all-in-one view) or `real` (`1:1` exact NASA ratios) |
| `--mode` | `accumulate` | Transport mode: `accumulate` (Steady) or `pulse` (Wavefront) |
| `--photons` | `1000000` | Photon pool size (persistent count in Wavefront; scaled per-frame batch in Steady) |
| `--substeps` | `4` | Integration substeps per frame in Wavefront mode |
| `--spin` | `0.95` | Kerr black hole spin `a` in `[-0.998, +0.998]` |
| `--dispersion` | preset | Dispersion multiplier (`0.0` = achromatic) |
| `--strength` | `1.0` | GRIN refractive field strength multiplier |
| `--exposure` | `1.0` | Radiance exposure multiplier |
| `--seed` | `42` | Deterministic PRNG seed |
| `--software` | `false` | Force the Mesa `lavapipe` (`llvmpipe`) software Vulkan adapter; fails if it is not installed |
| `--headless` | unset | `view` / `photons view`: render the studio offscreen into this directory instead of opening a window |
| `--frames` | `8` | With `--headless`: studio frames to step before capturing |

## Development

```sh
make run
make test
make lint
make fmt
make fmt-check
make ci
make build
make bench
make photons-bench
make render
make clean
```

## Texture Credits

* **Sun, Mercury, Venus, Earth (+ Clouds), Moon, Mars, Jupiter, Saturn (+ Rings), Uranus, Neptune**: [Solar System Scope Textures](https://www.solarsystemscope.com/textures/) (NASA elevation and spacecraft imagery, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
* **Io & Europa**: NASA / JPL / USGS Galileo and Voyager global mosaics (Public Domain / CC0 via Wikimedia Commons). See [crates/caustic-photons/assets/planets/CREDITS.md](crates/caustic-photons/assets/planets/CREDITS.md).

## Contributing

Fork the repository and open a pull request.

## License

MIT. See [LICENSE](LICENSE).

## Author

Chad Humphries | [Website](https://grunclepug.com/) | [GitHub](https://github.com/GrunclePug) | [More projects](https://github.com/GrunclePug?tab=repositories)
