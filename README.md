# Audio Visualizer

Python desktop audio visualizer with GPU-accelerated rendering (ModernGL / GLSL) and FFmpeg video export.

---

## Install

### ⭐ Easiest — packaged app (single file)

A self-contained build with Python, Qt, ModernGL and the shaders all bundled. Nothing to install except FFmpeg (see note).

| OS | File | Run |
|----|------|-----|
| **Linux** | `AudioVisualizer-x86_64.AppImage` | `chmod +x AudioVisualizer-x86_64.AppImage` then double-click or `./AudioVisualizer-x86_64.AppImage` |
| **Windows** | `AudioVisualizer.exe` | double-click (SmartScreen: *More info → Run anyway*) |
| **macOS (Apple Silicon)** | `AudioVisualizer-macos-arm64.zip` | unzip, `xattr -dr com.apple.quarantine AudioVisualizer.app`, then right-click → Open |
| **macOS (Intel, 12+)** | `AudioVisualizer-macos-x86_64.zip` | same as above — built for macOS 12 Monterey (e.g. Mac Pro 2013) |

Grab it from the **[Releases](https://github.com/BouleMagique/audio-visualizer/releases)** page, or build it yourself (below).

> **⚠️ FFmpeg required** for video export (not bundled): `sudo pacman -S ffmpeg` / `sudo apt install ffmpeg` / `winget install Gyan.FFmpeg`.
> **GPU:** rendering uses the system's OpenGL drivers (OpenGL 3.3+), which is normal — they are not bundled.

### 🔨 Build the package

```bash
bash build-linux.sh      # -> dist/AudioVisualizer-x86_64.AppImage
```

Needs Python 3.10+. The script creates an isolated venv, installs the deps + PyInstaller, bundles the GLSL shaders, and wraps everything with `appimagetool` (downloaded automatically on first run). Build happens in a local cache dir (`~/.cache/audio-visualizer-build`) to avoid PyInstaller issues on network mounts.

*Windows (`.exe`) and macOS (`.app`) build scripts follow the same PyInstaller approach, per-OS (PyInstaller does not cross-compile). macOS: `bash build-macos.sh` (native arch) or `TARGET_ARCH=x86_64 bash build-macos.sh` for an Intel/macOS 12 build from Apple Silicon (Rosetta, PySide6 6.9.3); Python 3.12 is fetched via uv. The first launch asks for microphone access — needed to read BlackHole in live mode.*

### 🐍 From source (developer mode)

```bash
git clone https://github.com/BouleMagique/audio-visualizer
cd audio-visualizer
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

**System requirements:** Python 3.10+, FFmpeg in PATH, GPU with OpenGL 3.3+.

---

## Run

- **Packaged app:** just launch the AppImage.
- **From source:** `python main.py`

---

## Visualization modes

| Mode | Description |
|------|-------------|
| Radial | Circular bars radiating outward |
| Mirror | Symmetric vertical bars |
| Linear | Bottom-up bars (up to 512) |
| Oscilloscope | Lissajous figure |
| Halo | Smooth waveform ring |
| Halo Bass | Polar bass waterfall (12 rings) |
| Halo Sine | Catmull-Rom spline ring with glow, fill and center image |
| Halo Bass 2 | EMA-smoothed neon waterfall |
| Tunnel Arcade | SDF polygon tunnel, kick warp, chromatic aberration |
| Sine Plat | Horizontal mirrored waveform, with a view zoom that also shows what symmetry pushes off-screen |
| Nuclear Shockwave | Concentric kick-triggered shockwaves |
| Void Pull | Spiral with gravity-pull on kick |
| **Encre liquide** | Swirling glossy ink, the current turns on every bar |
| **Fractale 3D** | Flight through a morphing lattice of spheres |
| **Voyage fractal** | Endless flight through five fractal worlds; "Morph C" twists the formulas (0 to 200, LFO-ready) |

## Live mode (projection / VJ)

- **● Live** (Audio group): analyses what the machine plays instead of a file.
  - Linux (PipeWire / PulseAudio): pick a "Sortie PC" monitor — YouTube, Spotify, Traktor…
  - macOS: install [BlackHole](https://github.com/ExistentialAudio/BlackHole) and route the output to it (Multi-Output Device to keep hearing it).
  - Windows: "Stereo Mix" if available, otherwise [VB-Cable](https://vb-audio.com/Cable/).
  - Analysis window: Réactif 1024 (~11 ms) / Équilibré 2048 (~21 ms) / Précis 4096 (~43 ms).
- **Sortie** group: opens the composition alone, fullscreen on the chosen screen (projector), vsync-paced. Esc closes, F / double-click toggles fullscreen. The preview pauses while it runs (optional).
- On a Wayland session the app runs through XWayland (`QT_QPA_PLATFORM=xcb`): ModernGL attaches to Qt's GL contexts through GLX only. Set `QT_QPA_PLATFORM` yourself to override.

## Features

- Multi-layer compositing (locked background + up to 6 independent visual layers, per-layer FBO, blend modes, palettes)
- 5 built-in palettes + 2 custom palette modes (amplitude / frequency mapping)
- Images: PNG, JPG, WebP, BMP, TIFF, SVG (rasterised at load, transparent areas render black, i.e. see-through on additive layers)
- Canvas format: Auto (fills the screen), 16:9 or 4:3 — applies to preview, output window and export
- Background image with bass-reactive zoom pulse
- Center image overlay with glow ring and pulse
- Tempo-driven modes (Encre, Fractale, Voyage): speed in multiples of the BPM, and a sound source per effect (tempo, kick, bass, mids, highs, volume)
- White flash on kick / bass hits, 4 kick-detection modes
- Export to MP4 via FFmpeg — 720p / 1080p / 4K (16:9 or 4:3), 30 or 60 fps, H.264 + AAC 320k

## Stack

| Component | Library |
|-----------|---------|
| GPU render | ModernGL 5.x + GLSL 3.30 |
| Audio decode | soundfile |
| Audio playback | sounddevice |
| FFT / DSP | numpy + scipy |
| UI | PySide6 |
| Images | Pillow |
| Export | FFmpeg (subprocess) |
