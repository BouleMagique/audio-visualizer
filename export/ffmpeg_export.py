import subprocess
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Callable

from core.audio import AudioFile
from core.fft import FFTProcessor
from core.layer import LayerManager
from core.beat_clock import CLOCK
from core.sequence import SequencePlayer
from core.montage import Montage
from render.renderer import Renderer
from config.defaults import (
    export_size,
    FPS, FFT_SIZE, CQT_BINS_PER_OCTAVE,
)

# Global analysis resolution; layers resample this to their own bar count.
FFT_ANALYSIS_BARS = 256


class FFmpegExporter:
    """Renders a LayerManager composition frame-by-frame and pipes to FFmpeg."""

    def __init__(self, audio: AudioFile, layer_manager: LayerManager,
                 output_dir: str = ".",
                 resolution: str = "1080p", fps: int = FPS,
                 smoothing_decay: float = 0.85,
                 bass_split: float = 0.60,
                 bass_split_hz: float = 300.0,
                 use_cqt: bool = False,
                 bins_per_octave: int = CQT_BINS_PER_OCTAVE,
                 bg_image_path: str | None = None,
                 center_image_path: str | None = None,
                 progress_cb: Callable[[int, int], None] = None,
                 sequence=None, aspect: float | None = None):
        self.audio = audio
        self.lm = layer_manager
        self.output_dir = Path(output_dir)
        self.width, self.height = export_size(resolution, aspect)
        self.fps = fps
        self.bg_image_path = bg_image_path
        self.center_image_path = center_image_path
        self.progress_cb = progress_cb
        # Preset timeline: (Sequence, {path: PresetData}) — presets change on the
        # bar lines of the manual BPM, starting at the beginning of the track —
        # or (Montage, {path: PresetData}) — presets placed in track time.
        self.sequence = sequence

        self.hop_size = max(1, int(audio.sr / fps))
        self.fft = FFTProcessor(
            sr=audio.sr,
            fft_size=FFT_SIZE,
            # 512 bands while a layer draws > 256 bars (same rule as the preview)
            # (timeline: over every preset of the sequence)
            num_bars=(512 if max([l.num_bars for l in layer_manager.layers]
                                 + [int(d.get("num_bars", 0)) for pd in
                                    (sequence[1].values() if sequence else ())
                                    for d in pd.layer_dicts], default=0)
                      > FFT_ANALYSIS_BARS else FFT_ANALYSIS_BARS),
            smoothing_decay=smoothing_decay,
            bass_split=bass_split,
            bass_split_hz=bass_split_hz,
            use_cqt=use_cqt,
            bins_per_octave=bins_per_octave,
        )
        # Layout for the presets of a timeline that don't carry their own.
        self._base_freq = self.fft.freq_layout()
        self.total_frames = int(np.ceil(len(audio.mono) / self.hop_size))

    def _build_ffmpeg_cmd(self, output_path: str) -> list[str]:
        return [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}",
            "-pix_fmt", "rgb24",
            "-r", str(self.fps),
            "-i", "-",
            "-i", str(self.audio.path),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "320k",
            "-shortest",
            output_path,
        ]

    def export(self) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = str(self.output_dir / f"{self.audio.path.stem}_{ts}.mp4")

        renderer = Renderer(self.width, self.height)
        if self.bg_image_path:
            renderer.load_background(self.bg_image_path)
        if self.center_image_path:
            renderer.load_center_image(self.center_image_path)

        self.fft.reset()

        player = seq_presets = montage = None
        cur_idx = cur_clip = None
        if self.sequence is not None:
            seq, seq_presets = self.sequence
            if isinstance(seq, Montage):
                montage = seq
            else:
                player = SequencePlayer(seq)
                player.start_at_beat(0)

        with subprocess.Popen(self._build_ffmpeg_cmd(out_path), stdin=subprocess.PIPE) as proc:
            for frame_idx in range(self.total_frames):
                samples = self.audio.get_frame_samples(frame_idx, self.hop_size, FFT_SIZE)
                bars, pulse = self.fft.process(samples)
                beat = CLOCK.beat_for_time(frame_idx / self.fps)

                if montage is not None:
                    ci = montage.clip_at(frame_idx / self.fps)
                    clip = montage.clips[ci] if ci is not None else None
                    if clip is not None and clip is not cur_clip:
                        cur_clip = clip
                        self._apply_preset(renderer, seq_presets[clip.preset])
                if player is not None:
                    pos = player.position(beat)
                    if pos is not None and pos.index != cur_idx:
                        cur_idx = pos.index
                        self._apply_preset(renderer,
                                           seq_presets[player.seq.blocks[cur_idx].preset])

                renderer.render_composition(
                    self.lm, bars, pulse, time=frame_idx / self.fps,
                    beat=beat)
                proc.stdin.write(renderer.read_frame())

                if self.progress_cb:
                    self.progress_cb(frame_idx + 1, self.total_frames)

            proc.stdin.close()
            proc.wait()

        renderer.release()
        return out_path

    def _apply_preset(self, renderer: Renderer, pd) -> None:
        for l in self.lm.layers:
            renderer.release_layer_state(l.id)
        self.lm.layers = pd.make_layers()
        self.lm.selected_id = self.lm.layers[0].id
        self.fft.set_freq_layout(pd.freq or self._base_freq)
        for k, v in pd.bg.items():
            setattr(self.lm.bg, k, v)
        if pd.bg_path != self.bg_image_path:
            self.bg_image_path = pd.bg_path
            if pd.bg_path:
                renderer.load_background(pd.bg_path)
            else:
                renderer.clear_background()
        if pd.center_path != self.center_image_path:
            self.center_image_path = pd.center_path
            if pd.center_path:
                renderer.load_center_image(pd.center_path)
            else:
                renderer.clear_center_image()
