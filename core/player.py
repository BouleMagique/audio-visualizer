"""Audio file player: one persistent output stream, no restarts.

The old preview called sd.play()/sd.stop() from two threads and copied the whole
rest of the track on every seek or volume change: seeking froze the UI on long
mixes, and a resume could leave the global stream silent. Here a single
sounddevice OutputStream is opened once per file; play/pause/seek/volume only
change a few fields read by the audio callback, so every action is instant.
"""
import threading
import time

import numpy as np
import sounddevice as sd


class AudioPlayer:
    def __init__(self, samples: np.ndarray, sr: int):
        data = samples if samples.ndim == 2 else samples[:, None]
        self._data = np.ascontiguousarray(data[:, :2], dtype=np.float32)
        self.sr = int(sr)
        self.length = len(self._data)
        self.volume = 1.0
        self.muted = False

        self._lock = threading.Lock()
        self._pos = 0             # next sample the callback will write
        self._playing = False
        self._ended = False
        self._cb_pos = 0          # sample at the start of the last written block
        self._cb_time = None      # perf_counter() when that block was written
        self._last_reported = 0.0
        self._stream: sd.OutputStream | None = None
        self._latency = 0.0
        self.xruns = 0            # output underflows (audio callback too late)

    # ── stream ───────────────────────────────────────────────────
    def _ensure_stream(self):
        if self._stream is not None:
            return
        # 80 ms of buffer ('high' gives only ~35 ms on PipeWire): the callback runs Python and needs
        # the GIL; with the default ~10 ms buffer, any longer stall of the GUI thread
        # (preset change, tempo analysis of a long set, a heavy frame) made the sound
        # choppy and crackly. The visuals stay in sync: position_samples() subtracts
        # the stream latency.
        stream = sd.OutputStream(samplerate=self.sr, channels=self._data.shape[1],
                                 dtype="float32", callback=self._callback,
                                 latency=0.08)
        stream.start()
        self._stream = stream
        self._latency = float(stream.latency or 0.0)

    def _callback(self, outdata, frames, time_info, status):
        if status.output_underflow:
            self.xruns += 1
        with self._lock:
            if not self._playing:
                outdata.fill(0)
                return
            pos = self._pos
            chunk = self._data[pos:pos + frames]
            n = len(chunk)
            gain = 0.0 if self.muted else self.volume
            outdata[:n] = chunk * gain
            if n < frames:
                outdata[n:] = 0
            self._cb_pos = pos
            self._cb_time = time.perf_counter()
            self._pos = pos + n
            if self._pos >= self.length:
                self._playing = False
                self._ended = True

    def close(self):
        with self._lock:
            self._playing = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    # ── transport ────────────────────────────────────────────────
    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def duration(self) -> float:
        return self.length / self.sr

    def play(self):
        """Raises if the audio device cannot be opened (PortAudio error)."""
        self._ensure_stream()
        with self._lock:
            if self._pos >= self.length:
                self._pos = 0
            self._cb_time = None
            self._ended = False
            self._playing = True

    def pause(self):
        heard = self.position_samples()
        with self._lock:
            if self._playing:
                # Resume from what was heard, not from what was already buffered.
                self._pos = int(heard)
                self._last_reported = heard
            self._playing = False
            self._cb_time = None

    def seek(self, seconds: float):
        s = int(min(max(seconds, 0.0), self.duration) * self.sr)
        with self._lock:
            self._pos = min(s, self.length)
            self._cb_time = None
            self._last_reported = float(self._pos)
            self._ended = False

    def consume_ended(self) -> bool:
        with self._lock:
            ended, self._ended = self._ended, False
            return ended

    # ── clock ────────────────────────────────────────────────────
    def position_samples(self) -> float:
        """Sample currently heard, interpolated between callbacks (smooth at 60 fps)."""
        with self._lock:
            if not self._playing or self._cb_time is None:
                return float(min(self._pos, self.length))
            p = self._cb_pos + (time.perf_counter() - self._cb_time) * self.sr
            p -= self._latency * self.sr
            p = min(p, self._pos)
            p = max(p, self._last_reported, 0.0)      # never runs backwards
            self._last_reported = p
            return p

    def position(self) -> float:
        return self.position_samples() / self.sr
