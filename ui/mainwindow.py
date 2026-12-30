import math
import copy
import time
import json
import dataclasses
import numpy as np
from pathlib import Path
from types import SimpleNamespace

import shiboken6

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QFileDialog, QComboBox,
    QProgressBar, QGroupBox, QFormLayout, QSizePolicy, QSpinBox, QCheckBox,
    QColorDialog, QListWidget, QDoubleSpinBox, QListWidgetItem, QAbstractItemView, QScrollArea, QSplitter,
    QTabWidget, QMessageBox, QAbstractSpinBox,
)
from PySide6.QtCore import Qt, QThread, Signal, QObject, QTimer, QEvent, QSettings, QStandardPaths
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QShortcut

from core.audio import AudioFile
from core.player import AudioPlayer
from core.tempo import analyze as analyze_tempo
from core.montage import Montage, Clip
from ui.montage import MontagePanel
from ui.transport import TransportBar
from core.beat_clock import CLOCK, LINK_AVAILABLE, QUANTUM, BPM_MIN, BPM_MAX
from core.preset import PresetData, load_preset
from core.undo import History
from core.sequence import Sequence, SequencePlayer, Block, fmt_beats
from ui.timeline import TimelineStrip
from core.fft import FFTProcessor
from core.live_input import LiveInput, list_sources, LIVE_SR
from core.layer import Layer, LayerManager, new_lfo, MAX_VISUAL_LAYERS, BG_ID, BLEND_ADDITIVE, BLEND_NORMAL
from render.images import IMAGE_FILTER, is_readable
from ui.lfo_popup import LfoButton, LfoPopup
from ui.preview import PreviewWidget
from ui.output_window import OutputWindow
from config.beat_modes import BEAT_MODES, COMMON as BEAT_COMMON, SOURCES, SPEEDS, params as beat_params
from config.defaults import (
    NUM_BARS, MAX_BAR_HEIGHT, SMOOTHING_DECAY, PULSE_INTENSITY,
    SENSITIVITY, FPS, RESOLUTIONS, FORMATS, export_size, FFT_SIZE, PALETTES, VIZ_TYPES,
    VIZ_TYPES_VISIBLE, DEFAULT_VIZ_TYPE,
    FREQ_BASS_SPLIT, FREQ_BASS_SPLIT_HZ, CQT_BINS_PER_OCTAVE,
    HALO_SINE_R_BASE, HALO_SINE_AMPLITUDE, HALO_SINE_N_POINTS,
    HALO_SINE_GLOW_LAYERS, HALO_SINE_SMOOTHING_DECAY, HALO_SINE_FILL_OPACITY,
    HALO_SINE_SPLINE_GAP, HALO_SINE_PIXEL_SIZE,
    PEAK_CUT_DB, PEAK_MAX, PEAK_WIDTH, PEAK_RELEASE, PEAK_FREQ_MIN, PEAK_FREQ_MAX, PEAK_MIRROR,
    PEAK_GLIDE, PEAK_TILT, PEAK_HOLD, PEAK_MERGE,
    TUNNEL_SIDES, TUNNEL_RINGS, TUNNEL_SPEED, TUNNEL_KICK_ZOOM, TUNNEL_CHROMA,
    TUNNEL_KICK_SENSITIVITY, TUNNEL_BASS_SPEED, TUNNEL_KICK_MODE,
    TUNNEL_KICK_FREQ_LO, TUNNEL_KICK_FREQ_HI,
    TUNNEL_KICK_THRESHOLD, TUNNEL_KICK_COOLDOWN,
    NUKE_KICK_THRESHOLD, NUKE_SPEED, NUKE_LIFE, NUKE_WIDTH, NUKE_FLASH, NUKE_BG,
    VOID_SPEED, VOID_PULL, VOID_RAYS, VOID_ARMS,
    SYMMETRY, POLAR, POLAR_REPS, POLAR_LOG, POLAR_KICK, POLAR_ROT, BAND_GAIN_LOW, BAND_GAIN_MID, BAND_GAIN_HIGH, HUE,
    BAND_LO_HZ, BAND_HI_HZ, CORE_MIX, CORE_GLOW, CORE_CUSTOM, VIEW_ZOOM,
    FIT_LABELS, FIT_COVER, DELAY_LABELS,
    PSY_SPEED, PSY_SAT,
    MYC_GROWTH, MYC_DENSITY, MYC_WARP, MYC_BRANCH, MYC_SPORE,
    JUL_ZOOM, JUL_BREATHE, JUL_GLOW, JUL_ROTATE, JUL_MORPH, JUL_INVERT,
    EYE_PUPIL, EYE_IRIS, EYE_CRYPTS, EYE_UNDUL, EYE_WARP, EYE_SLIT,
    EYE_SCAN_SPEED, EYE_SCAN_AMP, EYE_DILATE, EYE_BLINK,
    SWP_SCALE, SWP_MUTATE, SWP_TURING, SWP_GLOW, SWP_FLOW,
    BG_PULSE_INTENSITY, FLASH_INTENSITY,
)

FFT_ANALYSIS_BARS = 256   # global analysis resolution; layers resample from this
FFT_ANALYSIS_BARS_MAX = 512   # raised to this only while a layer asks for > 256 bars
# Live analysis windows: shorter = snappier but coarser bass. Delay ≈ half the window.
LIVE_FFT_SIZES = {"Réactif · 1024": 1024, "Équilibré · 2048": 2048, "Précis · 4096": 4096}

_RADIAL_MODES     = {0, 4, 5, 6, 7, 16}
_ROTATION_MODES   = {0, 4, 5, 6, 7, 9, 16} | set(BEAT_MODES)
_BAR_MODES        = {0, 1, 2, 4, 5, 7}
_HEIGHT_MODES     = {0, 1, 2, 4, 5, 7}
_HALO_MODES       = {4, 5, 6, 7, 8, 16}
_HALO_SINE_MODES  = {6, 9, 16}
_PEAK_MODES       = {16}
_TUNNEL_MODES     = {8}
_MIRROR_MODES     = {0, 4}
_NUKE_MODES       = {10}
_VOID_MODES       = {11}
_PSY_MODES        = {12, 13, 14, 15}   # shared "psy global" controls
_BAND_MODES       = {8, 10, 11, 12, 13, 14, 15}   # modes reading u_bass/mid/high
_MYC_MODES        = {12}
_JUL_MODES        = {13}
_EYE_MODES        = {14}
_SWP_MODES        = {15}

_AMP_LABELS  = ["Silence", "Faible", "Moyen", "Fort", "Saturation"]
_FREQ_LABELS = ["Grave", "Basse", "Médium", "Présence", "Aigu"]
_PAL_DEFAULT = "Défaut"
_PERSO_AMP   = "Perso. Amplitude"
_PERSO_FREQ  = "Perso. Fréquence"


class ExportWorker(QObject):
    progress = Signal(int, int)
    finished = Signal(str)
    error    = Signal(str)

    def __init__(self, audio, layer_manager, output_dir, resolution, fps,
                 smoothing_decay, bass_split, bass_split_hz,
                 use_cqt, bins_per_octave,
                 bg_image_path, center_image_path, sequence=None, aspect=None):
        super().__init__()
        self._audio = audio
        self._lm = layer_manager
        self._kwargs = dict(
            output_dir=output_dir, resolution=resolution, fps=fps,
            smoothing_decay=smoothing_decay,
            bass_split=bass_split, bass_split_hz=bass_split_hz,
            use_cqt=use_cqt, bins_per_octave=bins_per_octave,
            bg_image_path=bg_image_path, center_image_path=center_image_path,
            sequence=sequence, aspect=aspect,
        )

    def run(self):
        try:
            from export.ffmpeg_export import FFmpegExporter
            exporter = FFmpegExporter(
                audio=self._audio,
                layer_manager=self._lm,
                progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
                **self._kwargs,
            )
            out = exporter.export()
            self.finished.emit(out)
        except Exception as e:
            self.error.emit(str(e))


_THREAD_STOP_TIMEOUT_MS = 2000


class TempoAnalysisThread(QThread):
    """Tempo map of a freshly loaded file, off the GUI thread (a few s per hour)."""
    done = Signal(object, object)           # (token, TempoMap | None)

    def __init__(self, token, mono: np.ndarray, sr: int):
        super().__init__()
        self._token, self._mono, self._sr = token, mono, sr

    def run(self):
        try:
            result = analyze_tempo(self._mono, self._sr)
        except Exception:
            result = None
        self.done.emit(self._token, result)


class VisualThread(QThread):
    """Feeds the preview from the player's clock; never touches the audio stream.

    Runs for as long as a file is loaded. While paused it idles, and renders a single
    frame after a seek so the picture follows the playhead.
    """
    frame_ready      = Signal(object, float)
    position_changed = Signal(float)            # seconds
    ended            = Signal()

    def __init__(self, audio: AudioFile, player: AudioPlayer, fft: FFTProcessor, fps: int):
        super().__init__()
        self._audio   = audio
        self._player  = player
        self._fft     = fft
        self._fps     = fps
        self._running = False
        self._refresh = True

    def update_fft(self, fft: FFTProcessor):
        self._fft = fft

    def set_fps(self, fps: int):
        self._fps = max(1, fps)

    def request_refresh(self):
        self._refresh = True

    def _chunk(self, start: int) -> np.ndarray:
        mono  = self._audio.mono
        chunk = mono[start:start + FFT_SIZE]
        if len(chunk) < FFT_SIZE:
            chunk = np.pad(chunk, (0, FFT_SIZE - len(chunk)))
        return chunk.astype(np.float32, copy=False)

    def run(self):
        self._running = True
        last_pos_emit = 0.0
        while self._running:
            t0 = time.perf_counter()
            if self._player.consume_ended():
                self.ended.emit()
            playing = self._player.playing
            if playing or self._refresh:
                self._refresh = False
                pos = self._player.position_samples()
                bars, pulse = self._fft.process(self._chunk(int(pos)))
                self.frame_ready.emit(bars, pulse)
                if not playing or t0 - last_pos_emit >= 0.05:   # ~20 Hz is plenty for the UI
                    self.position_changed.emit(pos / self._audio.sr)
                    last_pos_emit = t0
            period = 1.0 / self._fps if playing else 0.03
            delay  = period - (time.perf_counter() - t0)
            self.msleep(max(1, int(delay * 1000)))

    def stop(self):
        self._running = False


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Audio Visualizer")
        self.resize(1500, 880)

        self._audio: AudioFile | None = None
        self._fft:   FFTProcessor | None = None
        self._player: AudioPlayer | None = None
        self._tempo_threads: list[TempoAnalysisThread] = []
        self._montage = Montage()
        self._montage_current: Clip | None = None
        self._montage_dirty = False
        self._montage_ticks = 0
        self._vis_thread: VisualThread | None = None
        self._live: LiveInput | None = None
        self._live_last = None                  # last (bars, pulse), shared by both views
        self._output: OutputWindow | None = None
        self._output_timer = QTimer(self)
        self._output_timer.timeout.connect(self._update_output_status)
        self._live_fft: FFTProcessor | None = None
        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self._update_live_status)
        self._export_thread:   QThread | None = None
        # Bar ↔ frequency layout set by hand; presets without their own go back to it.
        self._user_freq: dict | None = None
        self._bg_image_path:     str | None = None
        self._center_image_path: str | None = None
        self._volume: float    = 1.0
        self._muted: bool      = False
        self._loading: bool    = False    # guards UI→layer writes during load

        self._lm = LayerManager()
        self._lm.add_layer(mode=DEFAULT_VIZ_TYPE)

        # Editing buffers for the custom palettes of the selected layer
        _default = [list(c) for c in list(PALETTES.values())[0]]
        self._custom_palette_amp  = [list(c) for c in _default]
        self._custom_palette_freq = [list(c) for c in _default]

        # Preset timeline (sequence of presets changed on the beat clock)
        self._seq = Sequence()
        self._seq_player = SequencePlayer(self._seq)
        self._seq_cache: dict[str, PresetData] = {}
        self._seq_current: int | None = None
        self._seq_path: str | None = None
        self._last_seq_blocks: list[Block] = []
        self._seq_last_pos = None

        self._build_ui()
        self._refresh_live_sources()
        self._refresh_screens()
        self._preview.set_layer_manager(self._lm)
        self._refresh_layer_list()
        self._load_layer_into_ui(self._lm.selected())

        self._lfo_popup: LfoPopup | None = None
        self._history = History(self._snapshot())
        self._undo_timer = QTimer(self)
        self._undo_timer.timeout.connect(self._undo_poll)
        self._undo_timer.start(300)
        self._add_undo_shortcuts(self)
        self._refresh_undo_buttons()

    # ── Undo / redo ──────────────────────────────────────────────
    def _snapshot(self) -> SimpleNamespace:
        """Everything a preset holds + selection. `key` leaves out what is not an edit:
        the selection, and the values the LFOs write into their fields every frame."""
        def fields_of(o):
            return {k: copy.deepcopy(v) if isinstance(v, (list, dict)) else v
                    for k, v in vars(o).items()}

        def edited(d):
            driven = {k for k, spec in d["lfo"].items() if spec["on"]}
            return {k: v for k, v in d.items() if k not in driven}
        layers = [fields_of(l) for l in self._lm.layers]
        bg = fields_of(self._lm.bg)
        rest = (self._center_image_path, self._freq_layout(), self._user_freq,
                self._sl(self._row_smooth).value())
        return SimpleNamespace(layers=layers, bg=bg, rest=rest, selected=self._lm.selected_id,
                               key=([edited(d) for d in layers], edited(bg), rest))

    def _undo_poll(self):
        busy = QGuiApplication.mouseButtons() != Qt.NoButton
        self._history.poll(self._snapshot(), busy)
        self._refresh_undo_buttons()

    def _refresh_undo_buttons(self):
        self._btn_undo.setEnabled(self._history.can_undo)
        self._btn_redo.setEnabled(self._history.can_redo)

    def _add_undo_shortcuts(self, w: QWidget):
        for sb in w.findChildren(QAbstractSpinBox):
            sb.installEventFilter(self)
        for keys, back in (("Ctrl+Z", True), ("Ctrl+Shift+Z", False), ("Ctrl+Y", False)):
            QShortcut(QKeySequence(keys), w, activated=lambda b=back: self._undo_step(b))

    def _undo_step(self, back: bool):
        self._history.commit(self._snapshot())      # an edit made just now counts too
        state = self._history.step(back)
        if state is not None:
            self._restore(state)
            self._history.rebase(self._snapshot())
            self._status.setText("Annulé" if back else "Rétabli")
        self._refresh_undo_buttons()

    def _restore(self, st: SimpleNamespace):
        pop = self._lfo_popup                       # it edits an LFO about to be replaced
        if pop is not None and shiboken6.isValid(pop):
            pop.close()
        self._lfo_popup = None
        # Same Layer objects when they still exist: their animation goes on undisturbed.
        old = {l.id: l for l in self._lm.layers}
        layers = []
        for d in st.layers:
            d = copy.deepcopy(d)
            layer = old.pop(d["id"], None)
            if layer is None:
                layer = Layer(**d)
            else:
                for k, v in d.items():
                    setattr(layer, k, v)
            layers.append(layer)
        for lid in old:
            self._each_view(lambda v, lid=lid: v.release_layer_state(lid))
        self._lm.layers = layers
        self._lm.selected_id = st.selected
        center, freq, user_freq, smooth = copy.deepcopy(st.rest)
        for k, v in copy.deepcopy(st.bg).items():
            if k != "image_path":
                setattr(self._lm.bg, k, v)
        self._show_images(st.bg["image_path"], center)
        self._show_selected_panels()
        self._load_bg_into_ui()
        self._refresh_layer_list()
        self._load_layer_into_ui(self._lm.selected())
        self._sl(self._row_smooth).setValue(smooth)
        freq_changed = self._show_freq_layout(freq)
        self._user_freq = user_freq
        self._refresh_fft(freq_changed)

    # ── UI builders ──────────────────────────────────────────────
    def _make_slider_row(self, layout: QFormLayout, label: str,
                         lo: int, hi: int, val: int, callback=None,
                         auto: bool = False) -> tuple:
        container = QWidget()
        h = QHBoxLayout(container)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)

        sl = QSlider(Qt.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(val)
        sl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        sb = QSpinBox()
        sb.setRange(lo, hi)
        sb.setValue(val)
        sb.setButtonSymbols(QSpinBox.NoButtons)
        sb.setFixedWidth(58)

        sl.valueChanged.connect(sb.setValue)
        sb.valueChanged.connect(sl.setValue)
        if callback:
            sl.valueChanged.connect(callback)

        h.addWidget(sl)
        h.addWidget(sb)

        # LFO button (`~`): opens this slider's own LFO settings.
        if auto:
            ab = LfoButton()
            h.addWidget(ab)
            entry = {"sl": sl, "sb": sb, "btn": ab, "label": label,
                     "field": None, "flo": 0.0, "fhi": 1.0, "bg": False}
            self._auto_rows.append(entry)
            ab.open_requested.connect(lambda e=entry: self._open_lfo(e))
            ab.toggle_requested.connect(lambda e=entry: self._toggle_lfo(e))

        lbl = QLabel(label)
        layout.addRow(lbl, container)
        return sl, lbl, container

    # ── LFO (one per slider) ─────────────────────────────────────
    def _lfo_target(self, e: dict):
        """What the slider edits: the background, or the selected layer."""
        return self._lm.bg if e["bg"] else self._lm.selected()

    def _lfo_on(self, e: dict, layer) -> bool:
        return bool(layer.lfo.get(e["field"], {}).get("on"))

    def _refresh_lfo_row(self, e: dict, layer):
        """Green `~` and locked slider while the LFO drives the field."""
        on = self._lfo_on(e, layer)
        e["btn"].set_active(on)
        e["sl"].setEnabled(not on)
        e["sb"].setEnabled(not on)

    def _set_lfo(self, e: dict, on: bool):
        layer = self._lfo_target(e)
        if layer is None or e["field"] is None:
            return
        # Settings survive switching off: the spec lives on the LAYER, in field units,
        # and the renderer evaluates it every frame — preview AND export.
        spec = layer.lfo.setdefault(e["field"], new_lfo(e["flo"], e["fhi"]))
        spec["on"] = on
        self._refresh_lfo_row(e, layer)
        if not on:
            # back to the slider's own value
            self._on_bg_changed() if e["bg"] else self._on_params_changed()

    def _toggle_lfo(self, e: dict):
        layer = self._lfo_target(e)
        if layer is not None:
            self._set_lfo(e, not self._lfo_on(e, layer))

    def _open_lfo(self, e: dict):
        """Click on `~`: switch the LFO on if it was never set, and show its settings."""
        layer = self._lfo_target(e)
        if layer is None or e["field"] is None:
            return
        if e["field"] not in layer.lfo:
            self._set_lfo(e, True)
        pop = LfoPopup(self)
        pop.setAttribute(Qt.WA_DeleteOnClose)
        pop.load(e["label"].split(" (")[0], layer.lfo[e["field"]], self._lfo_on(e, layer),
                 (e["sl"].minimum(), e["sl"].maximum()), (e["flo"], e["fhi"]))
        pop.toggled.connect(lambda on: self._set_lfo(e, on))
        pop.apply_to_all.connect(lambda: self._lfo_apply_to_all(e))
        self._add_undo_shortcuts(pop)       # a popup keeps the keyboard to itself
        self._lfo_popup = pop
        pop.show_beside(e["btn"])

    def _lfo_apply_to_all(self, e: dict):
        layer = self._lfo_target(e)
        src = layer.lfo.get(e["field"]) if layer is not None else None
        if src is None:
            return
        for s in layer.lfo.values():
            if s["on"]:
                s.update({k: src[k] for k in ("shape", "speed", "pause", "sync", "beats")})

    def _fit_panel_width(self):
        sc = self._panel_scroll
        need = (sc.widget().minimumSizeHint().width()
                + sc.verticalScrollBar().sizeHint().width()
                + 2 * sc.frameWidth())
        need = max(need, 300)
        if need > sc.minimumWidth() or need < sc.minimumWidth() - 1:
            sc.setMinimumWidth(need)

    @staticmethod
    def _compact_panel(panel: QWidget):
        """Let the left panel shrink without clipping: a form row whose label
        doesn't fit beside its slider drops the slider onto the next line, and
        combo boxes stop sizing themselves to their longest entry (long device
        names in "Source live" used to force the whole panel wider)."""
        for form in panel.findChildren(QFormLayout):
            form.setRowWrapPolicy(QFormLayout.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        for combo in panel.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.setSizePolicy(QSizePolicy.Expanding, combo.sizePolicy().verticalPolicy())
            for i in range(combo.count()):
                if not combo.itemData(i, Qt.ToolTipRole):
                    combo.setItemData(i, combo.itemText(i), Qt.ToolTipRole)
        for sl in panel.findChildren(QSlider):
            sl.setMinimumWidth(60)

    def eventFilter(self, obj, ev):
        sc = getattr(self, "_panel_scroll", None)
        if sc is not None and obj is sc.widget() and ev.type() == QEvent.LayoutRequest:
            self._fit_panel_width()
        # Number fields would keep Ctrl+Z / Ctrl+Y for their own text.
        if ev.type() == QEvent.ShortcutOverride and isinstance(obj, QAbstractSpinBox) \
                and (ev.matches(QKeySequence.Undo) or ev.matches(QKeySequence.Redo)
                     or (ev.modifiers() == Qt.ControlModifier and ev.key() == Qt.Key_Y)):
            ev.ignore()
            return True
        return super().eventFilter(obj, ev)

    def _set_row_visible(self, row: tuple, visible: bool):
        row[1].setVisible(visible)
        row[2].setVisible(visible)

    def _build_ui(self):
        self._auto_rows: list[dict] = []   # auto-LFO registry (populated by _make_slider_row)
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Splitter: the control panel can be widened by dragging its right edge.
        self._splitter = QSplitter(Qt.Horizontal)
        self._splitter.setChildrenCollapsible(False)
        root.addWidget(self._splitter)
        self._splitter.addWidget(scroll)

        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setAlignment(Qt.AlignTop)
        scroll.setWidget(panel)
        # Keep the panel at least as wide as its content (horizontal scroll is off,
        # so anything narrower clips the sliders/labels). Re-evaluated whenever the
        # layout changes (mode-dependent rows shown/hidden, font changes).
        self._panel_scroll = scroll
        panel.installEventFilter(self)

        # ── Audio ──
        ag = QGroupBox("Audio")
        al = QVBoxLayout(ag)
        self._file_label = QLabel("Aucun fichier")
        self._file_label.setWordWrap(True)
        btn_open = QPushButton("Ouvrir fichier audio…")
        btn_open.clicked.connect(self._open_file)
        al.addWidget(self._file_label)
        al.addWidget(btn_open)

        # Live input: analyse what the machine plays (or any input) instead of a file
        src_row = QHBoxLayout()
        self._combo_live_src = QComboBox()
        self._combo_live_src.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._combo_live_src.currentIndexChanged.connect(self._on_live_settings_changed)
        btn_refresh = QPushButton("⟳")
        btn_refresh.setFixedWidth(32)
        btn_refresh.setToolTip("Rafraîchir les sources")
        btn_refresh.clicked.connect(self._refresh_live_sources)
        src_row.addWidget(self._combo_live_src, 1)
        src_row.addWidget(btn_refresh)
        al.addLayout(src_row)
        self._combo_live_fft = QComboBox()
        self._combo_live_fft.addItems(list(LIVE_FFT_SIZES))
        self._combo_live_fft.setCurrentText("Équilibré · 2048")
        self._combo_live_fft.setToolTip("Fenêtre d'analyse : réactif = moins de retard, "
                                        "précis = basses plus détaillées")
        self._combo_live_fft.currentIndexChanged.connect(self._on_live_settings_changed)
        al.addWidget(self._combo_live_fft)
        self._btn_live = QPushButton("● Live")
        self._btn_live.setCheckable(True)
        self._btn_live.toggled.connect(self._toggle_live)
        al.addWidget(self._btn_live)
        self._live_meter = QProgressBar()
        self._live_meter.setRange(0, 60)
        self._live_meter.setTextVisible(False)
        self._live_meter.setFixedHeight(6)
        self._live_meter.setVisible(False)
        al.addWidget(self._live_meter)
        pl.addWidget(ag)

        # ── Tempo (beat clock : BPM manuel / tap, ou Ableton Link — optionnel) ──
        tg_ = QGroupBox("Tempo")
        tl = QVBoxLayout(tg_)
        bpm_row = QHBoxLayout()
        self._spin_bpm = QDoubleSpinBox()
        self._spin_bpm.setRange(BPM_MIN, BPM_MAX)
        self._spin_bpm.setDecimals(1)
        self._spin_bpm.setSuffix(" BPM")
        self._spin_bpm.setValue(CLOCK.manual_bpm)
        self._spin_bpm.setToolTip("Tempo manuel (utilisé sans fichier suivi, quand Link\n"
                                  "est coupé ou seul ; export MP4 sans tempo de fichier)")
        self._spin_bpm.valueChanged.connect(CLOCK.set_bpm)
        btn_tap = QPushButton("Tap")
        btn_tap.setToolTip("Taper sur les temps pour régler le BPM")
        btn_tap.clicked.connect(self._on_tap)
        btn_one = QPushButton("1")
        btn_one.setFixedWidth(32)
        btn_one.setToolTip("Recaler : maintenant = temps 1 de la mesure (horloge interne)")
        btn_one.clicked.connect(CLOCK.resync)
        bpm_row.addWidget(self._spin_bpm, 1)
        bpm_row.addWidget(btn_tap)
        bpm_row.addWidget(btn_one)
        tl.addLayout(bpm_row)
        self._chk_link = QCheckBox("Ableton Link")
        if LINK_AVAILABLE:
            self._chk_link.setToolTip("Suivre le tempo et la mesure de Traktor / HeavyM\n"
                                      "sur le réseau local (l'AV ne fait qu'écouter)")
        else:
            self._chk_link.setEnabled(False)
            self._chk_link.setToolTip("Link indisponible (paquet LinkPython-extern absent)")
        self._chk_link.toggled.connect(self._on_link_toggled)
        tl.addWidget(self._chk_link)
        self._chk_file_tempo = QCheckBox("Suivre le tempo du fichier")
        self._chk_file_tempo.setChecked(True)
        self._chk_file_tempo.setEnabled(False)
        self._chk_file_tempo.setToolTip(
            "BPM détecté au chargement du son, par sections (suit les changements\n"
            "de tempo d'un mix). Les temps suivent la lecture : pause, déplacement…\n"
            "« 1 » recale le début de mesure sur le temps le plus proche.\n"
            "Utilisé aussi pour l'export.")
        self._chk_file_tempo.toggled.connect(self._on_file_tempo_toggled)
        tl.addWidget(self._chk_file_tempo)
        self._lbl_tempo = QLabel("")
        tl.addWidget(self._lbl_tempo)
        pl.addWidget(tg_)
        self._tempo_timer = QTimer(self)
        self._tempo_timer.timeout.connect(self._update_tempo_status)
        self._tempo_timer.start(50)

        # ── Output (projector) ──
        og = QGroupBox("Sortie")
        ol = QVBoxLayout(og)
        scr_row = QHBoxLayout()
        self._combo_screen = QComboBox()
        self._combo_screen.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        btn_scr = QPushButton("⟳")
        btn_scr.setFixedWidth(32)
        btn_scr.setToolTip("Rafraîchir les écrans")
        btn_scr.clicked.connect(self._refresh_screens)
        scr_row.addWidget(self._combo_screen, 1)
        scr_row.addWidget(btn_scr)
        ol.addLayout(scr_row)
        self._combo_format = QComboBox()
        self._combo_format.addItems(FORMATS)
        self._combo_format.setToolTip(
            "Format de l'image : preview, fenêtre de sortie et export MP4.\n"
            "Auto : remplit la fenêtre ou l'écran (export en 16:9).\n"
            "Format imposé sur un écran différent : bandes noires.")
        saved_fmt = QSettings().value("output/format", "")
        if saved_fmt in FORMATS:
            self._combo_format.setCurrentText(saved_fmt)
        self._combo_format.currentTextChanged.connect(self._on_format_changed)
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Format"))
        fmt_row.addWidget(self._combo_format, 1)
        ol.addLayout(fmt_row)
        self._chk_out_full = QCheckBox("Plein écran")
        self._chk_out_full.setChecked(True)
        ol.addWidget(self._chk_out_full)
        self._chk_out_pause_preview = QCheckBox("Pause preview en sortie")
        self._chk_out_pause_preview.setToolTip("Couper la preview pendant la sortie (économise le GPU)")
        self._chk_out_pause_preview.setChecked(True)
        self._chk_out_pause_preview.toggled.connect(
            lambda on: self._preview.set_paused(on and self._output is not None))
        ol.addWidget(self._chk_out_pause_preview)
        self._combo_preview_fps = QComboBox()
        self._combo_preview_fps.addItems(["60 i/s", "120 i/s", "144 i/s"])
        self._combo_preview_fps.setToolTip(
            "Cadence visée par la preview (et par l'analyse du son en lecture).\n"
            "La fenêtre de sortie, elle, suit toujours la fréquence de l'écran (vsync) :\n"
            "120 i/s demande un écran 120 Hz — un projecteur 60 Hz plafonne à 60.")
        saved = QSettings().value("perf/preview_fps", "60 i/s")
        if saved in ("60 i/s", "120 i/s", "144 i/s"):
            self._combo_preview_fps.setCurrentText(saved)
        self._combo_preview_fps.currentTextChanged.connect(self._on_preview_fps_changed)
        fps_row = QHBoxLayout()
        fps_row.addWidget(QLabel("Preview"))
        fps_row.addWidget(self._combo_preview_fps, 1)
        ol.addLayout(fps_row)
        self._btn_output = QPushButton("⧉ Ouvrir la sortie")
        self._btn_output.setCheckable(True)
        self._btn_output.toggled.connect(self._toggle_output)
        ol.addWidget(self._btn_output)
        self._out_status = QLabel("Échap : fermer · F / double-clic : plein écran")
        self._out_status.setWordWrap(True)
        ol.addWidget(self._out_status)
        pl.addWidget(og)

        # ── Layers ──
        lg = QGroupBox("Calques")
        lgl = QVBoxLayout(lg)
        self._layer_list = QListWidget()
        self._layer_list.setDragDropMode(QAbstractItemView.InternalMove)
        self._layer_list.setMaximumHeight(150)
        self._layer_list.currentRowChanged.connect(self._on_layer_selected)
        self._layer_list.model().rowsMoved.connect(self._on_layers_reordered)
        lgl.addWidget(self._layer_list)

        lbtns = QHBoxLayout()
        btn_add = QPushButton("＋")
        btn_add.clicked.connect(self._add_layer)
        btn_del = QPushButton("🗑")
        btn_del.clicked.connect(self._remove_selected_layer)
        self._btn_layer_vis = QPushButton("👁")
        self._btn_layer_vis.clicked.connect(self._toggle_selected_visible)
        self._btn_layer_solo = QPushButton("S")
        self._btn_layer_solo.clicked.connect(self._toggle_selected_solo)
        self._btn_layer_mute = QPushButton("🔇")
        self._btn_layer_mute.setToolTip("Mute : le calque tourne mais n'entend plus la musique")
        self._btn_layer_mute.clicked.connect(self._toggle_selected_muted)
        for b in (btn_add, btn_del, self._btn_layer_vis, self._btn_layer_solo,
                  self._btn_layer_mute):
            b.setFixedWidth(44)
            lbtns.addWidget(b)
        lbtns.addStretch()
        lgl.addLayout(lbtns)
        pl.addWidget(lg)

        # ── Preset (sauver / charger tous les calques en JSON) ──
        prg = QGroupBox("Preset")
        prow = QHBoxLayout(prg)
        btn_preset_save = QPushButton("Sauver…")
        btn_preset_save.clicked.connect(self._save_preset)
        btn_preset_load = QPushButton("Charger…")
        btn_preset_load.clicked.connect(self._load_preset)
        prow.addWidget(btn_preset_save)
        prow.addWidget(btn_preset_load)
        self._btn_undo, self._btn_redo = QPushButton("↶"), QPushButton("↷")
        for b, tip, back in ((self._btn_undo, "Annuler (Ctrl+Z)", True),
                             (self._btn_redo, "Rétablir (Ctrl+Maj+Z ou Ctrl+Y)", False)):
            b.setFixedWidth(34)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, b=back: self._undo_step(b))
            prow.addWidget(b)
        pl.addWidget(prg)

        # ── Transform du calque ──
        tg = QGroupBox("Calque — transform")
        tf = QFormLayout(tg)
        self._row_pos_x = self._make_slider_row(
            tf, "Position X (×0.01)", -200, 200, 0, self._on_params_changed, auto=True)
        self._row_pos_y = self._make_slider_row(
            tf, "Position Y (×0.01)", -200, 200, 0, self._on_params_changed, auto=True)
        self._row_scale = self._make_slider_row(
            tf, "Échelle (×0.01)", 10, 200, 100, self._on_params_changed, auto=True)
        self._row_opacity = self._make_slider_row(
            tf, "Opacité (×0.01)", 0, 100, 100, self._on_params_changed, auto=True)
        self._combo_blend = QComboBox()
        self._combo_blend.addItems(["Additif", "Normal"])
        self._combo_blend.currentIndexChanged.connect(self._on_params_changed)
        tf.addRow("Fusion", self._combo_blend)
        self._chk_transparent = QCheckBox("Transparent")
        self._chk_transparent.setToolTip("On voit le fond / les calques dessous")
        self._chk_transparent.setToolTip(
            "En fusion Normale : le noir du calque devient transparent.\n"
            "Halo Sine / Halo Peaks : seule la forme est opaque (silhouettes sombres possibles).\n"
            "Décoché = calque opaque (ancien comportement).")
        self._chk_transparent.setChecked(True)
        self._chk_transparent.stateChanged.connect(self._on_params_changed)
        tf.addRow("", self._chk_transparent)
        pl.addWidget(tg)

        # ── Image de fond (BG layer) ──
        bg_g = QGroupBox("Calque de fond")
        bg_l = QVBoxLayout(bg_g)
        self._bg_label = QLabel("Aucune image")
        self._bg_label.setWordWrap(True)
        bg_row = QHBoxLayout()
        btn_bg = QPushButton("Choisir…")
        btn_bg.clicked.connect(self._open_bg_image)
        self._btn_bg_clear = QPushButton("Effacer")
        self._btn_bg_clear.setEnabled(False)
        self._btn_bg_clear.clicked.connect(self._clear_bg_image)
        bg_row.addWidget(btn_bg)
        bg_row.addWidget(self._btn_bg_clear)
        bg_l.addWidget(self._bg_label)
        bg_l.addLayout(bg_row)
        bg_form = QFormLayout()
        self._combo_bg_fit = QComboBox()
        self._combo_bg_fit.addItems(FIT_LABELS)
        self._combo_bg_fit.currentIndexChanged.connect(self._on_bg_changed)
        bg_form.addRow("Cadrage", self._combo_bg_fit)
        self._row_bg_x = self._make_slider_row(
            bg_form, "Position X (×0.01)", -200, 200, 0, self._on_bg_changed, auto=True)
        self._row_bg_y = self._make_slider_row(
            bg_form, "Position Y (×0.01)", -200, 200, 0, self._on_bg_changed, auto=True)
        self._row_bg_scale = self._make_slider_row(
            bg_form, "Zoom (×0.01)", 10, 400, 100, self._on_bg_changed, auto=True)
        self._row_bg_opacity = self._make_slider_row(
            bg_form, "Opacité (×0.01)", 0, 100, 100, self._on_bg_changed, auto=True)
        self._row_bg_hue = self._make_slider_row(
            bg_form, "Teinte (×0.01)", 0, 100, 0, self._on_bg_changed, auto=True)
        self._chk_bg_zoom = QCheckBox("Zoom réactif bass")
        self._chk_bg_zoom.stateChanged.connect(self._on_bg_changed)
        bg_form.addRow("", self._chk_bg_zoom)
        self._row_bg_zoom_int = self._make_slider_row(
            bg_form, "Intensité (×0.01)", 1, 100, int(BG_PULSE_INTENSITY * 100),
            self._on_bg_changed)
        bg_l.addLayout(bg_form)
        btn_bg_reset = QPushButton("Réinitialiser le cadrage")
        btn_bg_reset.clicked.connect(self._reset_bg_framing)
        bg_l.addWidget(btn_bg_reset)
        self._bg_group = bg_g
        pl.addWidget(bg_g)

        # ── Image centre (Halo) ──
        self._center_group = QGroupBox("Image centre (Halo)")
        cg_l = QVBoxLayout(self._center_group)
        self._center_label = QLabel("Aucune image")
        self._center_label.setWordWrap(True)
        cg_row = QHBoxLayout()
        btn_ctr = QPushButton("Choisir…")
        btn_ctr.clicked.connect(self._open_center_image)
        self._btn_ctr_clear = QPushButton("Effacer")
        self._btn_ctr_clear.setEnabled(False)
        self._btn_ctr_clear.clicked.connect(self._clear_center_image)
        cg_row.addWidget(btn_ctr)
        cg_row.addWidget(self._btn_ctr_clear)
        cg_l.addWidget(self._center_label)
        cg_l.addLayout(cg_row)
        cg_form = QFormLayout()
        self._combo_ctr_fit = QComboBox()
        self._combo_ctr_fit.addItems(FIT_LABELS)
        self._combo_ctr_fit.currentIndexChanged.connect(self._on_params_changed)
        cg_form.addRow("Cadrage", self._combo_ctr_fit)
        self._row_ctr_x = self._make_slider_row(
            cg_form, "Position X (×0.01)", -200, 200, 0, self._on_params_changed, auto=True)
        self._row_ctr_y = self._make_slider_row(
            cg_form, "Position Y (×0.01)", -200, 200, 0, self._on_params_changed, auto=True)
        self._row_ctr_zoom = self._make_slider_row(
            cg_form, "Zoom (×0.01)", 10, 400, 100, self._on_params_changed, auto=True)
        cg_l.addLayout(cg_form)
        btn_ctr_reset = QPushButton("Réinitialiser le cadrage")
        btn_ctr_reset.clicked.connect(self._reset_center_framing)
        cg_l.addWidget(btn_ctr_reset)
        pl.addWidget(self._center_group)

        # ── Visuel ──
        vg = QGroupBox("Visuel")
        vl = QFormLayout(vg)
        self._combo_viz = QComboBox()
        for name in VIZ_TYPES_VISIBLE:
            self._combo_viz.addItem(name)
        self._combo_viz.currentIndexChanged.connect(self._on_viz_changed)
        vl.addRow("Type", self._combo_viz)
        self._combo_palette = QComboBox()
        # Built-in colour presets were removed in favour of the global Teinte knob; a
        # single fixed "Défaut" palette remains alongside the two editable ones.
        self._combo_palette.addItem(_PAL_DEFAULT)
        self._combo_palette.addItem(_PERSO_AMP)
        self._combo_palette.addItem(_PERSO_FREQ)
        self._combo_palette.currentIndexChanged.connect(self._on_palette_changed)
        vl.addRow("Palette", self._combo_palette)
        pl.addWidget(vg)

        # ── Palette Perso. Amplitude ──
        self._custom_amp_group = QGroupBox("Palette amplitude")
        amp_l = QVBoxLayout(self._custom_amp_group)
        amp_l.setSpacing(3)
        self._amp_buttons: list[QPushButton] = []
        for i, lbl in enumerate(_AMP_LABELS):
            btn = QPushButton(lbl)
            btn.clicked.connect(lambda checked, idx=i: self._pick_amp_color(idx))
            amp_l.addWidget(btn)
            self._amp_buttons.append(btn)
        pl.addWidget(self._custom_amp_group)
        self._custom_amp_group.setVisible(False)
        self._refresh_pal_buttons(self._amp_buttons, self._custom_palette_amp)

        # ── Palette Perso. Fréquence ──
        self._custom_freq_group = QGroupBox("Palette fréquence")
        freq_l = QVBoxLayout(self._custom_freq_group)
        freq_l.setSpacing(3)
        self._freq_buttons: list[QPushButton] = []
        for i, lbl in enumerate(_FREQ_LABELS):
            btn = QPushButton(lbl)
            btn.clicked.connect(lambda checked, idx=i: self._pick_freq_color(idx))
            freq_l.addWidget(btn)
            self._freq_buttons.append(btn)
        pl.addWidget(self._custom_freq_group)
        self._custom_freq_group.setVisible(False)
        self._refresh_pal_buttons(self._freq_buttons, self._custom_palette_freq)

        # ── Paramètres visuels ──
        pg = QGroupBox("Paramètres")
        pf = QFormLayout(pg)
        self._row_bars = self._make_slider_row(
            pf, "Barres", 32, 512, NUM_BARS, self._on_params_changed)
        self._row_height = self._make_slider_row(
            pf, "Hauteur max (×0.01)", 30, 250, int(MAX_BAR_HEIGHT * 100),
            self._on_params_changed, auto=True)
        self._row_smooth = self._make_slider_row(
            pf, "Smoothing (×0.01)", 50, 99, int(SMOOTHING_DECAY * 100),
            self._on_global_smoothing_changed)
        self._row_pulse = self._make_slider_row(
            pf, "Pulse (×0.01)", 0, 200, int(PULSE_INTENSITY * 100),
            self._on_params_changed, auto=True)
        self._row_sensitivity = self._make_slider_row(
            pf, "Sensibilité (×0.01)", 25, 300, int(SENSITIVITY * 100),
            self._on_params_changed, auto=True)
        self._row_rotation = self._make_slider_row(
            pf, "Rotation (°)", 0, 360, 0, self._on_params_changed, auto=True)
        self._row_symmetry = self._make_slider_row(
            pf, "Symétrie (1=off)", 1, 12, SYMMETRY, self._on_params_changed, auto=True)
        self._row_polar = self._make_slider_row(
            pf, "Polaire (×0.01)", 0, 100, int(POLAR * 100), self._on_params_changed, auto=True)
        self._row_polar_reps = self._make_slider_row(
            pf, "Polaire répét.", 1, 8, POLAR_REPS, self._on_params_changed, auto=True)
        self._chk_polar_log = QCheckBox("Polaire log (tunnel infini)")
        self._chk_polar_log.setChecked(POLAR_LOG)
        self._chk_polar_log.stateChanged.connect(self._on_params_changed)
        pf.addRow("", self._chk_polar_log)
        self._row_polar_kick = self._make_slider_row(
            pf, "Polaire log : zoom kick (×0.01)", 0, 200, int(POLAR_KICK * 100),
            self._on_params_changed, auto=True)
        self._row_polar_rot = self._make_slider_row(
            pf, "Polaire rotation (°)", 0, 360, int(POLAR_ROT * 360),
            self._on_params_changed, auto=True)
        self._row_hue = self._make_slider_row(
            pf, "Teinte (×0.01)", 0, 100, int(HUE * 100), self._on_params_changed, auto=True)
        self._chk_mirror = QCheckBox("Miroir (½ cercle = spectre entier)")
        self._chk_mirror.stateChanged.connect(self._on_params_changed)
        pf.addRow("", self._chk_mirror)
        pl.addWidget(pg)

        # ── Décalage du son dans l'image ──
        self._delay_group = QGroupBox("Décalage")
        dl_f = QFormLayout(self._delay_group)
        self._combo_delay = QComboBox()
        self._combo_delay.addItems(DELAY_LABELS)
        self._combo_delay.setToolTip(
            "Par branche : chaque branche de la symétrie joue le son un peu après la précédente\n"
            "Continu : le retard suit l'angle (spirale)\n"
            "Aller-retour : monte puis redescend, sans cassure entre la dernière et la première")
        self._combo_delay.currentIndexChanged.connect(self._on_params_changed)
        dl_f.addRow("Mode", self._combo_delay)
        self._row_delay = self._make_slider_row(
            dl_f, "Entre branches (ms)", -500, 500, 0, self._on_params_changed, auto=True)
        self._row_delay[0].setToolTip("Négatif = tourne dans l'autre sens. Symétrie 1 : un tour complet")
        self._row_delay_radial = self._make_slider_row(
            dl_f, "Centre → bord (ms)", -500, 500, 0, self._on_params_changed, auto=True)
        self._row_delay_radial[0].setToolTip("L'onde part du centre. Négatif = du bord vers le centre")
        pl.addWidget(self._delay_group)

        # ── Répartition fréquentielle (global) ──
        fq = QGroupBox("Répartition fréquentielle (tout le preset)")
        ff = QFormLayout(fq)
        self._cqt_check = QCheckBox("Mode CQT")
        self._cqt_check.stateChanged.connect(self._on_freq_mode_changed)
        ff.addRow("", self._cqt_check)
        self._row_bass_split = self._make_slider_row(
            ff, "Basses (% barres)", 20, 80, int(FREQ_BASS_SPLIT * 100),
            self._on_freq_changed)
        self._row_bass_hz = self._make_slider_row(
            ff, "Coupure basses (Hz)", 80, 1500, int(FREQ_BASS_SPLIT_HZ),
            self._on_freq_changed)
        self._row_cqt_bpo = self._make_slider_row(
            ff, "Bins/octave", 6, 48, CQT_BINS_PER_OCTAVE, self._on_freq_changed)
        pl.addWidget(fq)
        self._update_freq_ui(cqt=False)

        # ── Halo Sine ──
        self._halo_sine_group = QGroupBox("Sine (halo / plat)")
        hsf = QFormLayout(self._halo_sine_group)
        self._row_hs_r_base = self._make_slider_row(
            hsf, "Rayon base (×0.01)", 5, 70, int(HALO_SINE_R_BASE * 100),
            self._on_params_changed, auto=True)
        self._row_hs_amplitude = self._make_slider_row(
            hsf, "Amplitude (×0.01)", 1, 40, int(HALO_SINE_AMPLITUDE * 100),
            self._on_params_changed, auto=True)
        self._row_hs_points = self._make_slider_row(
            hsf, "Points spline", 16, 256, HALO_SINE_N_POINTS, self._on_params_changed, auto=True)
        self._row_hs_glow = self._make_slider_row(
            hsf, "Couches de glow", 1, 8, HALO_SINE_GLOW_LAYERS, self._on_params_changed, auto=True)
        self._row_hs_decay = self._make_slider_row(
            hsf, "Lissage (×0.01)", 0, 99, int(HALO_SINE_SMOOTHING_DECAY * 100),
            self._on_params_changed, auto=True)
        self._row_hs_fill = self._make_slider_row(
            hsf, "Remplissage (×0.01)", 0, 100, int(HALO_SINE_FILL_OPACITY * 100),
            self._on_params_changed, auto=True)
        # Stroke core colour (the white line in the middle of the glow)
        core = QWidget()
        core_h = QHBoxLayout(core)
        core_h.setContentsMargins(0, 0, 0, 0)
        self._combo_core = QComboBox()
        self._combo_core.addItems(["Blanc", "Couleur du glow", "Couleur perso"])
        self._combo_core.currentIndexChanged.connect(self._on_core_changed)
        self._btn_core = QPushButton("Choisir…")
        self._btn_core.clicked.connect(self._pick_core_color)
        self._core_color = [1.0, 1.0, 1.0]
        core_h.addWidget(self._combo_core, 1)
        core_h.addWidget(self._btn_core)
        hsf.addRow("Cœur", core)
        self._row_core_mix = self._make_slider_row(
            hsf, "Intensité cœur (×0.01)", 0, 100, int(CORE_MIX * 100),
            self._on_params_changed, auto=True)
        self._row_view_zoom = self._make_slider_row(
            hsf, "Zoom vue (×0.01)", 25, 200, int(VIEW_ZOOM * 100),
            self._on_params_changed, auto=True)
        self._row_hs_gap = self._make_slider_row(
            hsf, "Distance sine (×0.01)", 10, 250, int(HALO_SINE_SPLINE_GAP * 100),
            self._on_params_changed, auto=True)
        self._row_hs_pixel = self._make_slider_row(
            hsf, "Pixelisation", 1, 64, HALO_SINE_PIXEL_SIZE, self._on_params_changed, auto=True)
        pl.addWidget(self._halo_sine_group)

        # ── Halo Peaks (mode 16) ──
        self._peak_group = QGroupBox("Halo Peaks")
        pkf = QFormLayout(self._peak_group)
        self._row_pk_cut = self._make_slider_row(
            pkf, "Cut-off (dB)", 3, 40, int(PEAK_CUT_DB), self._on_params_changed)
        self._row_pk_max = self._make_slider_row(
            pkf, "Pics max", 1, 16, PEAK_MAX, self._on_params_changed)
        self._row_pk_width = self._make_slider_row(
            pkf, "Largeur bosse (×0.001)", 5, 120, int(PEAK_WIDTH * 1000), self._on_params_changed)
        self._row_pk_release = self._make_slider_row(
            pkf, "Traînée (ms)", 20, 1500, int(PEAK_RELEASE * 1000), self._on_params_changed)
        self._row_pk_fmin = self._make_slider_row(
            pkf, "Fréq min (Hz)", 20, 500, PEAK_FREQ_MIN, self._on_params_changed)
        self._row_pk_fmax = self._make_slider_row(
            pkf, "Fréq max (Hz)", 500, 16000, PEAK_FREQ_MAX, self._on_params_changed)
        self._row_pk_glide = self._make_slider_row(
            pkf, "Glisse (ms)", 5, 300, int(PEAK_GLIDE * 1000), self._on_params_changed)
        self._row_pk_hold = self._make_slider_row(
            pkf, "Stabilité (ms)", 0, 400, int(PEAK_HOLD * 1000), self._on_params_changed)
        self._row_pk_merge = self._make_slider_row(
            pkf, "Fusion (×0.1 largeur)", 0, 100, int(PEAK_MERGE * 10), self._on_params_changed)
        self._row_pk_tilt = self._make_slider_row(
            pkf, "Pente aigus (dB/oct)", -9, 6, int(PEAK_TILT), self._on_params_changed)
        self._chk_pk_mirror = QCheckBox("Miroir (basses en haut, symétrique)")
        self._chk_pk_mirror.setChecked(PEAK_MIRROR)
        self._chk_pk_mirror.stateChanged.connect(self._on_params_changed)
        pkf.addRow("", self._chk_pk_mirror)
        pl.addWidget(self._peak_group)

        # ── Tunnel Arcade ──
        self._tunnel_group = QGroupBox("Tunnel Arcade")
        tg_f = QFormLayout(self._tunnel_group)
        self._combo_tunnel_sides = QComboBox()
        for s in ["4", "6", "8", "12"]:
            self._combo_tunnel_sides.addItem(s)
        self._combo_tunnel_sides.setCurrentText(str(TUNNEL_SIDES))
        self._combo_tunnel_sides.currentIndexChanged.connect(self._on_params_changed)
        tg_f.addRow("Côtés", self._combo_tunnel_sides)
        self._combo_tunnel_kick_mode = QComboBox()
        self._combo_tunnel_kick_mode.addItems([
            "Delta", "Seuil adaptatif", "Kick spectral", "Fréquence seuil"])
        self._combo_tunnel_kick_mode.setCurrentIndex(TUNNEL_KICK_MODE)
        self._combo_tunnel_kick_mode.currentIndexChanged.connect(self._on_tunnel_kick_mode_changed)
        tg_f.addRow("Détection", self._combo_tunnel_kick_mode)
        self._row_tunnel_kick_freq_lo = self._make_slider_row(
            tg_f, "Bande lo (%)", 0, 49, TUNNEL_KICK_FREQ_LO, self._on_params_changed)
        self._row_tunnel_kick_freq_hi = self._make_slider_row(
            tg_f, "Bande hi (%)", 1, 50, TUNNEL_KICK_FREQ_HI, self._on_params_changed)
        self._row_tunnel_kick_threshold = self._make_slider_row(
            tg_f, "Seuil (×0.01)", 10, 800, TUNNEL_KICK_THRESHOLD, self._on_params_changed)
        self._row_tunnel_kick_cooldown = self._make_slider_row(
            tg_f, "Cooldown (frames)", 5, 120, TUNNEL_KICK_COOLDOWN, self._on_params_changed)
        for _r in (self._row_tunnel_kick_freq_lo, self._row_tunnel_kick_freq_hi,
                   self._row_tunnel_kick_threshold, self._row_tunnel_kick_cooldown):
            self._set_row_visible(_r, False)
        self._row_tunnel_rings = self._make_slider_row(
            tg_f, "Anneaux", 1, 16, TUNNEL_RINGS, self._on_params_changed, auto=True)
        self._row_tunnel_speed = self._make_slider_row(
            tg_f, "Vitesse (×0.01)", 10, 400, int(TUNNEL_SPEED * 100), self._on_params_changed, auto=True)
        self._row_tunnel_kick_zoom = self._make_slider_row(
            tg_f, "Kick zoom (×0.01)", 0, 300, int(TUNNEL_KICK_ZOOM * 100), self._on_params_changed, auto=True)
        self._row_tunnel_chroma = self._make_slider_row(
            tg_f, "Aberration (×0.01)", 0, 300, int(TUNNEL_CHROMA * 100), self._on_params_changed, auto=True)
        self._row_tunnel_kick_sens = self._make_slider_row(
            tg_f, "Kick sens. (×0.01)", 10, 500, int(TUNNEL_KICK_SENSITIVITY * 100), self._on_params_changed, auto=True)
        self._row_tunnel_bass_speed = self._make_slider_row(
            tg_f, "Vitesse audio (×0.01)", 0, 1000, int(TUNNEL_BASS_SPEED * 100), self._on_params_changed, auto=True)
        pl.addWidget(self._tunnel_group)

        # ── Nuclear Shockwave (mode 10) ──
        self._nuke_group = QGroupBox("Nuclear Shockwave")
        nk_f = QFormLayout(self._nuke_group)
        self._row_nuke_thresh = self._make_slider_row(
            nk_f, "Seuil kick (×0.001)", 5, 150, NUKE_KICK_THRESHOLD, self._on_params_changed, auto=True)
        self._row_nuke_speed = self._make_slider_row(
            nk_f, "Vitesse onde (×0.01)", 20, 300, int(NUKE_SPEED * 100), self._on_params_changed, auto=True)
        self._row_nuke_life = self._make_slider_row(
            nk_f, "Durée vie (×0.1 s)", 5, 60, int(NUKE_LIFE * 10), self._on_params_changed, auto=True)
        self._row_nuke_width = self._make_slider_row(
            nk_f, "Épaisseur (×0.01)", 30, 400, int(NUKE_WIDTH * 100), self._on_params_changed, auto=True)
        self._row_nuke_flash = self._make_slider_row(
            nk_f, "Flash (×0.01)", 0, 100, int(NUKE_FLASH * 100), self._on_params_changed, auto=True)
        self._row_nuke_bg = self._make_slider_row(
            nk_f, "Fond (×0.01)", 0, 300, int(NUKE_BG * 100), self._on_params_changed, auto=True)
        pl.addWidget(self._nuke_group)

        # ── Void Pull (mode 11) ──
        self._void_group = QGroupBox("Void Pull")
        vd_f = QFormLayout(self._void_group)
        self._row_void_speed = self._make_slider_row(
            vd_f, "Vitesse rotation (×0.01)", 0, 100, int(VOID_SPEED * 100), self._on_params_changed, auto=True)
        self._row_void_pull = self._make_slider_row(
            vd_f, "Distorsion kick/bass (×0.01)", 0, 150, int(VOID_PULL * 100), self._on_params_changed, auto=True)
        self._row_void_rays = self._make_slider_row(
            vd_f, "Rayons aigus (×0.01)", 0, 600, int(VOID_RAYS * 100), self._on_params_changed, auto=True)
        self._row_void_arms = self._make_slider_row(
            vd_f, "Bras spirale", 1, 8, VOID_ARMS, self._on_params_changed, auto=True)
        pl.addWidget(self._void_group)

        # ── Réactivité bandes (gain effet-only sur low/mid/high) ──
        self._band_group = QGroupBox("Réactivité bandes (effet)")
        bd_f = QFormLayout(self._band_group)
        self._row_band_low = self._make_slider_row(
            bd_f, "Gain grave (×0.01)", 0, 300, int(BAND_GAIN_LOW * 100),
            self._on_params_changed, auto=True)
        self._row_band_mid = self._make_slider_row(
            bd_f, "Gain médium (×0.01)", 0, 300, int(BAND_GAIN_MID * 100),
            self._on_params_changed, auto=True)
        self._row_band_high = self._make_slider_row(
            bd_f, "Gain aigu (×0.01)", 0, 300, int(BAND_GAIN_HIGH * 100),
            self._on_params_changed, auto=True)
        self._row_band_lo_hz = self._make_slider_row(
            bd_f, "Limite grave/médium (Hz)", 40, 1000, BAND_LO_HZ, self._on_params_changed)
        self._row_band_hi_hz = self._make_slider_row(
            bd_f, "Limite médium/aigu (Hz)", 300, 8000, BAND_HI_HZ, self._on_params_changed)
        pl.addWidget(self._band_group)

        # ── Psy global (modes 12-15) ──
        self._psy_group = QGroupBox("Psy — global")
        ps_f = QFormLayout(self._psy_group)
        self._row_psy_speed = self._make_slider_row(
            ps_f, "Vitesse (×0.01)", 20, 300, int(PSY_SPEED * 100), self._on_params_changed, auto=True)
        self._row_psy_sat = self._make_slider_row(
            ps_f, "Saturation (×0.01)", 0, 150, int(PSY_SAT * 100), self._on_params_changed, auto=True)
        pl.addWidget(self._psy_group)

        # ── Mycelium (mode 12) ──
        self._myc_group = QGroupBox("Mycelium")
        my_f = QFormLayout(self._myc_group)
        self._row_myc_growth = self._make_slider_row(
            my_f, "Croissance (×0.01)", 20, 200, int(MYC_GROWTH * 100), self._on_params_changed, auto=True)
        self._row_myc_density = self._make_slider_row(
            my_f, "Densité fil (×0.01)", 100, 500, int(MYC_DENSITY * 100), self._on_params_changed, auto=True)
        self._row_myc_warp = self._make_slider_row(
            my_f, "Warp (×0.01)", 0, 150, int(MYC_WARP * 100), self._on_params_changed, auto=True)
        self._row_myc_branch = self._make_slider_row(
            my_f, "Épaisseur (×0.001)", 20, 200, int(MYC_BRANCH * 1000), self._on_params_changed, auto=True)
        self._row_myc_spore = self._make_slider_row(
            my_f, "Spores (×0.01)", 0, 200, int(MYC_SPORE * 100), self._on_params_changed, auto=True)
        pl.addWidget(self._myc_group)

        # ── Julia Morph (mode 13) ──
        self._jul_group = QGroupBox("Julia Morph")
        ju_f = QFormLayout(self._jul_group)
        self._row_jul_zoom = self._make_slider_row(
            ju_f, "Zoom base (×0.01)", 80, 300, int(JUL_ZOOM * 100), self._on_params_changed, auto=True)
        self._row_jul_breathe = self._make_slider_row(
            ju_f, "Respiration (×0.01)", 0, 50, int(JUL_BREATHE * 100), self._on_params_changed, auto=True)
        self._row_jul_glow = self._make_slider_row(
            ju_f, "Glow bords (×0.01)", 0, 400, int(JUL_GLOW * 100), self._on_params_changed, auto=True)
        self._row_jul_rotate = self._make_slider_row(
            ju_f, "Rotation (×0.001)", 0, 300, int(JUL_ROTATE * 1000), self._on_params_changed, auto=True)
        self._row_jul_morph = self._make_slider_row(
            ju_f, "Morph C (×0.001)", 0, 300, int(JUL_MORPH * 1000), self._on_params_changed, auto=True)
        self._chk_jul_invert = QCheckBox("Inverser palette")
        self._chk_jul_invert.stateChanged.connect(self._on_params_changed)
        ju_f.addRow("", self._chk_jul_invert)
        pl.addWidget(self._jul_group)

        # ── Alien Eye v2 (mode 14) ──
        self._eye_group = QGroupBox("Alien Eye")
        ey_f = QFormLayout(self._eye_group)
        self._row_eye_pupil = self._make_slider_row(
            ey_f, "Pupille (×0.01)", 6, 30, int(EYE_PUPIL * 100), self._on_params_changed, auto=True)
        self._row_eye_iris = self._make_slider_row(
            ey_f, "Iris (×0.01)", 25, 55, int(EYE_IRIS * 100), self._on_params_changed, auto=True)
        self._row_eye_crypts = self._make_slider_row(
            ey_f, "Cryptes", 10, 80, EYE_CRYPTS, self._on_params_changed, auto=True)
        self._row_eye_undul = self._make_slider_row(
            ey_f, "Ondulation (×0.01)", 0, 200, int(EYE_UNDUL * 100), self._on_params_changed, auto=True)
        self._row_eye_warp = self._make_slider_row(
            ey_f, "Warp bass (×0.01)", 0, 200, int(EYE_WARP * 100), self._on_params_changed, auto=True)
        self._row_eye_slit = self._make_slider_row(
            ey_f, "Fente (×0.01)", 0, 100, int(EYE_SLIT * 100), self._on_params_changed, auto=True)
        self._row_eye_scan_speed = self._make_slider_row(
            ey_f, "Scan vitesse (×0.01)", 0, 200, int(EYE_SCAN_SPEED * 100), self._on_params_changed, auto=True)
        self._row_eye_scan_amp = self._make_slider_row(
            ey_f, "Scan ampleur (×0.01)", 0, 100, int(EYE_SCAN_AMP * 100), self._on_params_changed, auto=True)
        self._row_eye_dilate = self._make_slider_row(
            ey_f, "Dilate kick (×0.01)", 0, 200, int(EYE_DILATE * 100), self._on_params_changed, auto=True)
        self._row_eye_blink = self._make_slider_row(
            ey_f, "Clignement (×0.01)", 0, 200, int(EYE_BLINK * 100), self._on_params_changed, auto=True)
        self._chk_eye_veins = QCheckBox("Veines néon")
        self._chk_eye_noise = QCheckBox("Noise ondulant")
        self._chk_eye_eyes  = QCheckBox("Petits yeux")
        self._chk_eye_holo  = QCheckBox("Holographique")
        for _c in (self._chk_eye_veins, self._chk_eye_noise, self._chk_eye_eyes, self._chk_eye_holo):
            _c.stateChanged.connect(self._on_params_changed)
            ey_f.addRow("", _c)
        pl.addWidget(self._eye_group)

        # ── Swamp (mode 15) ──
        self._swp_group = QGroupBox("Swamp")
        sw_f = QFormLayout(self._swp_group)
        self._row_swp_scale = self._make_slider_row(
            sw_f, "Échelle (×0.1)", 20, 80, int(SWP_SCALE * 10), self._on_params_changed, auto=True)
        self._row_swp_mutate = self._make_slider_row(
            sw_f, "Mutation (×0.01)", 0, 300, int(SWP_MUTATE * 100), self._on_params_changed, auto=True)
        self._row_swp_turing = self._make_slider_row(
            sw_f, "Seuil Turing (×0.01)", 20, 60, int(SWP_TURING * 100), self._on_params_changed, auto=True)
        self._row_swp_glow = self._make_slider_row(
            sw_f, "Glow cellule (×0.01)", 0, 200, int(SWP_GLOW * 100), self._on_params_changed, auto=True)
        self._row_swp_flow = self._make_slider_row(
            sw_f, "Flux (×0.001)", 0, 200, int(SWP_FLOW * 1000), self._on_params_changed, auto=True)
        pl.addWidget(self._swp_group)

        self._build_beat_groups(pl)

        # ── Effets beats (par calque) ──
        beats_g = QGroupBox("Effets beats")
        beats_f = QFormLayout(beats_g)
        self._chk_flash = QCheckBox("Flash")
        self._chk_flash.stateChanged.connect(self._on_params_changed)
        beats_f.addRow("", self._chk_flash)
        self._row_flash_intensity = self._make_slider_row(
            beats_f, "Intensité (×0.01)", 1, 100, int(FLASH_INTENSITY * 100),
            self._on_params_changed, auto=True)
        self._chk_flash.stateChanged.connect(
            lambda s: self._set_row_visible(self._row_flash_intensity, bool(s)))
        self._set_row_visible(self._row_flash_intensity, False)
        pl.addWidget(beats_g)

        # Groups that edit a visual layer: hidden while the background is selected.
        # The first ones show for every layer, _update_ui_for_viz picks the others.
        self._layer_base_groups = [tg, vg, pg, beats_g]
        self._layer_mode_groups = [
            self._center_group, self._custom_amp_group, self._custom_freq_group,
            self._delay_group,
            self._halo_sine_group, self._peak_group, self._tunnel_group, self._nuke_group,
            self._void_group, self._band_group, self._psy_group, self._myc_group,
            self._jul_group, self._eye_group, self._swp_group,
            self._beat_group, *self._beat_groups.values()]
        bg_g.setVisible(False)

        # ── Export ──
        eg = QGroupBox("Export")
        ef = QFormLayout(eg)
        self._combo_res = QComboBox()
        for r in RESOLUTIONS:
            self._combo_res.addItem(r, r)
        self._combo_res.setCurrentIndex(self._combo_res.findData("1080p"))
        self._refresh_res_labels()
        ef.addRow("Résolution", self._combo_res)
        self._combo_fps = QComboBox()
        self._combo_fps.addItems(["30", "60"])
        self._combo_fps.setCurrentText("60")
        ef.addRow("FPS", self._combo_fps)
        self._chk_export_seq = QCheckBox("Suivre la timeline")
        self._chk_export_seq.setToolTip("Appliquer les presets du montage pendant l'export\n"
                                        "(ou, sans montage, la séquence live en mesures,\n"
                                        "à partir du début du morceau)")
        ef.addRow("", self._chk_export_seq)
        pl.addWidget(eg)

        self._btn_export = QPushButton("⬇ Exporter MP4")
        self._btn_export.setEnabled(False)
        self._btn_export.clicked.connect(self._start_export)
        pl.addWidget(self._btn_export)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        pl.addWidget(self._progress)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        pl.addWidget(self._status)

        self._preview = PreviewWidget()
        self._preview.set_aspect(self._aspect())
        self._preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._preview.layer_moved.connect(self._on_layer_moved)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(4)
        # Preview on top; transport + timelines below, in a splitter so the montage
        # can be given more height.
        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(self._preview)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(4)
        bl.addWidget(self._build_transport())
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._tabs.addTab(self._build_montage(), "Montage (fichier)")
        live_tab = QWidget()
        ll = QVBoxLayout(live_tab)
        ll.setContentsMargins(0, 4, 0, 0)
        ll.addLayout(self._build_timeline_bar())
        self._timeline = TimelineStrip(self._seq)
        self._timeline.changed.connect(self._on_seq_edited)
        self._timeline.jump_requested.connect(self._on_seq_jump)
        ll.addWidget(self._timeline)
        ll.addStretch(1)
        self._tabs.addTab(live_tab, "Séquence live (mesures)")
        bl.addWidget(self._tabs, 1)
        vsplit.addWidget(bottom)
        vsplit.setStretchFactor(0, 3)
        vsplit.setStretchFactor(1, 1)
        vsplit.setSizes([560, 280])
        rl.addWidget(vsplit, 1)
        self._splitter.addWidget(right)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._preview.set_target_fps(self._preview_fps())
        self._preview_stats_timer = QTimer(self)
        self._preview_stats_timer.timeout.connect(self._update_preview_stats)
        self._preview_stats_timer.start(500)
        self._compact_panel(panel)
        self._fit_panel_width()
        # Default: wide enough that every label sits beside its slider (the
        # panel's PREFERRED width, measured with the real fonts/DPI). Rows only
        # fold under their label if the user drags the panel narrower than that.
        # The width the user drags to is remembered between sessions.
        sc = self._panel_scroll
        fit = (sc.widget().sizeHint().width() + sc.verticalScrollBar().sizeHint().width()
               + 2 * sc.frameWidth() + 16)
        saved = QSettings("BouleMagique", "AudioVisualizer").value("panel_width", 0, type=int)
        self._splitter.setSizes([max(saved or fit, sc.minimumWidth()), 980])
        self._splitter.splitterMoved.connect(
            lambda *_: QSettings("BouleMagique", "AudioVisualizer").setValue(
                "panel_width", self._splitter.sizes()[0]))

        # Map each auto-capable row to the LAYER FIELD it drives (+ that field's range
        # in field units). The renderer reads layer.lfo and sweeps them per frame.
        self._register_auto_fields()

    def _build_beat_groups(self, pl):
        """Tempo-driven modes: groups generated from the config.beat_modes tables."""
        self._beat_rows = {}            # field -> (slider row, Param)
        self._beat_srcs = {}            # field -> source combo

        def slider(form, p):
            row = self._make_slider_row(form, p.label, p.lo, p.hi, round(p.default * p.div),
                                        self._on_params_changed, auto=p.lfo)
            for w in row[1:]:
                w.setToolTip(p.tip)
            self._beat_rows[p.field] = (row, p)
            return row

        self._beat_group = QGroupBox("Tempo et réaction")
        f = QFormLayout(self._beat_group)
        self._combo_beat_speed = QComboBox()
        for label, v in SPEEDS:
            self._combo_beat_speed.addItem(label, v)
        self._combo_beat_speed.setCurrentIndex(self._combo_beat_speed.findData(1.0))
        self._combo_beat_speed.setToolTip("Vitesse de l'animation par rapport au tempo (fichier, Link ou BPM)")
        self._combo_beat_speed.currentIndexChanged.connect(self._on_params_changed)
        f.addRow("Vitesse", self._combo_beat_speed)
        for p in BEAT_COMMON:
            slider(f, p)
        pl.addWidget(self._beat_group)

        self._beat_groups = {}
        for mode, m in BEAT_MODES.items():
            g = self._beat_groups[mode] = QGroupBox(m.name)
            f = QFormLayout(g)
            reacts = {r.field + "_amt": r for r in m.reacts}
            for p in beat_params(m):
                r = reacts.get(p.field)
                if r is m.reacts[0]:
                    head = QLabel("Réaction au son : source et force (×0.01)")
                    head.setWordWrap(True)
                    f.addRow(head)
                row = slider(f, p)
                if r is not None:
                    cb = QComboBox()
                    cb.addItems(SOURCES)
                    cb.setCurrentIndex(r.src)
                    cb.setToolTip("Ce qui déclenche l'effet")
                    cb.currentIndexChanged.connect(self._on_params_changed)
                    row[2].layout().insertWidget(0, cb)
                    self._beat_srcs[r.field + "_src"] = cb
            pl.addWidget(g)

    def _register_auto_fields(self):
        table = [
            (self._row_pos_x,      "x",             -2.0, 2.0),
            (self._row_pos_y,      "y",             -2.0, 2.0),
            (self._row_scale,      "scale",          0.1, 2.0),
            (self._row_opacity,    "opacity",        0.0, 1.0),
            (self._row_rotation,   "rotation",       0.0, 2.0 * math.pi),
            (self._row_symmetry,   "symmetry",       1,   12),
            (self._row_polar,      "polar",          0.0, 1.0),
            (self._row_polar_reps, "polar_reps",     1,   8),
            (self._row_polar_kick, "polar_kick",     0.0, 2.0),
            (self._row_polar_rot,  "polar_rot",      0.0, 1.0),
            (self._row_hue,        "hue",            0.0, 1.0),
            (self._row_flash_intensity, "flash_intensity", 0.01, 1.0),
            (self._row_hs_points,  "halo_n_points",  16,  256),
            (self._row_hs_pixel,   "halo_pixel_size", 1,  64),
            (self._row_tunnel_kick_sens, "tunnel_kick_sensitivity", 0.1, 5.0),
            (self._row_nuke_thresh, "nuke_kick_threshold", 0.005, 0.15),
            (self._row_band_low,   "band_gain_low",  0.0, 3.0),
            (self._row_band_mid,   "band_gain_mid",  0.0, 3.0),
            (self._row_band_high,  "band_gain_high", 0.0, 3.0),
            (self._row_height,     "max_bar_height", 0.3, 2.5),
            (self._row_pulse,      "pulse_intensity", 0.0, 2.0),
            (self._row_sensitivity,"sensitivity",    0.25, 3.0),
            (self._row_hs_r_base,  "halo_r_base",    0.05, 0.7),
            (self._row_hs_amplitude, "halo_amplitude", 0.01, 0.4),
            (self._row_hs_glow,    "halo_glow_layers", 1, 8),
            (self._row_hs_decay,   "halo_smoothing_decay", 0.0, 0.99),
            (self._row_hs_fill,    "halo_fill_opacity", 0.0, 1.0),
            (self._row_core_mix,   "core_mix",       0.0, 1.0),
            (self._row_delay,      "delay_ms",     -500.0, 500.0),
            (self._row_delay_radial, "delay_radial_ms", -500.0, 500.0),
            (self._row_ctr_x,      "center_x",      -2.0, 2.0),
            (self._row_ctr_y,      "center_y",      -2.0, 2.0),
            (self._row_ctr_zoom,   "center_zoom",    0.1, 4.0),
            (self._row_view_zoom,  "view_zoom",      0.25, 2.0),
            (self._row_hs_gap,     "halo_spline_gap", 0.1, 2.5),
            (self._row_tunnel_rings, "tunnel_rings", 1, 16),
            (self._row_tunnel_speed, "tunnel_speed", 0.1, 4.0),
            (self._row_tunnel_kick_zoom, "tunnel_kick_zoom", 0.0, 3.0),
            (self._row_tunnel_chroma, "tunnel_chroma", 0.0, 3.0),
            (self._row_tunnel_bass_speed, "tunnel_bass_speed", 0.0, 10.0),
            (self._row_nuke_speed, "nuke_speed",     0.2, 3.0),
            (self._row_nuke_life,  "nuke_life",      0.5, 6.0),
            (self._row_nuke_width, "nuke_width",     0.3, 4.0),
            (self._row_nuke_flash, "nuke_flash",     0.0, 1.0),
            (self._row_nuke_bg,    "nuke_bg",        0.0, 3.0),
            (self._row_void_speed, "void_speed",     0.0, 1.0),
            (self._row_void_pull,  "void_pull",      0.0, 1.5),
            (self._row_void_rays,  "void_rays",      0.0, 6.0),
            (self._row_void_arms,  "void_arms",      1, 8),
            (self._row_psy_speed,  "psy_speed",      0.2, 3.0),
            (self._row_psy_sat,    "psy_sat",        0.0, 1.5),
            (self._row_myc_growth, "myc_growth",     0.2, 2.0),
            (self._row_myc_density,"myc_density",    1.0, 5.0),
            (self._row_myc_warp,   "myc_warp",       0.0, 1.5),
            (self._row_myc_branch, "myc_branch",     0.02, 0.2),
            (self._row_myc_spore,  "myc_spore",      0.0, 2.0),
            (self._row_jul_zoom,   "jul_zoom",       0.8, 3.0),
            (self._row_jul_breathe,"jul_breathe",    0.0, 0.5),
            (self._row_jul_glow,   "jul_glow",       0.0, 4.0),
            (self._row_jul_rotate, "jul_rotate",     0.0, 0.3),
            (self._row_jul_morph,  "jul_morph",      0.0, 0.3),
            (self._row_eye_pupil,  "eye_pupil",      0.06, 0.3),
            (self._row_eye_iris,   "eye_iris",       0.25, 0.55),
            (self._row_eye_crypts, "eye_crypts",     10,  80),
            (self._row_eye_undul,  "eye_undul",      0.0, 2.0),
            (self._row_eye_warp,   "eye_warp",       0.0, 2.0),
            (self._row_eye_slit,   "eye_slit",       0.0, 1.0),
            (self._row_eye_scan_speed, "eye_scan_speed", 0.0, 2.0),
            (self._row_eye_scan_amp,   "eye_scan_amp",   0.0, 1.0),
            (self._row_eye_dilate, "eye_dilate",     0.0, 2.0),
            (self._row_eye_blink,  "eye_blink",      0.0, 2.0),
            (self._row_swp_scale,  "swp_scale",      2.0, 8.0),
            (self._row_swp_mutate, "swp_mutate",     0.0, 3.0),
            (self._row_swp_turing, "swp_turing",     0.2, 0.6),
            (self._row_swp_glow,   "swp_glow",       0.0, 2.0),
            (self._row_swp_flow,   "swp_flow",       0.0, 0.2),
        ] + [(row, field, p.lo if p.div == 1 else p.lo / p.div, p.hi if p.div == 1 else p.hi / p.div)
             for field, (row, p) in self._beat_rows.items()]
        bg_table = [
            (self._row_bg_x,       "x",             -2.0, 2.0),
            (self._row_bg_y,       "y",             -2.0, 2.0),
            (self._row_bg_scale,   "scale",          0.1, 4.0),
            (self._row_bg_opacity, "opacity",        0.0, 1.0),
            (self._row_bg_hue,     "hue",            0.0, 1.0),
        ]
        by_sl = {id(e["sl"]): e for e in self._auto_rows}
        for row, *_ in bg_table:
            by_sl[id(row[0])]["bg"] = True
        for row, field_name, flo, fhi in table + bg_table:
            e = by_sl.get(id(row[0]))
            if e is not None:
                e["field"], e["flo"], e["fhi"] = field_name, flo, fhi

    # ── Layer list management ────────────────────────────────────
    def _layer_item_label(self, layer: Layer) -> str:
        vis  = "👁" if layer.visible else "🚫"
        solo = " ⓢ" if layer.solo else ""
        mute = " 🔇" if layer.muted else ""
        return f"{vis} {layer.name}{solo}{mute}"

    def _bg_item_label(self) -> str:
        vis = "👁" if self._lm.bg.visible else "🚫"
        path = self._bg_image_path
        return f"{vis} Fond · {Path(path).name if path else 'aucune image'}"

    def _refresh_layer_list(self):
        self._loading = True
        self._layer_list.clear()
        # Display topmost layer first (render order is bottom→top)
        for layer in reversed(self._lm.layers):
            item = QListWidgetItem(self._layer_item_label(layer))
            item.setData(Qt.UserRole, layer.id)
            self._layer_list.addItem(item)
        item = QListWidgetItem(self._bg_item_label())      # always last, not draggable
        item.setData(Qt.UserRole, BG_ID)
        item.setFlags(item.flags() & ~Qt.ItemIsDragEnabled)
        self._layer_list.addItem(item)
        # Sync selection
        sel = self._lm.selected_id
        for row in range(self._layer_list.count()):
            if self._layer_list.item(row).data(Qt.UserRole) == sel:
                self._layer_list.setCurrentRow(row)
                break
        self._loading = False

    def _refresh_bg_item_label(self):
        for r in range(self._layer_list.count()):
            if self._layer_list.item(r).data(Qt.UserRole) == BG_ID:
                self._layer_list.item(r).setText(self._bg_item_label())

    def _show_selected_panels(self):
        """Layer controls or background controls, depending on the selection."""
        on_bg = self._lm.bg_selected
        self._bg_group.setVisible(on_bg)
        for g in self._layer_base_groups:
            g.setVisible(not on_bg)
        if on_bg:
            for g in self._layer_mode_groups:
                g.setVisible(False)
        self._btn_layer_solo.setEnabled(not on_bg)
        self._btn_layer_mute.setEnabled(not on_bg)

    def _refresh_selected_item_label(self):
        layer = self._lm.selected()
        if layer is None:
            return
        row = self._layer_list.currentRow()
        if row >= 0:
            self._layer_list.item(row).setText(self._layer_item_label(layer))

    def _on_layer_selected(self, row: int):
        if self._loading or row < 0:
            return
        item = self._layer_list.item(row)
        if item is None:
            return
        self._history.commit(self._snapshot())
        self._lm.selected_id = item.data(Qt.UserRole)
        self._show_selected_panels()
        if self._lm.bg_selected:
            self._load_bg_into_ui()
        else:
            self._load_layer_into_ui(self._lm.selected())
        self._history.rebase(self._snapshot())      # selecting is not a step

    def _on_layers_reordered(self, *args):
        if self._loading:
            return
        # Rebuild render order from list (top item = topmost = last in layers)
        ids_top_to_bottom = [self._layer_list.item(r).data(Qt.UserRole)
                             for r in range(self._layer_list.count())]
        id_to_layer = {l.id: l for l in self._lm.layers}
        self._lm.layers = [id_to_layer[i] for i in reversed(ids_top_to_bottom)
                           if i in id_to_layer]
        if ids_top_to_bottom and ids_top_to_bottom[-1] != BG_ID:
            QTimer.singleShot(0, self._refresh_layer_list)   # background back to the bottom

    def _add_layer(self):
        if len(self._lm.layers) >= MAX_VISUAL_LAYERS:
            self._status.setText(f"Maximum {MAX_VISUAL_LAYERS} calques.")
            return
        self._lm.add_layer(mode=DEFAULT_VIZ_TYPE)
        self._show_selected_panels()
        self._refresh_layer_list()
        self._load_layer_into_ui(self._lm.selected())

    def _remove_selected_layer(self):
        if self._lm.bg_selected:                # the background can only be emptied
            self._clear_bg_image()
            return
        layer = self._lm.selected()
        if layer is None:
            return
        self._each_view(lambda v: v.release_layer_state(layer.id))
        self._lm.remove_layer(layer.id)
        self._refresh_layer_list()
        if self._lm.selected():
            self._load_layer_into_ui(self._lm.selected())

    def _toggle_selected_visible(self):
        if self._lm.bg_selected:
            self._lm.bg.visible = not self._lm.bg.visible
            self._refresh_bg_item_label()
            return
        layer = self._lm.selected()
        if layer:
            layer.visible = not layer.visible
            self._refresh_selected_item_label()

    def _toggle_selected_muted(self):
        layer = self._lm.selected()
        if layer:
            layer.muted = not layer.muted
            self._refresh_selected_item_label()

    def _toggle_selected_solo(self):
        layer = self._lm.selected()
        if layer:
            layer.solo = not layer.solo
            self._refresh_selected_item_label()

    def _on_layer_moved(self):
        # Drag in preview updated x/y → reflect it in the position inputs. Guard with
        # _loading so the slider writeback doesn't fight the value the drag just set.
        if self._lm.bg_selected:
            self._load_bg_into_ui()
            return
        layer = self._lm.selected()
        if layer is None:
            return
        self._loading = True
        self._sl(self._row_pos_x).setValue(int(round(layer.x * 100)))
        self._sl(self._row_pos_y).setValue(int(round(layer.y * 100)))
        self._loading = False

    # ── Presets (JSON export/import of the whole layer stack) ─────
    _PRESET_VERSION = 1

    def _save_preset(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Sauver preset", "", "Preset JSON (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        sel = self._lm.selected()
        if sel is not None:
            self._write_ui_to_layer(sel)   # flush the layer being edited
        data = {
            "version": self._PRESET_VERSION,
            "bg": {
                "image_path": self._lm.bg.image_path,
                **self._lm.bg.settings(),
            },
            "center_image_path": self._center_image_path,
            "freq": self._freq_layout(),
            "layers": [
                {k: v for k, v in dataclasses.asdict(l).items() if k != "id"}
                for l in self._lm.layers
            ],
        }
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            self._status.setText(f"Preset sauvé :\n{path}")
        except Exception as e:
            self._status.setText(f"Erreur sauvegarde preset :\n{e}")

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Charger preset", "", "Preset JSON (*.json)")
        if not path:
            return
        try:
            pd = load_preset(path)
        except Exception as e:
            self._status.setText(f"Erreur lecture preset :\n{e}")
            return
        self._apply_preset_data(pd)
        self._status.setText(f"Preset chargé :\n{path}")

    def _apply_preset_data(self, pd: PresetData, auto: bool = False):
        """Replace the layer stack + global images with a (pre-parsed) preset.
        Used by « Charger… » and by the timeline on the downbeat, so it avoids disk
        work when it can: images already loaded are not reloaded.
        `auto`: put there by the sequence / montage, not by the user (no undo step)."""
        self._history.commit(self._snapshot())
        new_layers = pd.make_layers()
        for l in self._lm.layers:                 # free old GL state
            self._each_view(lambda v, lid=l.id: v.release_layer_state(lid))
        self._lm.layers = new_layers
        self._lm.selected_id = new_layers[0].id

        self._show_selected_panels()
        pd.apply_bg(self._lm.bg)

        self._show_images(pd.bg_path, pd.center_path)
        self._load_bg_into_ui()

        self._refresh_layer_list()
        self._load_layer_into_ui(self._lm.selected())
        freq_changed = self._show_freq_layout(pd.freq or self._user_freq or self._freq_layout())
        self._refresh_fft(freq_changed)
        if auto:
            self._history.replace_auto(self._snapshot())

    def _refresh_fft(self, freq_changed: bool):
        current = self._live_fft or self._fft       # 256 ↔ 512 analysis bands
        if current is not None and (freq_changed
                                    or current.num_bars != self._analysis_bars()):
            self._rebuild_fft()

    def _show_images(self, bg_path: str | None, ctr: str | None):
        """Background and centre images; the ones already shown are not reloaded."""
        if bg_path != self._bg_image_path:
            self._lm.bg.image_path = bg_path
            self._bg_image_path = bg_path
            if bg_path:
                self._bg_label.setText(Path(bg_path).name)
                self._btn_bg_clear.setEnabled(True)
                self._each_view(lambda v: v.load_background(bg_path))
            else:
                self._bg_label.setText("Aucune image")
                self._btn_bg_clear.setEnabled(False)
                self._each_view(lambda v: v.clear_background())

        if ctr != self._center_image_path:
            self._center_image_path = ctr
            if ctr:
                self._center_label.setText(Path(ctr).name)
                self._btn_ctr_clear.setEnabled(True)
                self._each_view(lambda v: v.load_center_image(ctr))
            else:
                self._center_label.setText("Aucune image")
                self._btn_ctr_clear.setEnabled(False)
                self._each_view(lambda v: v.clear_center_image())

    def _freq_layout(self) -> dict:
        return {"use_cqt": self._use_cqt(),
                "bass_split": self._sl(self._row_bass_split).value() / 100,
                "bass_split_hz": float(self._sl(self._row_bass_hz).value()),
                "bins_per_octave": self._sl(self._row_cqt_bpo).value()}

    def _show_freq_layout(self, layout: dict) -> bool:
        """Put a layout in the controls without counting it as a manual setting.
        → True if it differs from the current one."""
        before = self._freq_layout()
        if self._user_freq is None:
            self._user_freq = before
        if layout == before:
            return False
        self._loading = True
        self._cqt_check.setChecked(layout["use_cqt"])
        self._sl(self._row_bass_split).setValue(round(layout["bass_split"] * 100))
        self._sl(self._row_bass_hz).setValue(round(layout["bass_split_hz"]))
        self._sl(self._row_cqt_bpo).setValue(layout["bins_per_octave"])
        self._loading = False
        self._update_freq_ui(cqt=layout["use_cqt"])
        return True

    # ── Load / write selected layer ──────────────────────────────
    def _load_layer_into_ui(self, layer: Layer | None):
        if layer is None:
            return
        self._loading = True

        # transform
        self._sl(self._row_pos_x).setValue(int(round(layer.x * 100)))
        self._sl(self._row_pos_y).setValue(int(round(layer.y * 100)))
        self._sl(self._row_scale).setValue(round(layer.scale * 100))
        self._sl(self._row_opacity).setValue(round(layer.opacity * 100))
        self._combo_blend.setCurrentIndex(0 if layer.blend_mode == BLEND_ADDITIVE else 1)
        self._chk_transparent.setChecked(layer.transparent)

        # viz + palette
        self._combo_viz.setCurrentText(layer.mode_name())
        # Migrate a layer/preset that still names a removed built-in palette → "Défaut".
        if layer.palette_name not in (_PAL_DEFAULT, _PERSO_AMP, _PERSO_FREQ):
            layer.palette_name = _PAL_DEFAULT
        self._custom_palette_amp  = [list(c) for c in layer.palette] if layer.palette_name == _PERSO_AMP else self._custom_palette_amp
        self._custom_palette_freq = [list(c) for c in layer.palette] if layer.palette_name == _PERSO_FREQ else self._custom_palette_freq
        self._refresh_pal_buttons(self._amp_buttons, self._custom_palette_amp)
        self._refresh_pal_buttons(self._freq_buttons, self._custom_palette_freq)
        idx = self._combo_palette.findText(layer.palette_name)
        self._combo_palette.setCurrentIndex(idx if idx >= 0 else 0)

        # generic
        self._sl(self._row_bars).setValue(layer.num_bars)
        self._sl(self._row_height).setValue(round(layer.max_bar_height * 100))
        self._sl(self._row_pulse).setValue(round(layer.pulse_intensity * 100))
        self._sl(self._row_sensitivity).setValue(round(layer.sensitivity * 100))
        self._sl(self._row_rotation).setValue(round(math.degrees(layer.rotation)))
        self._sl(self._row_symmetry).setValue(layer.symmetry)
        self._sl(self._row_polar).setValue(round(layer.polar * 100))
        self._sl(self._row_polar_reps).setValue(layer.polar_reps)
        self._chk_polar_log.setChecked(layer.polar_log)
        self._sl(self._row_polar_kick).setValue(round(layer.polar_kick * 100))
        self._sl(self._row_polar_rot).setValue(int(round(layer.polar_rot * 360)))
        self._sl(self._row_hue).setValue(round(layer.hue * 100))
        self._sl(self._row_band_low).setValue(round(layer.band_gain_low * 100))
        self._sl(self._row_band_mid).setValue(round(layer.band_gain_mid * 100))
        self._sl(self._row_band_high).setValue(round(layer.band_gain_high * 100))
        self._sl(self._row_band_lo_hz).setValue(int(layer.band_lo_hz))
        self._sl(self._row_band_hi_hz).setValue(int(layer.band_hi_hz))
        for _e in self._auto_rows:                 # reflect this layer's LFOs
            if not _e["bg"]:
                self._refresh_lfo_row(_e, layer)
        self._chk_mirror.setChecked(layer.mirror)

        # halo
        self._sl(self._row_hs_r_base).setValue(round(layer.halo_r_base * 100))
        self._sl(self._row_hs_amplitude).setValue(round(layer.halo_amplitude * 100))
        self._sl(self._row_hs_points).setValue(layer.halo_n_points)
        self._sl(self._row_hs_glow).setValue(layer.halo_glow_layers)
        self._sl(self._row_hs_decay).setValue(round(layer.halo_smoothing_decay * 100))
        self._sl(self._row_hs_fill).setValue(round(layer.halo_fill_opacity * 100))
        self._core_color = list(layer.core_color)
        self._combo_core.setCurrentIndex(layer.core_mode)
        self._refresh_core_ui()
        self._sl(self._row_core_mix).setValue(round(layer.core_mix * 100))
        self._sl(self._row_view_zoom).setValue(round(layer.view_zoom * 100))
        self._combo_delay.setCurrentIndex(layer.delay_mode)
        self._sl(self._row_delay).setValue(round(layer.delay_ms))
        self._sl(self._row_delay_radial).setValue(round(layer.delay_radial_ms))
        self._combo_ctr_fit.setCurrentIndex(layer.center_fit)
        self._sl(self._row_ctr_x).setValue(round(layer.center_x * 100))
        self._sl(self._row_ctr_y).setValue(round(layer.center_y * 100))
        self._sl(self._row_ctr_zoom).setValue(round(layer.center_zoom * 100))
        self._sl(self._row_hs_gap).setValue(round(layer.halo_spline_gap * 100))
        self._sl(self._row_hs_pixel).setValue(layer.halo_pixel_size)
        self._sl(self._row_pk_cut).setValue(int(layer.peak_cut_db))
        self._sl(self._row_pk_max).setValue(layer.peak_max)
        self._sl(self._row_pk_width).setValue(round(layer.peak_width * 1000))
        self._sl(self._row_pk_release).setValue(round(layer.peak_release * 1000))
        self._sl(self._row_pk_fmin).setValue(layer.peak_freq_min)
        self._sl(self._row_pk_fmax).setValue(layer.peak_freq_max)
        self._chk_pk_mirror.setChecked(layer.peak_mirror)
        self._sl(self._row_pk_glide).setValue(round(layer.peak_glide * 1000))
        self._sl(self._row_pk_tilt).setValue(int(layer.peak_tilt))
        self._sl(self._row_pk_hold).setValue(round(layer.peak_hold * 1000))
        self._sl(self._row_pk_merge).setValue(round(layer.peak_merge * 10))

        # tunnel
        self._combo_tunnel_sides.setCurrentText(str(layer.tunnel_sides))
        self._combo_tunnel_kick_mode.setCurrentIndex(layer.tunnel_kick_mode)
        self._sl(self._row_tunnel_kick_freq_lo).setValue(layer.tunnel_kick_freq_lo)
        self._sl(self._row_tunnel_kick_freq_hi).setValue(layer.tunnel_kick_freq_hi)
        self._sl(self._row_tunnel_kick_threshold).setValue(round(layer.tunnel_kick_threshold * 100))
        self._sl(self._row_tunnel_kick_cooldown).setValue(layer.tunnel_kick_cooldown)
        self._sl(self._row_tunnel_rings).setValue(layer.tunnel_rings)
        self._sl(self._row_tunnel_speed).setValue(round(layer.tunnel_speed * 100))
        self._sl(self._row_tunnel_kick_zoom).setValue(round(layer.tunnel_kick_zoom * 100))
        self._sl(self._row_tunnel_chroma).setValue(round(layer.tunnel_chroma * 100))
        self._sl(self._row_tunnel_kick_sens).setValue(round(layer.tunnel_kick_sensitivity * 100))
        self._sl(self._row_tunnel_bass_speed).setValue(round(layer.tunnel_bass_speed * 100))

        # nuclear shockwave
        self._sl(self._row_nuke_thresh).setValue(int(round(layer.nuke_kick_threshold * 1000)))
        self._sl(self._row_nuke_speed).setValue(round(layer.nuke_speed * 100))
        self._sl(self._row_nuke_life).setValue(round(layer.nuke_life * 10))
        self._sl(self._row_nuke_width).setValue(round(layer.nuke_width * 100))
        self._sl(self._row_nuke_flash).setValue(round(layer.nuke_flash * 100))
        self._sl(self._row_nuke_bg).setValue(round(layer.nuke_bg * 100))

        # void pull
        self._sl(self._row_void_speed).setValue(round(layer.void_speed * 100))
        self._sl(self._row_void_pull).setValue(round(layer.void_pull * 100))
        self._sl(self._row_void_rays).setValue(round(layer.void_rays * 100))
        self._sl(self._row_void_arms).setValue(layer.void_arms)

        # psy global + per-mode
        self._sl(self._row_psy_speed).setValue(round(layer.psy_speed * 100))
        self._sl(self._row_psy_sat).setValue(round(layer.psy_sat * 100))
        self._sl(self._row_myc_growth).setValue(round(layer.myc_growth * 100))
        self._sl(self._row_myc_density).setValue(round(layer.myc_density * 100))
        self._sl(self._row_myc_warp).setValue(round(layer.myc_warp * 100))
        self._sl(self._row_myc_branch).setValue(int(round(layer.myc_branch * 1000)))
        self._sl(self._row_myc_spore).setValue(round(layer.myc_spore * 100))
        self._sl(self._row_jul_zoom).setValue(round(layer.jul_zoom * 100))
        self._sl(self._row_jul_breathe).setValue(round(layer.jul_breathe * 100))
        self._sl(self._row_jul_glow).setValue(round(layer.jul_glow * 100))
        self._sl(self._row_jul_rotate).setValue(int(round(layer.jul_rotate * 1000)))
        self._sl(self._row_jul_morph).setValue(int(round(layer.jul_morph * 1000)))
        self._chk_jul_invert.setChecked(bool(layer.jul_invert))
        self._sl(self._row_eye_pupil).setValue(round(layer.eye_pupil * 100))
        self._sl(self._row_eye_iris).setValue(round(layer.eye_iris * 100))
        self._sl(self._row_eye_crypts).setValue(int(layer.eye_crypts))
        self._sl(self._row_eye_undul).setValue(round(layer.eye_undul * 100))
        self._sl(self._row_eye_warp).setValue(round(layer.eye_warp * 100))
        self._sl(self._row_eye_slit).setValue(round(layer.eye_slit * 100))
        self._sl(self._row_eye_scan_speed).setValue(round(layer.eye_scan_speed * 100))
        self._sl(self._row_eye_scan_amp).setValue(round(layer.eye_scan_amp * 100))
        self._sl(self._row_eye_dilate).setValue(round(layer.eye_dilate * 100))
        self._sl(self._row_eye_blink).setValue(round(layer.eye_blink * 100))
        self._chk_eye_veins.setChecked(bool(layer.eye_fx_veins))
        self._chk_eye_noise.setChecked(bool(layer.eye_fx_noise))
        self._chk_eye_eyes.setChecked(bool(layer.eye_fx_eyes))
        self._chk_eye_holo.setChecked(bool(layer.eye_fx_holo))
        self._sl(self._row_swp_scale).setValue(int(round(layer.swp_scale * 10)))
        self._sl(self._row_swp_mutate).setValue(round(layer.swp_mutate * 100))
        self._sl(self._row_swp_turing).setValue(round(layer.swp_turing * 100))
        self._sl(self._row_swp_glow).setValue(round(layer.swp_glow * 100))
        self._sl(self._row_swp_flow).setValue(int(round(layer.swp_flow * 1000)))

        # tempo-driven modes
        i = self._combo_beat_speed.findData(float(layer.beat_speed))
        self._combo_beat_speed.setCurrentIndex(max(i, 0))
        for name, (row, p) in self._beat_rows.items():
            self._sl(row).setValue(round(getattr(layer, name) * p.div))
        for name, cb in self._beat_srcs.items():
            cb.setCurrentIndex(getattr(layer, name))

        # flash
        self._chk_flash.setChecked(layer.flash)
        self._sl(self._row_flash_intensity).setValue(round(layer.flash_intensity * 100))

        self._loading = False
        self._update_ui_for_viz(layer.mode)
        self._update_tunnel_kick_visibility()
        self._set_row_visible(self._row_flash_intensity, layer.flash)

    def _write_ui_to_layer(self, layer: Layer):
        layer.x = self._sl(self._row_pos_x).value() / 100
        layer.y = self._sl(self._row_pos_y).value() / 100
        layer.scale = self._sl(self._row_scale).value() / 100
        layer.opacity = self._sl(self._row_opacity).value() / 100
        layer.blend_mode = BLEND_ADDITIVE if self._combo_blend.currentIndex() == 0 else BLEND_NORMAL
        layer.transparent = self._chk_transparent.isChecked()
        layer.mode = VIZ_TYPES[self._combo_viz.currentText()]
        layer.name = layer.mode_name()
        layer.palette = self._current_palette()
        layer.palette_name = self._combo_palette.currentText()
        layer.pal_mode = self._current_pal_mode()
        layer.num_bars = self._sl(self._row_bars).value()
        layer.max_bar_height = self._sl(self._row_height).value() / 100
        layer.pulse_intensity = self._sl(self._row_pulse).value() / 100
        layer.sensitivity = self._sl(self._row_sensitivity).value() / 100
        layer.rotation = math.radians(self._sl(self._row_rotation).value())
        layer.symmetry = self._sl(self._row_symmetry).value()
        layer.polar = self._sl(self._row_polar).value() / 100
        layer.polar_reps = self._sl(self._row_polar_reps).value()
        layer.polar_log = self._chk_polar_log.isChecked()
        layer.polar_kick = self._sl(self._row_polar_kick).value() / 100
        layer.polar_rot = self._sl(self._row_polar_rot).value() / 360
        layer.hue = self._sl(self._row_hue).value() / 100
        layer.band_gain_low = self._sl(self._row_band_low).value() / 100
        layer.band_gain_mid = self._sl(self._row_band_mid).value() / 100
        layer.band_gain_high = self._sl(self._row_band_high).value() / 100
        layer.band_lo_hz = self._sl(self._row_band_lo_hz).value()
        layer.band_hi_hz = self._sl(self._row_band_hi_hz).value()
        layer.mirror = self._chk_mirror.isChecked()
        layer.halo_r_base = self._sl(self._row_hs_r_base).value() / 100
        layer.halo_amplitude = self._sl(self._row_hs_amplitude).value() / 100
        layer.halo_n_points = self._sl(self._row_hs_points).value()
        layer.halo_glow_layers = self._sl(self._row_hs_glow).value()
        layer.halo_smoothing_decay = self._sl(self._row_hs_decay).value() / 100
        layer.halo_fill_opacity = self._sl(self._row_hs_fill).value() / 100
        layer.core_mode = self._combo_core.currentIndex()
        layer.core_color = list(self._core_color)
        layer.core_mix = self._sl(self._row_core_mix).value() / 100
        layer.view_zoom = self._sl(self._row_view_zoom).value() / 100
        layer.delay_mode = self._combo_delay.currentIndex()
        layer.delay_ms = float(self._sl(self._row_delay).value())
        layer.delay_radial_ms = float(self._sl(self._row_delay_radial).value())
        layer.center_fit = self._combo_ctr_fit.currentIndex()
        layer.center_x = self._sl(self._row_ctr_x).value() / 100
        layer.center_y = self._sl(self._row_ctr_y).value() / 100
        layer.center_zoom = self._sl(self._row_ctr_zoom).value() / 100
        layer.halo_spline_gap = self._sl(self._row_hs_gap).value() / 100
        layer.halo_pixel_size = self._sl(self._row_hs_pixel).value()
        layer.peak_cut_db = float(self._sl(self._row_pk_cut).value())
        layer.peak_max = self._sl(self._row_pk_max).value()
        layer.peak_width = self._sl(self._row_pk_width).value() / 1000
        layer.peak_release = self._sl(self._row_pk_release).value() / 1000
        layer.peak_freq_min = self._sl(self._row_pk_fmin).value()
        layer.peak_freq_max = self._sl(self._row_pk_fmax).value()
        layer.peak_mirror = self._chk_pk_mirror.isChecked()
        layer.peak_glide = self._sl(self._row_pk_glide).value() / 1000
        layer.peak_tilt = float(self._sl(self._row_pk_tilt).value())
        layer.peak_hold = self._sl(self._row_pk_hold).value() / 1000
        layer.peak_merge = self._sl(self._row_pk_merge).value() / 10
        layer.tunnel_sides = int(self._combo_tunnel_sides.currentText())
        layer.tunnel_kick_mode = self._combo_tunnel_kick_mode.currentIndex()
        layer.tunnel_kick_freq_lo = self._sl(self._row_tunnel_kick_freq_lo).value()
        layer.tunnel_kick_freq_hi = self._sl(self._row_tunnel_kick_freq_hi).value()
        layer.tunnel_kick_threshold = self._sl(self._row_tunnel_kick_threshold).value() / 100.0
        layer.tunnel_kick_cooldown = self._sl(self._row_tunnel_kick_cooldown).value()
        layer.tunnel_rings = self._sl(self._row_tunnel_rings).value()
        layer.tunnel_speed = self._sl(self._row_tunnel_speed).value() / 100
        layer.tunnel_kick_zoom = self._sl(self._row_tunnel_kick_zoom).value() / 100
        layer.tunnel_chroma = self._sl(self._row_tunnel_chroma).value() / 100
        layer.tunnel_kick_sensitivity = self._sl(self._row_tunnel_kick_sens).value() / 100
        layer.tunnel_bass_speed = self._sl(self._row_tunnel_bass_speed).value() / 100
        layer.nuke_kick_threshold = self._sl(self._row_nuke_thresh).value() / 1000.0
        layer.nuke_speed = self._sl(self._row_nuke_speed).value() / 100
        layer.nuke_life = self._sl(self._row_nuke_life).value() / 10
        layer.nuke_width = self._sl(self._row_nuke_width).value() / 100
        layer.nuke_flash = self._sl(self._row_nuke_flash).value() / 100
        layer.nuke_bg = self._sl(self._row_nuke_bg).value() / 100
        layer.void_speed = self._sl(self._row_void_speed).value() / 100
        layer.void_pull = self._sl(self._row_void_pull).value() / 100
        layer.void_rays = self._sl(self._row_void_rays).value() / 100
        layer.void_arms = self._sl(self._row_void_arms).value()
        layer.psy_speed = self._sl(self._row_psy_speed).value() / 100
        layer.psy_sat = self._sl(self._row_psy_sat).value() / 100
        layer.myc_growth = self._sl(self._row_myc_growth).value() / 100
        layer.myc_density = self._sl(self._row_myc_density).value() / 100
        layer.myc_warp = self._sl(self._row_myc_warp).value() / 100
        layer.myc_branch = self._sl(self._row_myc_branch).value() / 1000
        layer.myc_spore = self._sl(self._row_myc_spore).value() / 100
        layer.jul_zoom = self._sl(self._row_jul_zoom).value() / 100
        layer.jul_breathe = self._sl(self._row_jul_breathe).value() / 100
        layer.jul_glow = self._sl(self._row_jul_glow).value() / 100
        layer.jul_rotate = self._sl(self._row_jul_rotate).value() / 1000
        layer.jul_morph = self._sl(self._row_jul_morph).value() / 1000
        layer.jul_invert = 1 if self._chk_jul_invert.isChecked() else 0
        layer.eye_pupil = self._sl(self._row_eye_pupil).value() / 100
        layer.eye_iris = self._sl(self._row_eye_iris).value() / 100
        layer.eye_crypts = self._sl(self._row_eye_crypts).value()
        layer.eye_undul = self._sl(self._row_eye_undul).value() / 100
        layer.eye_warp = self._sl(self._row_eye_warp).value() / 100
        layer.eye_slit = self._sl(self._row_eye_slit).value() / 100
        layer.eye_scan_speed = self._sl(self._row_eye_scan_speed).value() / 100
        layer.eye_scan_amp = self._sl(self._row_eye_scan_amp).value() / 100
        layer.eye_dilate = self._sl(self._row_eye_dilate).value() / 100
        layer.eye_blink = self._sl(self._row_eye_blink).value() / 100
        layer.eye_fx_veins = 1 if self._chk_eye_veins.isChecked() else 0
        layer.eye_fx_noise = 1 if self._chk_eye_noise.isChecked() else 0
        layer.eye_fx_eyes = 1 if self._chk_eye_eyes.isChecked() else 0
        layer.eye_fx_holo = 1 if self._chk_eye_holo.isChecked() else 0
        layer.swp_scale = self._sl(self._row_swp_scale).value() / 10
        layer.swp_mutate = self._sl(self._row_swp_mutate).value() / 100
        layer.swp_turing = self._sl(self._row_swp_turing).value() / 100
        layer.swp_glow = self._sl(self._row_swp_glow).value() / 100
        layer.swp_flow = self._sl(self._row_swp_flow).value() / 1000
        layer.beat_speed = float(self._combo_beat_speed.currentData())
        for name, (row, p) in self._beat_rows.items():
            v = self._sl(row).value()
            setattr(layer, name, v if p.div == 1 else v / p.div)
        for name, cb in self._beat_srcs.items():
            setattr(layer, name, cb.currentIndex())
        layer.flash = self._chk_flash.isChecked()
        layer.flash_intensity = self._sl(self._row_flash_intensity).value() / 100

    # ── Visibility helpers ───────────────────────────────────────
    def _update_freq_ui(self, cqt: bool):
        self._set_row_visible(self._row_bass_split, not cqt)
        self._set_row_visible(self._row_bass_hz,    not cqt)
        self._set_row_visible(self._row_cqt_bpo,    cqt)

    def _update_tunnel_kick_visibility(self):
        advanced = self._combo_tunnel_kick_mode.currentIndex() in (2, 3)
        self._set_row_visible(self._row_tunnel_kick_freq_lo,   advanced)
        self._set_row_visible(self._row_tunnel_kick_freq_hi,   advanced)
        self._set_row_visible(self._row_tunnel_kick_threshold, advanced)
        self._set_row_visible(self._row_tunnel_kick_cooldown,  advanced)

    def _update_ui_for_viz(self, viz_type: int):
        is_radial    = viz_type in _RADIAL_MODES
        has_rotation = viz_type in _ROTATION_MODES
        is_bar       = viz_type in _BAR_MODES
        has_height   = viz_type in _HEIGHT_MODES
        is_halo      = viz_type in _HALO_MODES
        is_halo_sine = viz_type in _HALO_SINE_MODES
        is_tunnel    = viz_type in _TUNNEL_MODES
        has_mirror   = viz_type in _MIRROR_MODES

        self._set_row_visible(self._row_bars,      is_bar)
        self._set_row_visible(self._row_height,    has_height)
        self._set_row_visible(self._row_pulse,     is_radial)
        self._set_row_visible(self._row_rotation,  has_rotation)
        self._center_group.setVisible(is_halo)
        self._delay_group.setVisible(viz_type not in (5, 7) and viz_type not in BEAT_MODES)
        self._halo_sine_group.setVisible(is_halo_sine)
        is_halo_circle = viz_type in (6, 16)
        self._peak_group.setVisible(viz_type in _PEAK_MODES)
        # Halo Peaks always uses 256 points and its own release → hide those rows
        self._set_row_visible(self._row_hs_points, viz_type != 16)
        self._set_row_visible(self._row_hs_decay,  viz_type != 16)
        self._set_row_visible(self._row_hs_r_base, is_halo_circle)
        self._set_row_visible(self._row_hs_gap,    is_halo_circle)
        self._set_row_visible(self._row_view_zoom, viz_type == 9)
        self._set_row_visible(self._row_hs_pixel,  is_halo_circle)
        self._tunnel_group.setVisible(is_tunnel)
        self._nuke_group.setVisible(viz_type in _NUKE_MODES)
        self._void_group.setVisible(viz_type in _VOID_MODES)
        self._band_group.setVisible(True)   # band gains reach every mode (via lbars)
        self._psy_group.setVisible(viz_type in _PSY_MODES)
        self._myc_group.setVisible(viz_type in _MYC_MODES)
        self._jul_group.setVisible(viz_type in _JUL_MODES)
        self._eye_group.setVisible(viz_type in _EYE_MODES)
        self._swp_group.setVisible(viz_type in _SWP_MODES)
        self._beat_group.setVisible(viz_type in BEAT_MODES)
        for mode, g in self._beat_groups.items():
            g.setVisible(mode == viz_type)
        self._chk_mirror.setVisible(has_mirror)
        pal_name = self._combo_palette.currentText()
        self._custom_amp_group.setVisible(pal_name == _PERSO_AMP)
        self._custom_freq_group.setVisible(pal_name == _PERSO_FREQ)

    # ── Accessors ────────────────────────────────────────────────
    def _sl(self, row): return row[0]

    def _current_palette(self):
        name = self._combo_palette.currentText()
        if name == _PERSO_AMP:
            return [list(c) for c in self._custom_palette_amp]
        if name == _PERSO_FREQ:
            return [list(c) for c in self._custom_palette_freq]
        # "Défaut" → the fixed built-in default palette
        return [list(c) for c in list(PALETTES.values())[0]]

    def _current_pal_mode(self) -> int:
        return 1 if self._combo_palette.currentText() == _PERSO_FREQ else 0

    def _refresh_pal_buttons(self, buttons: list, palette: list):
        for i, c in enumerate(palette):
            r, g, b = c[0], c[1], c[2]
            hex_col = "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))
            lum     = 0.299*r + 0.587*g + 0.114*b
            txt_col = "#000000" if lum > 0.5 else "#ffffff"
            buttons[i].setStyleSheet(
                f"background-color:{hex_col};color:{txt_col};border:none;padding:4px;")

    def _pick_amp_color(self, idx: int):
        c = self._custom_palette_amp[idx]
        initial = QColor(int(c[0]*255), int(c[1]*255), int(c[2]*255))
        col = QColorDialog.getColor(initial, self, f"Amplitude — stop {idx + 1}")
        if col.isValid():
            self._custom_palette_amp[idx] = [col.redF(), col.greenF(), col.blueF()]
            self._refresh_pal_buttons(self._amp_buttons, self._custom_palette_amp)
            self._on_params_changed()

    def _refresh_core_ui(self):
        mode = self._combo_core.currentIndex()
        self._btn_core.setVisible(mode == CORE_CUSTOM)
        self._refresh_pal_buttons([self._btn_core], [self._core_color])
        self._set_row_visible(self._row_core_mix, mode != CORE_GLOW)

    def _on_core_changed(self):
        self._refresh_core_ui()
        self._on_params_changed()

    def _pick_core_color(self):
        col = QColorDialog.getColor(QColor.fromRgbF(*self._core_color), self, "Couleur du cœur")
        if col.isValid():
            self._core_color = [col.redF(), col.greenF(), col.blueF()]
            self._refresh_core_ui()
            self._on_params_changed()

    def _pick_freq_color(self, idx: int):
        c = self._custom_palette_freq[idx]
        initial = QColor(int(c[0]*255), int(c[1]*255), int(c[2]*255))
        col = QColorDialog.getColor(initial, self, f"Fréquence — stop {idx + 1}")
        if col.isValid():
            self._custom_palette_freq[idx] = [col.redF(), col.greenF(), col.blueF()]
            self._refresh_pal_buttons(self._freq_buttons, self._custom_palette_freq)
            self._on_params_changed()

    def _on_palette_changed(self):
        pal_name = self._combo_palette.currentText()
        self._custom_amp_group.setVisible(pal_name == _PERSO_AMP)
        self._custom_freq_group.setVisible(pal_name == _PERSO_FREQ)
        self._on_params_changed()

    def _use_cqt(self) -> bool:
        return self._cqt_check.isChecked()

    def _make_fft(self, sr: int | None = None, fft_size: int | None = None) -> FFTProcessor:
        extra = {"fft_size": fft_size} if fft_size else {}
        return FFTProcessor(
            sr=sr or self._audio.sr,
            **extra,
            num_bars=self._analysis_bars(),
            smoothing_decay=self._sl(self._row_smooth).value() / 100,
            **self._freq_layout(),
        )

    # ── Slots ────────────────────────────────────────────────────
    def _open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Ouvrir audio", "", "Audio (*.wav *.flac *.mp3 *.ogg *.aiff)")
        if not path:
            return
        try:
            audio = AudioFile(path)
        except Exception as e:
            self._status.setText(f"Impossible de lire le fichier : {e}")
            return
        self._montage_flush()           # pending edits belong to the previous file
        self._unload_audio()
        self._audio  = audio
        self._fft    = self._make_fft()
        self._player = AudioPlayer(audio.samples, audio.sr)
        self._player.volume = self._volume
        self._player.muted  = self._muted
        self._vis_thread = VisualThread(audio, self._player, self._fft, self._preview_fps())
        self._vis_thread.frame_ready.connect(self._on_frame_ready)
        self._vis_thread.position_changed.connect(self._transport.set_position)
        self._vis_thread.ended.connect(self._on_playback_done)
        self._vis_thread.start()
        self._start_tempo_analysis(audio)
        self._montage_load_for(path, audio)
        self._file_label.setText(Path(path).name)
        self._transport.set_audio(audio.mono, audio.duration, Path(path).name)
        self._transport.set_enabled_audio(self._live is None)
        self._transport.set_playing(False)
        self._btn_export.setEnabled(True)
        self._status.setText(f"Durée : {self._audio.duration:.1f}s · {self._audio.sr} Hz")

    def _open_bg_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Image de fond", "", IMAGE_FILTER)
        if not path:
            return
        if not is_readable(path):
            self._status.setText(f"Image illisible : {Path(path).name}")
            return
        self._bg_image_path = path
        self._lm.bg.image_path = path
        self._bg_label.setText(Path(path).name)
        self._btn_bg_clear.setEnabled(True)
        self._each_view(lambda v: v.load_background(path))
        self._refresh_bg_item_label()

    def _clear_bg_image(self):
        self._bg_image_path = None
        self._lm.bg.image_path = None
        self._bg_label.setText("Aucune image")
        self._btn_bg_clear.setEnabled(False)
        self._each_view(lambda v: v.clear_background())
        self._refresh_bg_item_label()

    def _load_bg_into_ui(self):
        bg = self._lm.bg
        self._loading = True
        self._combo_bg_fit.setCurrentIndex(bg.fit)
        self._sl(self._row_bg_x).setValue(round(bg.x * 100))
        self._sl(self._row_bg_y).setValue(round(bg.y * 100))
        self._sl(self._row_bg_scale).setValue(round(bg.scale * 100))
        self._sl(self._row_bg_opacity).setValue(round(bg.opacity * 100))
        self._sl(self._row_bg_hue).setValue(round(bg.hue * 100))
        self._chk_bg_zoom.setChecked(bg.zoom_reactive)
        self._sl(self._row_bg_zoom_int).setValue(round(bg.zoom_intensity * 100))
        self._loading = False
        for e in self._auto_rows:
            if e["bg"]:
                self._refresh_lfo_row(e, bg)

    def _reset_bg_framing(self):
        bg = self._lm.bg
        bg.fit, bg.x, bg.y, bg.scale = FIT_COVER, 0.0, 0.0, 1.0
        for k in ("x", "y", "scale"):
            bg.lfo.pop(k, None)
        self._load_bg_into_ui()

    def _reset_center_framing(self):
        layer = self._lm.selected()
        if layer is None:
            return
        layer.center_fit, layer.center_x, layer.center_y = FIT_COVER, 0.0, 0.0
        layer.center_zoom = 1.0
        for k in ("center_x", "center_y", "center_zoom"):
            layer.lfo.pop(k, None)
        self._load_layer_into_ui(layer)

    def _on_bg_changed(self):
        if self._loading:
            return
        self._lm.bg.fit = self._combo_bg_fit.currentIndex()
        self._lm.bg.x = self._sl(self._row_bg_x).value() / 100
        self._lm.bg.y = self._sl(self._row_bg_y).value() / 100
        self._lm.bg.scale = self._sl(self._row_bg_scale).value() / 100
        self._lm.bg.hue = self._sl(self._row_bg_hue).value() / 100
        self._lm.bg.opacity = self._sl(self._row_bg_opacity).value() / 100
        self._lm.bg.zoom_reactive = self._chk_bg_zoom.isChecked()
        self._lm.bg.zoom_intensity = self._sl(self._row_bg_zoom_int).value() / 100

    def _open_center_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Image centre", "", IMAGE_FILTER)
        if not path:
            return
        if not is_readable(path):
            self._status.setText(f"Image illisible : {Path(path).name}")
            return
        self._center_image_path = path
        self._center_label.setText(Path(path).name)
        self._btn_ctr_clear.setEnabled(True)
        self._each_view(lambda v: v.load_center_image(path))

    def _clear_center_image(self):
        self._center_image_path = None
        self._center_label.setText("Aucune image")
        self._btn_ctr_clear.setEnabled(False)
        self._each_view(lambda v: v.clear_center_image())

    def _on_viz_changed(self):
        if self._loading:
            return
        self._update_ui_for_viz(VIZ_TYPES[self._combo_viz.currentText()])
        self._on_params_changed()
        self._refresh_selected_item_label()

    def _analysis_bars(self) -> int:
        """256 analysis bands, or 512 while some layer draws more than 256 bars — real
        bands rather than interpolated ones, without changing the look of the others."""
        most = max((l.num_bars for l in self._lm.layers), default=0)
        return FFT_ANALYSIS_BARS_MAX if most > FFT_ANALYSIS_BARS else FFT_ANALYSIS_BARS

    def _on_params_changed(self):
        if self._loading:
            return
        layer = self._lm.selected()
        if layer is not None:
            self._write_ui_to_layer(layer)
        current = self._live_fft or self._fft
        if current is not None and current.num_bars != self._analysis_bars():
            self._rebuild_fft()         # file and / or live analysis

    def _on_global_smoothing_changed(self):
        if self._loading:
            return
        for fft in (self._fft, self._live_fft):
            if fft:
                fft.smoothing_decay = self._sl(self._row_smooth).value() / 100

    def _on_freq_mode_changed(self):
        self._update_freq_ui(cqt=self._use_cqt())
        self._on_freq_changed()

    def _on_freq_changed(self):
        if self._loading:
            return
        self._user_freq = self._freq_layout()
        self._rebuild_fft()

    def _rebuild_fft(self):
        if self._live is not None:
            self._live_fft = self._make_live_fft()
        if self._audio:
            new_fft = self._make_fft()
            if self._vis_thread is not None:
                self._vis_thread.update_fft(new_fft)
            self._fft = new_fft

    def _on_tunnel_kick_mode_changed(self):
        self._update_tunnel_kick_visibility()
        self._on_params_changed()

    # ── Transport ────────────────────────────────────────────────
    def _build_transport(self) -> TransportBar:
        t = TransportBar()
        t.open_requested.connect(self._open_file)
        t.play_pause.connect(self._toggle_playback)
        t.stop.connect(self._transport_stop)
        t.skip.connect(self._skip)
        t.seek.connect(self._seek_to)
        t.volume_changed.connect(self._on_volume_changed)
        t.mute_toggled.connect(self._on_mute_toggled)
        self._transport = t
        # Window-wide shortcuts. Text fields keep Space/letters for typing (Qt lets
        # them override shortcuts); transport buttons take no focus, so Space never
        # "clicks" whatever button was pressed last.
        for keys, slot in (
            (Qt.Key_Space, self._toggle_playback),
            (QKeySequence("Ctrl+Left"), lambda: self._skip(-10.0)),
            (QKeySequence("Ctrl+Right"), lambda: self._skip(10.0)),
            (Qt.Key_Home, lambda: self._seek_to(0.0)),
            (Qt.Key_M, t.toggle_mute),
            (QKeySequence.Open, self._open_file),
        ):
            QShortcut(QKeySequence(keys), self, activated=slot)
        return t

    def _start_tempo_analysis(self, audio: AudioFile):
        CLOCK.clear_file()
        self._chk_file_tempo.setEnabled(False)
        self._chk_file_tempo.setText("Suivre le tempo du fichier (analyse…)")
        self._transport.wave.set_sections([])
        th = TempoAnalysisThread(audio, audio.mono, audio.sr)
        th.done.connect(self._on_tempo_analyzed)
        th.finished.connect(lambda: self._tempo_threads.remove(th))
        self._tempo_threads.append(th)
        th.start()

    def _on_tempo_analyzed(self, token, tempo_map):
        if token is not self._audio:            # a newer file was loaded meanwhile
            return
        if tempo_map is None:
            self._chk_file_tempo.setText("Suivre le tempo du fichier (pas de tempo trouvé)")
            return
        player = self._player
        CLOCK.set_file(tempo_map, lambda: player.position())
        CLOCK.file_enabled = self._chk_file_tempo.isChecked() and self._live is None
        self._chk_file_tempo.setEnabled(self._live is None)
        self._chk_file_tempo.setText(f"Suivre le tempo du fichier · {tempo_map.summary()}")
        self._transport.wave.set_sections([(s.start, s.bpm) for s in tempo_map.sections])
        self._mview.set_tempo_map(tempo_map)

    def _on_file_tempo_toggled(self, on: bool):
        CLOCK.file_enabled = on and self._live is None

    def _aspect(self) -> float | None:
        return FORMATS[self._combo_format.currentText()]

    def _refresh_res_labels(self):
        for i in range(self._combo_res.count()):
            r = self._combo_res.itemData(i)
            w, h = export_size(r, self._aspect())
            self._combo_res.setItemText(i, f"{r} · {w}×{h}")

    def _on_format_changed(self, txt: str):
        QSettings().setValue("output/format", txt)
        self._refresh_res_labels()
        self._each_view(lambda v: v.set_aspect(self._aspect()))

    def _preview_fps(self) -> int:
        return int(self._combo_preview_fps.currentText().split()[0])

    def _on_preview_fps_changed(self, _txt: str):
        fps = self._preview_fps()
        QSettings().setValue("perf/preview_fps", self._combo_preview_fps.currentText())
        self._preview.set_target_fps(fps)
        if self._vis_thread is not None:
            self._vis_thread.set_fps(fps)

    def _update_preview_stats(self):
        if self._output is not None or self._preview._paused:
            return
        fps = self._preview.fps
        txt = (f"Preview : {fps:.0f} i/s · rendu {self._preview.render_ms:.1f} ms"
               if fps else "Échap : fermer · F / double-clic : plein écran")
        if self._player is not None and self._player.xruns:
            txt += f" · audio : {self._player.xruns} coupure{'s' if self._player.xruns > 1 else ''}"
        if txt != self._out_status.text():
            self._out_status.setText(txt)

    def _unload_audio(self):
        CLOCK.clear_file()
        if self._vis_thread is not None:
            self._vis_thread.stop()
            self._vis_thread.wait(_THREAD_STOP_TIMEOUT_MS)
            self._vis_thread = None
        if self._player is not None:
            self._player.close()
            self._player = None

    def _on_volume_changed(self, vol: float):
        self._volume = vol
        if self._player is not None:
            self._player.volume = vol       # read by the audio callback: instant, no restart

    def _on_mute_toggled(self, on: bool):
        self._muted = on
        if self._player is not None:
            self._player.muted = on

    def _seek_to(self, sec: float):
        if self._player is None or self._live is not None:
            return
        self._player.seek(sec)
        self._transport.set_position(self._player.position())
        self._mview.set_playhead(self._player.position())
        self._montage_dirty = True
        if self._vis_thread is not None:
            self._vis_thread.request_refresh()

    def _skip(self, delta: float):
        if self._player is not None:
            self._seek_to(self._player.position() + delta)

    def _toggle_playback(self):
        if self._player is None or self._live is not None:
            return
        if self._player.playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self):
        if self._player is None:
            return
        try:
            self._player.play()
        except Exception as e:      # PortAudio raises plain Exceptions on open
            self._status.setText(f"Lecture impossible : sortie audio indisponible ({e})")
            return
        self._transport.set_playing(True)

    def _stop_playback(self):
        """Pause: keeps the position (export, live and close use it too)."""
        if self._player is not None:
            self._player.pause()
        self._transport.set_playing(False)

    def _transport_stop(self):
        self._stop_playback()
        self._seek_to(0.0)

    def _on_playback_done(self):
        self._transport.set_playing(False)
        self._seek_to(0.0)

    def _start_export(self):
        if not self._audio:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Dossier de sortie")
        if not out_dir:
            return

        self._stop_playback()
        self._btn_export.setEnabled(False)
        self._progress.setVisible(True)
        self._progress.setValue(0)
        self._status.setText("Export en cours…")

        sequence = self._export_sequence()
        # A timeline applies its presets' own layouts; the others use the manual one.
        freq = (self._user_freq if sequence else None) or self._freq_layout()
        worker = ExportWorker(
            audio=self._audio,
            layer_manager=copy.deepcopy(self._lm),
            output_dir=out_dir,
            resolution=self._combo_res.currentData(),
            fps=int(self._combo_fps.currentText()),
            smoothing_decay=self._sl(self._row_smooth).value() / 100,
            **freq,
            bg_image_path=self._bg_image_path,
            center_image_path=self._center_image_path,
            sequence=sequence,
            aspect=self._aspect(),
        )
        self._export_thread = QThread()
        worker.moveToThread(self._export_thread)
        self._export_thread.started.connect(worker.run)
        worker.progress.connect(self._on_export_progress)
        worker.finished.connect(self._on_export_done)
        worker.error.connect(self._on_export_error)
        worker.finished.connect(self._export_thread.quit)
        worker.error.connect(self._export_thread.quit)
        self._export_worker = worker
        self._export_thread.start()

    def _on_export_progress(self, cur, total):
        self._progress.setMaximum(total)
        self._progress.setValue(cur)

    def _on_export_done(self, path):
        self._progress.setVisible(False)
        self._btn_export.setEnabled(True)
        self._status.setText(f"Export terminé :\n{path}")

    def _on_export_error(self, msg):
        self._progress.setVisible(False)
        self._btn_export.setEnabled(True)
        self._status.setText(f"Erreur export :\n{msg}")

    # ── Live input ───────────────────────────────────────────────
    def _refresh_live_sources(self):
        current = self._combo_live_src.currentData()
        sources, idx = list_sources()
        self._combo_live_src.blockSignals(True)
        self._combo_live_src.clear()
        for src in sources:
            self._combo_live_src.addItem(src.label, src)
        keep = next((i for i, s in enumerate(sources) if s == current), idx)
        self._combo_live_src.setCurrentIndex(keep)
        self._combo_live_src.blockSignals(False)
        self._btn_live.setEnabled(bool(sources))

    def _make_live_fft(self) -> FFTProcessor:
        return self._make_fft(sr=LIVE_SR,
                              fft_size=LIVE_FFT_SIZES[self._combo_live_fft.currentText()])

    def _live_compute(self):
        self._live_last = self._live_fft.process(self._live.latest(self._live_fft.fft_size))
        return self._live_last

    def _live_cached(self):
        return self._live_last if self._live_last is not None else self._live_compute()

    def _wire_live_feed(self):
        """One analysis per frame: the output window (vsync-paced) runs it when open and
        the preview reuses the result — two analyses per frame would double the decay."""
        self._live_last = None
        if self._live is None:
            self._each_view(lambda v: v.set_audio_provider(None))
        elif self._output is not None:
            self._output.set_audio_provider(self._live_compute)
            self._preview.set_audio_provider(self._live_cached)
        else:
            self._preview.set_audio_provider(self._live_compute)

    def _toggle_live(self, on: bool):
        if on:
            self._start_live()
        else:
            self._stop_live()

    def _start_live(self):
        src = self._combo_live_src.currentData()
        if src is None:
            self._btn_live.setChecked(False)
            return
        self._stop_playback()
        live = LiveInput(src)
        try:
            live.start()
        except Exception as e:      # PortAudio raises plain Exceptions on open
            self._status.setText(f"Live : impossible d'ouvrir la source ({e})")
            self._btn_live.blockSignals(True)
            self._btn_live.setChecked(False)
            self._btn_live.blockSignals(False)
            return
        self._live = live
        self._live_fft = self._make_live_fft()
        self._wire_live_feed()
        self._btn_live.setText("■ Live")
        self._stop_playback()
        self._transport.set_enabled_audio(False)
        CLOCK.file_enabled = False
        self._tabs.setCurrentIndex(1)
        self._chk_file_tempo.setEnabled(False)
        self._live_meter.setVisible(True)
        self._live_timer.start(100)
        self._update_live_status()

    def _stop_live(self):
        self._live_timer.stop()
        if self._live is not None:
            self._live.stop()
            self._live = None
        self._wire_live_feed()
        self._live_fft = None
        self._btn_live.setText("● Live")
        self._transport.set_enabled_audio(self._audio is not None)
        CLOCK.file_enabled = self._chk_file_tempo.isChecked()
        self._chk_file_tempo.setEnabled(CLOCK.file_map is not None)
        self._live_meter.setVisible(False)
        self._status.setText("")

    def _on_live_settings_changed(self):
        if self._live is not None:      # apply by reopening on the new source / window
            self._stop_live()
            self._btn_live.blockSignals(True)
            self._btn_live.setChecked(True)
            self._btn_live.blockSignals(False)
            self._start_live()

    def _update_live_status(self):
        if self._live is None:
            return
        db = 20.0 * math.log10(max(self._live.peak, 1e-6))
        self._live_meter.setValue(int(max(0.0, db + 60.0)))
        in_ms = self._live.input_latency * 1000
        fft_ms = self._live_fft.fft_size / 2 / LIVE_SR * 1000
        self._status.setText(f"Live · entrée {in_ms:.0f} ms + analyse {fft_ms:.0f} ms")

    # ── Views (preview + optional output window) ─────────────────
    def _each_view(self, fn):
        fn(self._preview)
        if self._output is not None:
            fn(self._output)

    def _on_frame_ready(self, bars, pulse):
        self._each_view(lambda v: v.update_audio_data(bars, pulse))

    # ── Output window ────────────────────────────────────────────
    def _refresh_screens(self):
        current = self._combo_screen.currentData()
        screens = QGuiApplication.screens()
        primary = QGuiApplication.primaryScreen()
        self._combo_screen.clear()
        for scr in screens:
            g = scr.geometry()
            tag = " (principal)" if scr is primary else ""
            self._combo_screen.addItem(f"{scr.name()} · {g.width()}×{g.height()}{tag}",
                                       scr.name())
        names = [scr.name() for scr in screens]
        if current in names:
            idx = names.index(current)
        else:   # default: first screen that is not the one the UI lives on
            idx = next((i for i, scr in enumerate(screens) if scr is not primary), 0)
        self._combo_screen.setCurrentIndex(idx)

    def _toggle_output(self, on: bool):
        if on:
            self._open_output()
        elif self._output is not None:
            self._output.close()        # → _on_output_closed

    def _open_output(self):
        name = self._combo_screen.currentData()
        screen = next((s for s in QGuiApplication.screens() if s.name() == name),
                      QGuiApplication.primaryScreen())
        out = OutputWindow(self._lm, self._bg_image_path, self._center_image_path,
                           self._aspect())
        out.closed.connect(self._on_output_closed)
        out.setScreen(screen)
        g = screen.geometry()
        if self._chk_out_full.isChecked():
            out.setGeometry(g)
            out.showFullScreen()
        else:
            w, h = export_size("720p", self._aspect())
            out.resize(w, h)
            out.setPosition(g.x() + (g.width() - w) // 2, g.y() + (g.height() - h) // 2)
            out.show()
        self._output = out
        self._wire_live_feed()
        self._preview.set_paused(self._chk_out_pause_preview.isChecked())
        self._btn_output.setText("✕ Fermer la sortie")
        self._output_timer.start(500)

    def _on_output_closed(self):
        self._output = None
        self._preview.set_paused(False)
        self._output_timer.stop()
        self._wire_live_feed()
        self._btn_output.blockSignals(True)
        self._btn_output.setChecked(False)
        self._btn_output.blockSignals(False)
        self._btn_output.setText("⧉ Ouvrir la sortie")
        self._out_status.setText("Échap : fermer · F / double-clic : plein écran")

    def _update_output_status(self):
        if self._output is None:
            return
        w, h = self._output._canvas_rect()[2:]
        self._out_status.setText(f"{w}×{h} · {self._output.fps:.0f} i/s · "
                                 f"rendu {self._output.render_ms:.1f} ms")

    # ── Montage (presets placed on the file's waveform) ─────────
    def _build_montage(self) -> MontagePanel:
        panel = MontagePanel(self._montage)
        self._mpanel, self._mview = panel, panel.view
        v = panel.view
        v.preset_ok = lambda p: self._seq_preset(p) is not None
        v.seek_requested.connect(self._seek_to)
        v.edited.connect(self._on_montage_edited)
        v.clip_activated.connect(lambda c: self._preview_preset(c.preset))
        panel.library.preview_requested.connect(self._preview_preset)
        panel.btn_add.clicked.connect(self._montage_add_presets)
        panel.btn_clear.clicked.connect(self._montage_clear)
        panel.btn_open.clicked.connect(self._montage_open)
        panel.btn_save.clicked.connect(self._montage_save_as)
        self._montage_timer = QTimer(self)
        self._montage_timer.setTimerType(Qt.PreciseTimer)
        self._montage_timer.timeout.connect(self._montage_tick)
        self._montage_timer.start(10)
        self._montage_save_timer = QTimer(self)
        self._montage_save_timer.setSingleShot(True)
        self._montage_save_timer.timeout.connect(self._montage_autosave)
        return panel

    def _preload_images(self, preset_paths):
        """Decode + upload the presets' images now, not on the downbeat (a 4K PNG
        costs ~80 ms here, far more on a laptop: a visible freeze at each change)."""
        items = []
        for p in dict.fromkeys(preset_paths):
            pd = self._seq_cache.get(p)
            if pd is None:
                continue
            if pd.bg_path:
                items.append((pd.bg_path, "RGB"))
            if pd.center_path:
                items.append((pd.center_path, "RGBA"))
        if items:
            self._each_view(lambda v: v.preload_images(items))

    def _preview_preset(self, path: str):
        pd = self._seq_preset(path)
        if pd is not None:
            self._apply_preset_data(pd)
            self._montage_current = None

    def _montage_add_presets(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Ajouter des presets", "", "Preset JSON (*.json)")
        self._mpanel.library.add_paths([p for p in paths if self._seq_preset(p) is not None])

    def _montage_tick(self):
        """Apply the preset of the clip under the playhead (while playing, or once
        after a seek / an edit), and move the montage playhead."""
        if self._player is None or self._live is not None:
            return
        playing = self._player.playing
        self._montage_ticks += 1
        if playing and self._montage_ticks % 3 == 0:
            self._mview.set_playhead(self._player.position(), self._mpanel.chk_follow.isChecked())
        if not (playing or self._montage_dirty):
            return
        self._montage_dirty = False
        ci = self._montage.clip_at(self._player.position())
        clip = self._montage.clips[ci] if ci is not None else None
        if clip is not None and clip is not self._montage_current:
            pd = self._seq_preset(clip.preset)
            if pd is not None:
                self._apply_preset_data(pd, auto=True)
        if clip is not None:
            self._montage_current = clip
        self._update_montage_label()

    def _update_montage_label(self):
        n = len(self._montage.clips)
        cur = self._montage_current.name if self._montage_current else "—"
        txt = f"{n} bloc{'s' if n > 1 else ''} · en cours : {cur}" if n else \
              "Glisse un preset de la liste sur la forme d'onde"
        if txt != self._mpanel.lbl.text():
            self._mpanel.lbl.setText(txt)

    def _on_montage_edited(self):
        self._montage_current = None if self._montage_current not in self._montage.clips \
            else self._montage_current
        self._montage_dirty = True
        self._update_montage_label()
        self._montage_save_timer.start(800)
        self._preload_images([c.preset for c in self._montage.clips])

    @staticmethod
    def _montage_autosave_path(audio_path: str) -> Path:
        base = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation))
        import zlib
        key = zlib.crc32(str(Path(audio_path).resolve()).encode())
        return base / "montages" / f"{Path(audio_path).stem}_{key:08x}.json"

    def _montage_flush(self):
        """Write a pending autosave now. Must run while self._audio is still its file."""
        if self._montage_save_timer.isActive():
            self._montage_save_timer.stop()
            self._montage_autosave()

    def _montage_autosave(self):
        if self._audio is None:
            return
        try:
            self._montage.save(str(self._montage_autosave_path(str(self._audio.path))),
                               str(self._audio.path))
        except OSError as e:
            self._status.setText(f"Sauvegarde auto du montage impossible : {e}")

    def _montage_set(self, clips):
        self._montage.clips[:] = clips
        self._montage.sort()
        self._montage_current = None
        self._mview.selected = None
        self._montage_dirty = True
        self._mview.update()
        self._update_montage_label()

    def _montage_load_for(self, path: str, audio: AudioFile):
        self._mview.set_audio(audio.mono, audio.sr, audio.duration)
        clips = []
        auto = self._montage_autosave_path(path)
        if auto.exists():
            try:
                clips = Montage.load(str(auto)).clips
            except Exception:
                clips = []
        self._montage_set(clips)
        for c in clips:
            self._seq_preset(c.preset)
        self._preload_images([c.preset for c in clips])
        self._tabs.setCurrentIndex(0)

    def _montage_clear(self):
        if not self._montage.clips:
            return
        if QMessageBox.question(self, "Vider le montage",
                                "Retirer tous les blocs du montage ?") != QMessageBox.Yes:
            return
        self._montage_set([])
        self._on_montage_edited()

    def _montage_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir un montage", "",
                                              "Montage (*.montage.json *.json)")
        if not path:
            return
        try:
            m = Montage.load(path)
        except Exception as e:
            self._status.setText(f"Montage illisible : {e}")
            return
        self._montage_set([c for c in m.clips if self._seq_preset(c.preset)])
        self._on_montage_edited()

    def _montage_save_as(self):
        start = ""
        if self._audio is not None:
            start = str(self._audio.path.with_suffix(".montage.json"))
        path, _ = QFileDialog.getSaveFileName(self, "Sauver le montage", start,
                                              "Montage (*.montage.json)")
        if path:
            if not path.endswith(".json"):
                path += ".montage.json"
            self._montage.save(path, str(self._audio.path) if self._audio else None)

    # ── Preset timeline ──────────────────────────────────────────
    def _build_timeline_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        b_add = QPushButton("+ Preset…")
        b_add.setToolTip("Ajouter un ou plusieurs presets à la fin de la timeline")
        b_add.clicked.connect(self._seq_add)
        self._btn_seq_play = QPushButton("▶ Lecture")
        self._btn_seq_play.setCheckable(True)
        self._btn_seq_play.setToolTip("Démarre sur la prochaine mesure (temps 1)")
        self._btn_seq_play.toggled.connect(self._seq_toggle_play)
        b_next = QPushButton("⏭ Suivant")
        b_next.setToolTip("Bloc suivant à la prochaine mesure")
        b_next.clicked.connect(lambda: self._seq_player.next(CLOCK.now()[1]))
        self._chk_seq_loop = QCheckBox("Boucle")
        self._chk_seq_loop.setChecked(self._seq.loop)
        self._chk_seq_loop.toggled.connect(self._seq_set_loop)
        b_open = QPushButton("Ouvrir…")
        b_open.clicked.connect(self._seq_open)
        b_save = QPushButton("Sauver…")
        b_save.clicked.connect(self._seq_save)
        self._lbl_seq = QLabel("")
        for w in (b_add, self._btn_seq_play, b_next, self._chk_seq_loop):
            row.addWidget(w)
        row.addWidget(self._lbl_seq, 1)
        row.addWidget(b_open)
        row.addWidget(b_save)
        # Precise timer: checks the beat clock every 5 ms while playing, so the
        # preset change lands right on the "1" (not up to 50 ms late).
        self._seq_timer = QTimer(self)
        self._seq_timer.setTimerType(Qt.PreciseTimer)
        self._seq_timer.timeout.connect(self._seq_tick)
        return row

    def _export_sequence(self):
        """(Sequence, {preset path: PresetData}) for the export, or None."""
        if not self._chk_export_seq.isChecked():
            return None
        if self._audio is not None and self._montage.clips:
            clips = [Clip(c.preset, c.start, c.end) for c in self._montage.clips
                     if self._seq_preset(c.preset)]
            if clips:
                return Montage(clips), {c.preset: self._seq_cache[c.preset] for c in clips}
        if not self._seq.blocks:
            return None
        blocks = [b for b in self._seq.blocks if self._seq_preset(b.preset)]
        if not blocks:
            return None
        seq = Sequence([Block(b.preset, b.beats) for b in blocks], self._seq.loop)
        return seq, {b.preset: self._seq_cache[b.preset] for b in blocks}

    def _seq_preset(self, path: str) -> PresetData | None:
        pd = self._seq_cache.get(path)
        if pd is None:
            try:
                pd = load_preset(path)
            except Exception as e:
                self._status.setText(f"Preset illisible :\n{path}\n{e}")
                return None
            self._seq_cache[path] = pd
        return pd

    def _seq_add(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Ajouter des presets", "", "Preset JSON (*.json)")
        for p in paths:
            if self._seq_preset(p) is not None:
                self._seq.blocks.append(Block(p))
        if paths:
            self._on_seq_edited()

    def _seq_set_loop(self, on: bool):
        self._seq.loop = on
        self._on_seq_edited()

    def _on_seq_edited(self):
        # Keep the playing block where it is (the player follows block identity).
        beat = CLOCK.now()[1]
        if self._seq_current is not None and self._seq_current < len(self._last_seq_blocks):
            blk = self._last_seq_blocks[self._seq_current]
            pos = self._seq_last_pos
            self._seq_player.reanchor(beat, blk, pos.beat if pos else 0)
            self._seq_current = (self._seq.blocks.index(blk)
                                 if blk in self._seq.blocks else None)
        self._last_seq_blocks = list(self._seq.blocks)
        if not self._seq.blocks and self._btn_seq_play.isChecked():
            self._btn_seq_play.setChecked(False)
        self._timeline.update()
        self._seq_update_label(None)

    def _on_seq_jump(self, i: int):
        for b in self._seq.blocks:                 # make sure the target is cached
            self._seq_preset(b.preset)
        if not self._btn_seq_play.isChecked():
            self._btn_seq_play.blockSignals(True)
            self._btn_seq_play.setChecked(True)
            self._btn_seq_play.blockSignals(False)
            self._btn_seq_play.setText("■ Stop")
            self._seq_timer.start(5)
        self._seq_player.jump(CLOCK.now()[1], i)

    def _seq_toggle_play(self, on: bool):
        if on:
            if not self._seq.blocks:
                self._btn_seq_play.setChecked(False)
                return
            for b in self._seq.blocks:             # preload: no disk I/O on the "1"
                self._seq_preset(b.preset)
            self._preload_images([b.preset for b in self._seq.blocks])
            start = self._timeline.selected or 0
            self._seq_player.start(CLOCK.now()[1], start)
            self._seq_current = None
            self._last_seq_blocks = list(self._seq.blocks)
            self._seq_timer.start(5)
            self._btn_seq_play.setText("■ Stop")
        else:
            self._seq_player.stop()
            self._seq_timer.stop()
            self._seq_current = None
            self._btn_seq_play.setText("▶ Lecture")
            self._timeline.set_position(None, None)
            self._seq_update_label(None)

    def _seq_tick(self):
        beat = CLOCK.now()[1]
        pos = self._seq_player.position(beat)
        self._seq_last_pos = pos
        if pos is not None and pos.index != self._seq_current:
            pd = self._seq_preset(self._seq.blocks[pos.index].preset)
            if pd is not None:
                self._apply_preset_data(pd, auto=True)
            self._seq_current = pos.index
        self._timeline.set_position(pos, self._seq_player.pending_index)
        self._seq_update_label(pos)

    def _seq_update_label(self, pos):
        n = len(self._seq.blocks)
        if not n:
            txt = ""
        elif pos is None:
            txt = (f"{n} bloc{'s' if n > 1 else ''} · {fmt_beats(self._seq.total_beats)}"
                   + (" · départ à la prochaine mesure…" if self._seq_player.playing else ""))
        else:
            b = self._seq.blocks[pos.index]
            q = int(QUANTUM)
            where = (f"mesure {pos.beat // q + 1}/{b.beats // q} · temps {pos.beat % q + 1}"
                     if b.beats % q == 0 else f"temps {pos.beat + 1}/{b.beats}")
            txt = (f"{b.name} · bloc {pos.index + 1}/{n} · {where}"
                   + (" · fin" if pos.ended else ""))
        if txt != self._lbl_seq.text():
            self._lbl_seq.setText(txt)

    def _seq_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Ouvrir une timeline", "", "Timeline (*.avseq.json *.json)")
        if not path:
            return
        try:
            seq = Sequence.load(path)
        except Exception as e:
            self._status.setText(f"Erreur lecture timeline :\n{e}")
            return
        self._btn_seq_play.setChecked(False)
        self._seq.blocks[:] = [b for b in seq.blocks if self._seq_preset(b.preset)]
        self._chk_seq_loop.setChecked(seq.loop)
        self._seq_path = path
        self._timeline.selected = None
        self._on_seq_edited()
        missing = len(seq.blocks) - len(self._seq.blocks)
        self._status.setText(f"Timeline chargée :\n{path}"
                             + (f"\n{missing} preset(s) introuvable(s)" if missing else ""))

    def _seq_save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Sauver la timeline", self._seq_path or "", "Timeline (*.avseq.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".avseq.json"
        try:
            self._seq.save(path)
            self._seq_path = path
            self._status.setText(f"Timeline sauvée :\n{path}")
        except Exception as e:
            self._status.setText(f"Erreur sauvegarde timeline :\n{e}")

    # ── Tempo ────────────────────────────────────────────────────
    def _on_tap(self):
        bpm = CLOCK.tap()
        if bpm is not None:
            self._spin_bpm.blockSignals(True)
            self._spin_bpm.setValue(bpm)
            self._spin_bpm.blockSignals(False)

    def _on_link_toggled(self, on: bool):
        actual = CLOCK.set_link_enabled(on)
        if actual != on:
            self._chk_link.blockSignals(True)
            self._chk_link.setChecked(actual)
            self._chk_link.blockSignals(False)

    def _update_tempo_status(self):
        bpm, beat, src = CLOCK.now()
        n = int(beat % QUANTUM)
        dots = "".join("●" if i == n else "○" for i in range(int(QUANTUM)))
        if src == "fichier":
            txt = f"Fichier · {bpm:.1f} BPM  {dots}"
            self._spin_bpm.setEnabled(False)
        elif src == "link":
            peers = CLOCK.link_peers
            txt = f"Link · {peers} pair{'s' if peers > 1 else ''} · {bpm:.1f} BPM  {dots}"
            # Mirror the session tempo in the spin box (read-only while Link leads)
            # so the export BPM matches what was played.
            if abs(self._spin_bpm.value() - bpm) > 0.05:
                self._spin_bpm.setValue(bpm)
            self._spin_bpm.setEnabled(False)
        else:
            extra = " (Link : personne)" if CLOCK.link_enabled else ""
            txt = f"Interne{extra} · {bpm:.1f} BPM  {dots}"
            self._spin_bpm.setEnabled(True)
        if txt != self._lbl_tempo.text():
            self._lbl_tempo.setText(txt)

    def closeEvent(self, event):
        self._tempo_timer.stop()
        self._undo_timer.stop()
        self._seq_timer.stop()
        CLOCK.close()
        if self._output is not None:
            self._output.close()
        self._montage_timer.stop()
        if self._montage_save_timer.isActive():
            self._montage_save_timer.stop()
            self._montage_autosave()
        self._stop_live()
        self._unload_audio()
        for th in list(self._tempo_threads):
            th.wait(10000)
        super().closeEvent(event)
