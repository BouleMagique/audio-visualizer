"""Tempo-driven modes (17+): one shader file each, described by a table.

The table is the single source of truth: core.layer builds the Layer fields from it,
the renderer its uniforms (`u_` + field) and the window its sliders. A field is saved
in presets under its own name: never rename one.
"""
from dataclasses import dataclass

# What an effect can listen to (index = value stored in the layer)
SOURCES = ["Aucun", "Tempo", "Kick", "Graves", "Médiums", "Aigus", "Volume"]
SRC_NONE, SRC_TEMPO, SRC_KICK, SRC_LOW, SRC_MID, SRC_HIGH, SRC_VOLUME = range(7)

SPEEDS = [("Arrêt", 0.0), ("× 1/4", 0.25), ("× 1/2", 0.5), ("× 1", 1.0), ("× 2", 2.0), ("× 4", 4.0)]


@dataclass(frozen=True)
class Param:
    """A slider: `lo`..`hi` are slider steps, the field holds step / div."""
    field: str
    label: str
    lo: int
    hi: int
    div: int
    default: float
    tip: str = ""
    lfo: bool = True


@dataclass(frozen=True)
class React:
    """An effect moved by the sound: fields <field>_src (SOURCES) and <field>_amt."""
    field: str
    label: str
    src: int
    amount: float = 1.0
    tip: str = ""


@dataclass(frozen=True)
class BeatMode:
    name: str
    shader: str
    palette: tuple              # own colours, used while the layer's palette is "Défaut"
    params: tuple
    reacts: tuple


def _res(field: str, default: float) -> Param:
    return Param(field, "Résolution (%)", 25, 100, 100, default,
                 "Finesse du calcul de l'image. À baisser si les i/s chutent.", lfo=False)


COMMON = (
    Param("react_release", "Retombée (ms)", 20, 1000, 1, 110,
          "Temps que met un effet à retomber après un son (sauf source Tempo)"),
)

BEAT_MODES = {
    17: BeatMode(
        "Encre liquide", "beat_ink.frag",
        ((.01, .01, .05), (.02, .10, .42), (.45, .05, .60), (1., .22, .30), (1., .85, .50)),
        (
            Param("ink_scale", "Échelle (×0.01)", 20, 400, 100, 1.0, "Petit = grandes volutes"),
            Param("ink_warp", "Turbulence (×0.01)", 0, 200, 100, 1.0),
            Param("ink_relief", "Relief (×0.01)", 5, 300, 100, 1.0),
            Param("ink_gloss", "Brillance (×0.01)", 0, 300, 100, 1.0),
            Param("ink_veins", "Veines (×0.01)", 0, 500, 100, 1.0),
            Param("ink_lines", "Courbes de niveau (×0.01)", 0, 500, 100, 1.0),
            _res("ink_res", 0.75),
        ),
        (
            React("ink_r_push", "Pression", SRC_TEMPO, 1.0, "L'encre se contracte"),
            React("ink_r_light", "Lumière", SRC_KICK),
            React("ink_r_veins", "Veines", SRC_MID),
            React("ink_r_gloss", "Reflets", SRC_HIGH),
        )),
    18: BeatMode(
        "Fractale 3D", "beat_fractal.frag",
        ((.08, .02, .25), (.05, .35, .60), (.30, .95, .55), (1., .60, .12), (.95, .08, .45)),
        (
            Param("fra_shape", "Forme (×0.001)", 1000, 1400, 1000, 1.17,
                  "Bas = dentelle de sphères, haut = masses pleines"),
            Param("fra_morph", "Métamorphose (×0.01)", 0, 130, 100, 1.0,
                  "Amplitude du changement de forme sur 8 mesures"),
            Param("fra_detail", "Détail", 3, 10, 1, 8),
            Param("fra_fov", "Focale (×0.01)", 40, 400, 100, 1.35, "Petit = grand angle"),
            Param("fra_roll", "Roulis (×0.01)", 0, 300, 100, 1.0),
            Param("fra_jolt", "À-coups caméra (×0.01)", 0, 300, 100, 1.0,
                  "La caméra avance par saccades, calées sur le tempo"),
            Param("fra_fog", "Brouillard (×0.01)", 0, 100, 100, 0.16),
            Param("fra_gain", "Éclairage (×0.01)", 0, 400, 100, 1.5),
            _res("fra_res", 0.75),
        ),
        (
            React("fra_r_spasm", "Spasme", SRC_TEMPO, 1.0, "La structure se contracte"),
            React("fra_r_wave", "Onde de lumière", SRC_LOW),
            React("fra_r_ember", "Braises", SRC_KICK, 1.0, "Lueur au cœur des sphères"),
            React("fra_r_haze", "Halo", SRC_KICK),
        )),
    19: BeatMode(
        "Voyage fractal", "beat_voyage.frag",
        ((.10, .02, .16), (.80, .12, .12), (1., .62, .34), (.35, .85, .80), (.40, .70, 1.)),
        (
            Param("voy_world", "Monde (0 = voyage)", 0, 5, 1, 0,
                  "0 = traverse les cinq mondes à la suite\n1 = Apollon, 2 = Menger, 3 = Corail,"
                  " 4 = Boîte, 5 = Bulbes"),
            Param("voy_morph", "Morph C (×0.01)", 0, 200, 100, 0.35,
                  "Fait bouger les constantes des formules : les formes se tordent.\n"
                  "0 = figé, 100 = zinzin, au-delà les murs peuvent frôler la caméra"),
            Param("voy_morph_speed", "Vitesse du morph (×0.01)", 0, 800, 100, 1.0),
            Param("voy_speed", "Vitesse de vol (×0.01)", 0, 400, 100, 1.0),
            Param("voy_jolt", "À-coups caméra (×0.01)", 0, 150, 100, 1.0,
                  "La caméra bondit à chaque temps"),
            Param("voy_look", "Virages et roulis (×0.01)", 0, 300, 100, 1.0),
            Param("voy_fov", "Focale (×0.01)", 40, 300, 100, 1.15, "Petit = grand angle"),
            Param("voy_fog", "Brouillard (×0.01)", 0, 500, 100, 1.0),
            Param("voy_gain", "Éclairage (×0.01)", 0, 400, 100, 1.0),
            _res("voy_res", 0.75),
        ),
        (
            React("voy_r_wave", "Onde de lumière", SRC_TEMPO, 1.0, "Part devant la caméra"),
            React("voy_r_halo", "Halo", SRC_KICK),
            React("voy_r_spark", "Détails", SRC_HIGH),
            React("voy_r_morph", "Coup de morph", SRC_KICK, 0.15, "Le son s'ajoute au Morph C"),
        )),
}

REACT_MAX = 300                 # slider steps, ×0.01


def params(mode: BeatMode):
    """Every slider of a mode, reaction amounts included."""
    yield from mode.params
    for r in mode.reacts:
        yield Param(r.field + "_amt", r.label, 0, REACT_MAX, 100, r.amount, r.tip)


def layer_fields() -> list[tuple]:
    """(name, type, default) of the Layer fields these modes need."""
    out = [("beat_speed", float, 1.0)]
    sliders = list(COMMON)
    for m in BEAT_MODES.values():
        sliders += params(m)
        out += [(r.field + "_src", int, r.src) for r in m.reacts]
    # a field stays an int only when its slider counts whole things (LFOs round it)
    out += [(p.field, int, int(p.default)) if p.div == 1 else (p.field, float, float(p.default))
            for p in sliders]
    return out
