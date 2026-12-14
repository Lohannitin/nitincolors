"""Scientific classification and application groups for the gallery website.

build_site.py embeds the results in docs/index.html. Nothing here is part of
the installed package.

Each map gets a *type* (sequential, diverging, cyclic, categorical or other),
decided in this order of trust:

1. curated   -- a handful of tables whose name or shape misleads (CURATED_TYPES);
2. source    -- the collection's own documented classification (ColorBrewer,
                cmocean, Crameri, CET, CMasher, CARTOColors, Tableau, cubehelix
                and Matplotlib's classes for the MPL_* tables in NCL);
3. measured  -- computed from CIELAB lightness and the path through colour space.

Maps can also belong to *application groups* (rainfall, temperature anomaly,
topography ...), either because they were made for that use ("dedicated") or
because their colours follow the usual convention for it ("colour rule").
A membership may say "reverse it": RdBu is stored red -> blue, but cold must be
blue at the low end for temperature anomalies, so the site shows RdBu_r there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

TYPES = ("sequential", "diverging", "cyclic", "categorical", "other")
BASES = ("measured", "source", "curated")

# ------------------------------------------------------------- colour science
# Same constants as the page's JavaScript (and colorspacious): sRGB, D65 white.
_XYZ = np.array([[0.4123955889674142, 0.3575834307637148, 0.18049264738170157],
                 [0.21258623078559552, 0.715170303703411, 0.0722004986433362],
                 [0.019297215491746938, 0.11918386458084851, 0.9504971251315798]])
_WHITE = np.array([95.047, 100.0, 108.883])


def lab(rgb) -> np.ndarray:
    """sRGB in [0, 1], shape (N, 3) -> CIELAB (N, 3)."""
    rgb = np.asarray(rgb, dtype=float).reshape(-1, 3)
    lin = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    t = 100 * lin @ _XYZ.T / _WHITE
    f = np.where(t > 216 / 24389, np.cbrt(t), t * 841 / 108 + 4 / 29)
    return np.column_stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]),
                            200 * (f[:, 1] - f[:, 2])])


def lch(rgb) -> np.ndarray:
    """CIELAB lightness, chroma and hue angle in degrees, shape (N, 3)."""
    L, a, b = lab(rgb).T
    return np.column_stack([L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360])


def runs(rgb: np.ndarray) -> np.ndarray:
    """The table with consecutive repeats collapsed (blocky maps -> their colours)."""
    rgb = np.asarray(rgb, dtype=float)
    keep = np.ones(len(rgb), bool)
    keep[1:] = np.any(np.abs(np.diff(rgb, axis=0)) > 1e-9, axis=1)
    return rgb[keep]


def _monotonic(x: np.ndarray) -> float:
    """1.0 when x only rises or only falls; near 0 when it goes up and back."""
    travel = np.abs(np.diff(x)).sum()
    return float(abs(x[-1] - x[0]) / travel) if travel > 1e-9 else 0.0


def _hue_steady(lab_: np.ndarray) -> float:
    """Share of steps between neighbouring coloured entries that change hue by
    45 deg or less: high for rainbows and radar tables (>= 0.62 for NCL's), low
    for categorical palettes (<= 0.40 for most documented ones). 0 if mostly grey."""
    C = np.hypot(lab_[:, 1], lab_[:, 2])
    h = np.degrees(np.arctan2(lab_[C >= 12, 2], lab_[C >= 12, 1]))
    if len(h) < 3:
        return 0.0
    return float(np.mean(np.abs((np.diff(h) + 180) % 360 - 180) <= 45))


def _smooth(lab_: np.ndarray, m: int = 48) -> np.ndarray:
    """Average a long table into m windows, which removes 8-bit rounding noise."""
    if len(lab_) <= m:
        return lab_
    edges = np.linspace(0, len(lab_), m + 1).astype(int)
    return np.array([lab_[a:b].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])])


# ------------------------------------------------------------ measured types
def measured_type(rgb) -> str:
    u = runs(rgb)
    k = len(u)
    if k < 2:
        return "other"
    P = lab(u if k <= 64 else rgb)
    if k == 2:
        return "categorical"
    if k <= 64:
        if k >= 4:
            # Categorical palettes zig-zag through colour space; ordered maps turn
            # gently. Median turn >= 108 deg for 90 % of documented categorical
            # palettes, <= 53 deg for 90 % of documented sequential/diverging ones.
            # Radar and discrete rainbow tables zig-zag in lightness too, but their
            # hue moves in small steps; "paired" palettes move hue in small steps
            # but flip between light and dark every entry (turn > 120 deg).
            s = np.diff(P, axis=0)
            n = np.linalg.norm(s, axis=1) + 1e-9
            cos = np.sum(s[1:] * s[:-1], axis=1) / (n[1:] * n[:-1])
            turn = np.median(np.degrees(np.arccos(np.clip(cos, -1, 1))))
            if turn > 80 and (_hue_steady(P) < 0.5 or turn > 120):
                return "categorical"
    else:
        steps = np.linalg.norm(np.diff(P, axis=0), axis=1)
        if np.median(steps) > 12 and _hue_steady(P) < 0.5:     # Glasbey, line sets
            return "categorical"
    S = _smooth(P)
    L = S[:, 0]
    m = len(S)
    if k > 40:
        ends = np.linalg.norm(P[-1] - P[0])
        path = np.linalg.norm(np.diff(S, axis=0), axis=1).sum()
        # mirror test: an out-and-back map (grey-white-grey) is symmetric, a loop is not
        mirror = np.mean([np.linalg.norm(S[i] - S[m - 1 - i]) for i in range(m // 2)])
        if ends < 6 and path > 60 and mirror > 12:
            return "cyclic"
    if np.ptp(L) >= 8 and _monotonic(L) >= 0.85:
        return "sequential"
    for sign in (1, -1):                   # light centre, then dark centre
        j = int(np.argmax(sign * L))
        if 0.2 <= j / (m - 1) <= 0.8:
            rise, fall = sign * (L[j] - L[0]), sign * (L[j] - L[-1])
            # a pale or neutral centre: rainbows also peak in lightness (yellow,
            # cyan) but their centre is strongly coloured
            if (_monotonic(L[: j + 1]) >= 0.8 and _monotonic(L[j:]) >= 0.8
                    and min(rise, fall) >= 12 and np.linalg.norm(S[-1] - S[0]) >= 15
                    and np.hypot(S[j, 1], S[j, 2]) <= 40):
                return "diverging"
    return "other"


# --------------------------------------------------------- documented types
_CB_SEQ = set("blues bugn bupu gnbu greens greys oranges orrd pubu pubugn purd purples "
              "rdpu reds ylgn ylgnbu ylorbr ylorrd".split())
_CB_DIV = set("brbg piyg prgn puor rdbu rdgy rdylbu rdylgn spectral".split())
_CB_QUAL = set("accent dark2 paired pastel1 pastel2 set1 set2 set3".split())
_CMOCEAN = {"balance": "diverging", "curl": "diverging", "delta": "diverging",
            "diff": "diverging", "tarn": "diverging", "phase": "cyclic", "topo": "other"}
_CRAMERI_DIV = set("bam berlin broc cork lisbon managua roma tofino vanimo vik".split())
_CRAMERI_CYC = set("bamo broco corko romao viko".split())
_CRAMERI_MULTI = set("bukavu fes oleron".split())   # multi-sequential (land/sea)
_CMASHER_DIV = set("fusion guppy holly iceburn pride prinsenvlag redshift seaweed viola "
                   "waterlily watermelon wildfire".split())
_CMASHER_CYC = set("copper emergency infinity seasons".split())
_CARTO_DIV = set("armyrose earth fall geyser tealrose temps tropic".split())
_CARTO_QUAL = set("antique bold pastel prism safe vivid".split())
_CET = {"l": "sequential", "d": "diverging", "c": "cyclic", "r": "other", "i": "other",
        "g": "categorical"}
# Matplotlib's own classes for its maps (MPL_* in NCL). Left to measurement:
# its "Miscellaneous" class, which mixes sequential and rainbow maps; the
# qualitative sets, which NCL stores as smooth 128-step blends (no longer
# categorical); and MPL_Spectral, which is the old rainbow "spectral", not
# ColorBrewer's diverging Spectral.
_MPL = {**{n: "sequential" for n in
           "viridis greys purples blues greens oranges reds ylorbr ylorrd orrd purd rdpu bupu "
           "gnbu pubu ylgnbu pubugn bugn ylgn gist_yarg gist_gray bone pink spring summer "
           "autumn winter cool hot afmhot gist_heat copper".split()},
        **{n: "diverging" for n in
           "piyg prgn brbg puor rdgy rdbu rdylbu rdylgn coolwarm bwr seismic".split()},
        "hsv": "cyclic"}


def source_type(collection: str, name: str) -> str | None:
    n = name.lower()
    if collection == "colorbrewer":
        base = n.split("_")[0]
        return ("sequential" if base in _CB_SEQ else "diverging" if base in _CB_DIV
                else "categorical" if base in _CB_QUAL else None)
    if collection == "cmocean" or (collection == "ncar_ncl" and n.startswith("cmocean_")):
        return _CMOCEAN.get(n.removeprefix("cmocean_"), "sequential")
    if collection == "scientific":
        return ("cyclic" if n in _CRAMERI_CYC else "diverging" if n in _CRAMERI_DIV
                else "other" if n in _CRAMERI_MULTI else "sequential")
    if collection == "cmasher":
        return ("cyclic" if n in _CMASHER_CYC else "diverging" if n in _CMASHER_DIV
                else "sequential")
    if collection == "colorcet":
        return _CET.get(n.split("_")[1]) if n.count("_") else "other"   # cet_i: isoluminant
    if collection == "cartocolors":
        return ("categorical" if n in _CARTO_QUAL else "diverging" if n in _CARTO_DIV
                else "sequential")
    if collection == "tableau":
        return "categorical"
    if collection == "cubehelix":
        return "sequential"          # cubehelix keeps lightness monotonic by design
    if collection == "ncar_ncl":
        if n.startswith("mpl_"):
            return _MPL.get(n[4:])
        if n == "cividis":
            return "sequential"
    return None


# Tables whose name or shape misleads the rules above; checked by eye.
CURATED_TYPES = {
    ("ncar_ncl", "cyclic"): "categorical",        # 6 line colours, despite the name
    ("ncar_ncl", "gscyclic"): "categorical",      # 6 greys for lines
    ("ncar_ncl", "circular_0"): "cyclic",         # symmetric but meant for direction
    ("ncar_ncl", "circular_1"): "cyclic",         # discrete hue wheels
    ("ncar_ncl", "circular_2"): "cyclic",
    ("ncar_ncl", "MPL_cubehelix"): "sequential",  # Matplotlib calls it misc.; lightness rises
    ("ncar_ncl", "precip_diff_1lev"): "diverging",  # two colours: drier / wetter
    ("ncar_ncl", "temp_diff_1lev"): "diverging",    # two colours: colder / warmer
    ("ncar_ncl", "matlab_lines"): "categorical",
    ("ncar_ncl", "Cat12"): "categorical",         # light/dark pairs in hue order
    ("ncar_ncl", "srip_reanalysis"): "categorical",  # one colour per reanalysis
    ("ncar_ncl", "lithology"): "categorical",     # rock types
    ("ncar_ncl", "GMT_red2green"): "diverging",   # red-white-green; green end is light
    ("ncar_ncl", "MPL_flag"): "other",            # repeating bands, not classes
    ("ncar_ncl", "MPL_prism"): "other",
    ("ncar_ncl", "radar_1"): "other",             # ordered reflectivity levels
    ("ncar_ncl", "MPL_ocean"): "other",           # green-navy-white, not two-sided
    ("ncar_ncl", "GMT_relief_oceanonly"): "other",  # ocean ramp plus flat grey land
    ("ncar_ncl", "WhBlReWh"): "other",            # ends meet, but blue jumps to red mid-way
    ("ncar_ncl", "WhViBlGrYeOrReWh"): "other",    # a rainbow with white ends, not a phase map
}


def classify_type(collection: str, name: str, rgb) -> tuple[str, str]:
    """Return (type, basis) where basis is 'curated', 'source' or 'measured'."""
    if (collection, name) in CURATED_TYPES:
        return CURATED_TYPES[collection, name], "curated"
    t = source_type(collection, name)
    if t is not None:
        return t, "source"
    return measured_type(rgb), "measured"


# --------------------------------------------------------------- colour words
_COLOUR_WORDS = ("black", "grey", "white", "red", "pink", "orange", "brown", "yellow",
                 "green", "teal", "blue", "purple")


def colour_name(L: float, C: float, h: float) -> str:
    """Basic colour term for a CIELAB colour (L*, C*, hue in degrees)."""
    if C < 10 or (C < 16 and (L < 25 or L > 88)):
        return "black" if L < 22 else "white" if L > 90 else "grey"
    if h >= 345 or h < 35:                 # includes very dark reds (maroon)
        return "pink" if L > 72 and C < 55 else "red"
    if h < 50:                             # sRGB red itself is at 40 deg
        return "brown" if L < 45 and C < 45 else "red"
    if h < 82:
        return "brown" if L < 55 else "orange"
    if h < 115:
        return "brown" if L < 62 else "yellow"
    if h < 170:
        return "green"
    if h < 232:
        return "teal"
    if h < 312:                            # sRGB blue is at 306 deg
        return "blue"
    return "pink" if L > 75 else "purple"


def colour_words(rgb, type_: str = "sequential") -> list[str]:
    """Plain colour names for search: both end colours plus any colour covering
    >= 30 % of the map. Categorical palettes get none (every colour is a class)
    and cyclic maps only the dominant ones (their ends are arbitrary)."""
    if type_ == "categorical":
        return []
    rgb = np.asarray(rgb, dtype=float)
    idx = np.rint(np.linspace(0, len(rgb) - 1, min(len(rgb), 41))).astype(int)
    names = [colour_name(*c) for c in lch(rgb[idx])]
    words = set() if type_ == "cyclic" else {names[0], names[-1]}
    for w in set(names):
        if names.count(w) >= 0.3 * len(names):
            words.add(w)
    return sorted(words, key=_COLOUR_WORDS.index)


# ---------------------------------------------------------- application groups
@dataclass
class Profile:
    """What the group rules look at."""
    type: str
    lch: np.ndarray        # 41 samples along the map

    def end(self, which: int, span: float = 0.2):
        """(L, C, hue) of the most colourful sample in the outer `span` at one end."""
        k = max(1, int(round(len(self.lch) * span)))
        part = self.lch[:k] if which == 0 else self.lch[-k:]
        return part[int(np.argmax(part[:, 1]))]

    def first(self):
        return self.lch[0]

    def last(self):
        return self.lch[-1]


def _hue_in(h: float, lo: float, hi: float) -> bool:
    return lo <= h < hi if lo < hi else h >= lo or h < hi


def _pair(p: Profile, low_test, high_test) -> bool | None:
    """None if the ends don't match; else True when the map must be reversed."""
    a, b = p.end(0), p.end(1)
    if low_test(a) and high_test(b):
        return False
    if low_test(b) and high_test(a):
        return True
    return None


# CIELAB hue angles: red ~25-40, orange ~55-62, brown/tan ~60-75, yellow ~100,
# pale yellow ~108, green ~135, teal/cyan ~195, blue ~260-305, purple ~310-330, pink/magenta ~345-5.
BLUE = lambda c: c[1] >= 15 and _hue_in(c[2], 215, 300)          # noqa: E731
RED = lambda c: c[1] >= 20 and _hue_in(c[2], 345, 62)            # red or orange  # noqa: E731
DRY = lambda c: c[1] >= 15 and _hue_in(c[2], 55, 100)            # brown, tan, ochre  # noqa: E731
WET = lambda c: c[1] >= 12 and _hue_in(c[2], 120, 290)           # green, teal, blue  # noqa: E731


def _hues_within(p: Profile, lo: float, hi: float, min_chroma: float = 20) -> bool:
    """Every clearly coloured sample has a hue in [lo, hi)."""
    c = p.lch[p.lch[:, 1] >= min_chroma]
    return all(_hue_in(h, lo, hi) for h in c[:, 2])


def _light_to(dark_hue: tuple[float, float], allowed: tuple[float, float]):
    """Sequential rule: one end pale (zero), the other dark in `dark_hue`, and no
    colour on the way outside `allowed` (keeps reds out of rainfall maps)."""
    def rule(p: Profile):
        if p.type != "sequential" or not _hues_within(p, *allowed):
            return None
        pale = lambda c: c[0] >= 85 and c[1] <= 25                                # noqa: E731
        dark = lambda c: c[0] <= 60 and c[1] >= 15 and _hue_in(c[2], *dark_hue)    # noqa: E731
        a, b, ea, eb = p.first(), p.last(), p.end(0), p.end(1)
        if pale(a) and dark(eb):
            return False
        if pale(b) and dark(ea):
            return True
        return None
    return rule


def _rule_temperature(p: Profile):
    """Sequential map from a cold blue end, through red or orange, to a warm end."""
    if p.type != "sequential":
        return None
    cool = lambda c: c[1] >= 20 and _hue_in(c[2], 200, 310)                       # noqa: E731
    warm = lambda c: c[1] >= 30 and _hue_in(c[2], 345, 110)                       # noqa: E731
    half = len(p.lch) // 2
    for rev, lo, hi_end, hi in ((False, p.end(0, 0.25), p.end(1, 0.25), p.lch[half:]),
                                (True, p.end(1, 0.25), p.end(0, 0.25), p.lch[:half])):
        passes_red = np.any((hi[:, 1] >= 30) & np.array([_hue_in(h, 345, 62) for h in hi[:, 2]]))
        if cool(lo) and warm(hi_end) and passes_red:
            return rev
    return None


def _rule_heat(p: Profile):
    """Sequential map in warm hues only (yellow, orange, red; no pink), either direction."""
    if p.type != "sequential":
        return None
    chroma = p.lch[p.lch[:, 1] >= 15]
    if len(chroma) < 0.5 * len(p.lch):
        return None
    warm = np.array([_hue_in(h, 10, 112) for h in chroma[:, 2]])
    redorange = np.array([_hue_in(h, 10, 62) for h in chroma[:, 2]]) & (chroma[:, 1] >= 30)
    if warm.all() and redorange.mean() >= 0.25:
        return False
    return None


def _rule_div(low_test, high_test):
    def rule(p: Profile):
        return _pair(p, low_test, high_test) if p.type == "diverging" else None
    return rule


@dataclass
class Group:
    key: str
    label: str              # chip text
    title: str              # heading
    about: str              # one sentence: what is in it and why
    words: tuple[str, ...]  # search vocabulary (lower case; phrases allowed)
    dedicated: dict = field(default_factory=dict)   # (collection, name) -> reversed?
    rule: Callable[[Profile], bool | None] | None = None
    rule_note: str = ""     # why a rule member qualifies, shown on the page


def _ncl(*names, rev=False):
    return {("ncar_ncl", n): rev for n in names}


GROUPS = [
    Group("rainfall", "Rainfall", "Rainfall & precipitation",
          "Precipitation and radar tables, plus sequential maps that run from white or pale "
          "(no rain) to dark blue or purple.",
          ("rainfall", "rain", "precipitation", "precip", "prcp", "pcpn", "monsoon", "shower",
           "showers", "rainy", "wet", "radar", "reflectivity", "qpf", "drizzle", "rain rate",
           "accumulated rainfall"),
          dedicated={**_ncl("precip_11lev", "precip2_15lev", "precip2_17lev", "precip3_16lev",
                            "precip4_11lev", "prcp_1", "prcp_2", "prcp_3", "CBR_wet",
                            "WhBlGrYeRe", "wh_bl_gr_ye_re", "WhiteBlueGreenYellowRed",
                            "MPL_s3pcpn", "MPL_s3pcpn_l", "radar", "radar_1", "NMCRef",
                            "GMT_drywet")},
          rule=_light_to((185, 325), (95, 330)),
          rule_note="pale for zero rain, dark blue or purple for heavy rain"),
    Group("wetdry", "Rainfall anomaly", "Rainfall anomaly & drought",
          "Diverging maps with brown or tan for drier than normal and green or blue for "
          "wetter, plus NCL's precipitation-difference and drought tables.",
          ("rainfall anomaly", "precipitation anomaly", "precip anomaly", "rain anomaly",
           "precipitation difference", "drought", "dry", "wet dry", "dry wet", "spi", "spei",
           "soil moisture", "aridity", "drought index", "flood"),
          dedicated={**_ncl("precip_diff_12lev", "precip4_diff_19lev", "CBR_drywet",
                            "drought_severity", "BrownBlue12"),
                     **_ncl("precip_diff_1lev", rev=True)},
          rule=_rule_div(DRY, WET),
          rule_note="brown for dry, green or blue for wet"),
    Group("temperature", "Temperature", "Temperature",
          "Temperature tables (including satellite brightness temperature) and sequential "
          "maps that run from a cold blue or purple through red or orange.",
          ("temperature", "temp", "t2m", "2m temperature", "air temperature",
           "surface temperature", "sea surface temperature", "sst", "thermal", "brightness temperature",
           "land surface temperature", "lst", "celsius", "kelvin"),
          dedicated={**_ncl("temp1", "temp_19lev", "t2m_29lev", "hotres", "hotcold_18lev",
                            "hotcolr_19lev", "tbr_240_300", "tbrAvg1", "wxpEnIR",
                            "cmocean_thermal"),
                     ("cmocean", "thermal"): False},
          rule=_rule_temperature,
          rule_note="cold blue or purple at the low end, warm red or orange at the high end"),
    Group("tempanom", "Temperature anomaly", "Temperature anomaly",
          "Diverging maps with blue for colder than normal and red for warmer, plus NCL's "
          "temperature-difference and SST-anomaly tables.",
          ("temperature", "temp", "sst", "temperature anomaly", "temp anomaly", "sst anomaly",
           "temperature difference",
           "temperature change", "temperature trend", "warming", "cooling", "hot cold",
           "cold warm", "warm cold", "hadcrut"),
          dedicated={**_ncl("temp_diff_18lev", "GHRSST_anomaly", "MPL_sstanom", "UKM_hadcrut",
                            "hotcold_18lev", "hotcolr_19lev", "CBR_coldhot", "temp_19lev"),
                     **_ncl("temp_diff_1lev", rev=True),
                     ("cartocolors", "temps"): False},
          rule=_rule_div(BLUE, RED),
          rule_note="blue for colder, red for warmer"),
    Group("heat", "Heatwave", "Heat & heatwave",
          "Sequential maps in warm colours only (yellow, orange, red), for heatwave intensity, "
          "hot days or fire danger.",
          ("heatwave", "heatwaves", "heat wave", "heat", "hot", "extreme heat", "warm",
           "fire", "wildfire", "fire weather", "heat index", "tmax", "maximum temperature",
           "burn", "sunshine"),
          dedicated={**_ncl("MPL_hot", "GMT_hot", "matlab_hot", "MPL_afmhot", "MPL_gist_heat",
                            "WhiteYellowOrangeRed")},
          rule=_rule_heat,
          rule_note="yellow, orange and red only"),
    Group("topo", "Topography", "Topography & bathymetry",
          "Elevation, relief and ocean-depth tables, including Crameri's land-sea maps "
          "(oleron, bukavu, fes) and cmocean's deep.",
          ("topography", "topographic", "topo", "elevation", "terrain", "relief", "altitude",
           "height", "orography", "dem", "bathymetry", "depth", "ocean depth", "sea floor",
           "seafloor", "land sea", "gebco", "mountain", "mountains"),
          dedicated={**_ncl("MPL_terrain", "GMT_relief", "GMT_relief_oceanonly", "GMT_globe",
                            "GMT_topo", "GMT_gebco", "GMT_ocean", "GMT_haxby", "NCV_gebco",
                            "topo_15lev", "OceanLakeLandSnow", "MPL_gist_earth", "MPL_ocean",
                            "cmocean_deep"),
                     ("cmocean", "deep"): False,
                     ("scientific", "oleron"): False, ("scientific", "bukavu"): False,
                     ("scientific", "fes"): False}),
    Group("vegetation", "Vegetation", "Vegetation & NDVI",
          "NDVI and vegetation tables, plus sequential maps from pale to dark green.",
          ("vegetation", "ndvi", "evi", "lai", "greenness", "leaf area", "forest", "crop",
           "crops", "chlorophyll", "biomass", "plants"),
          dedicated={**_ncl("NEO_modis_ndvi", "NOC_ndvi", "vegetation_ClarkU", "vegetation_modis",
                            "NEO_div_vegetation_a", "NEO_div_vegetation_b",
                            "NEO_div_vegetation_c", "cmocean_algae"),
                     ("cmocean", "algae"): False},
          rule=_light_to((115, 172), (75, 200)),
          rule_note="pale for none, dark green for dense"),
    Group("wind", "Wind", "Wind & speed",
          "Wind-speed and velocity tables.",
          ("wind", "wind speed", "speed", "velocity", "gust", "gusts", "current", "currents"),
          dedicated={**_ncl("wind_17lev", "cmocean_speed", "cmocean_tempo", "NMCVel"),
                     ("cmocean", "speed"): False, ("cmocean", "tempo"): False,
                     ("carbonplan", "wind_light"): False, ("carbonplan", "wind_dark"): False}),
    Group("anomaly", "Anomalies", "Anomalies & differences",
          "Every diverging map: the neutral centre marks zero (or the mean) and the two "
          "sides show departures either way.",
          ("anomaly", "anomalies", "departure", "difference", "differences", "diff", "bias",
           "change", "trend", "deviation", "z score", "residual", "divergent", "positive negative"),
          rule=lambda p: False if p.type == "diverging" else None,
          rule_note="diverging"),
]
GROUP_INDEX = {g.key: i for i, g in enumerate(GROUPS)}

TYPE_INFO = {
    "sequential": ("Sequential", "Lightness changes steadily from one end to the other, for "
                   "data that run from low to high.",
                   ("sequential", "seq", "linear", "monotonic", "ordered", "magnitude",
                    "one sided", "single hue", "multi hue")),
    "diverging": ("Diverging", "Two sequential halves meeting at a neutral centre, for data "
                  "with a meaningful zero or mean.",
                  ("diverging", "divergent", "div", "bipolar", "two sided", "zero centred",
                   "zero centered", "double ended")),
    "cyclic": ("Cyclic", "The two ends meet, for periodic data such as wind direction, phase, "
               "time of day or season.",
               ("cyclic", "cyclical", "circular", "periodic", "phase", "wrap", "angle",
                "direction", "wind direction", "hue wheel", "seasonal", "time of day")),
    "categorical": ("Categorical", "Distinct colours with no order, for classes such as land "
                    "cover or model names.",
                    ("categorical", "qualitative", "category", "categories", "classes",
                     "class", "nominal", "land cover", "land use", "labels", "discrete classes")),
    "other": ("Other", "Rainbow, multi-part and isoluminant maps whose lightness goes up and "
              "down: not one of the four classes.",
              ("other", "multi sequential", "isoluminant", "miscellaneous", "misc")),
}


def profile(rgb, type_: str) -> Profile:
    rgb = np.asarray(rgb, dtype=float)
    idx = np.rint(np.linspace(0, len(rgb) - 1, min(len(rgb), 41))).astype(int)
    return Profile(type_, lch(rgb[idx]))


def groups_for(collection: str, name: str, rgb, type_: str) -> list[tuple[str, bool, bool]]:
    """[(group key, show reversed?, by colour rule rather than dedicated)].

    A map made for one purpose is not added to another purpose by a colour rule
    (precip_diff_12lev is brown-blue, but it is a rainfall map, not a temperature
    one); the "anomaly" group, which is just every diverging map, is exempt.
    """
    p = profile(rgb, type_)
    made_for = any((collection, name) in g.dedicated for g in GROUPS)
    out = []
    for g in GROUPS:
        if (collection, name) in g.dedicated:
            out.append((g.key, g.dedicated[collection, name], False))
        elif g.rule is not None and (g.key == "anomaly" or not made_for):
            rev = g.rule(p)
            if rev is not None:
                out.append((g.key, rev, True))
    return out


def classify(collection: str, name: str, rgb) -> dict:
    t, basis = classify_type(collection, name, rgb)
    return {"type": t, "basis": basis, "groups": groups_for(collection, name, rgb, t),
            "words": colour_words(rgb, t)}
