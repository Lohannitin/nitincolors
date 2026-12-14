"""Tests for the gallery website's build: classification, groups and colour maths.

They need the repository's docs/ folder (not shipped in the sdist) and skip
without it. The JavaScript check also needs Node.js and skips without it.
"""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

import nitincolors as nc

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")
if not os.path.exists(os.path.join(DOCS, "classify.py")):
    pytest.skip("docs/ (website sources) not available", allow_module_level=True)
sys.path.insert(0, DOCS)
import build_site  # noqa: E402
import classify as C  # noqa: E402


def cls(name, collection=None):
    col = collection or nc.info(name)["collection"]
    return C.classify(col, name, nc.get(name, collection=col).rgb)


def groups(name, collection=None):
    return {g: rev for g, rev, _ in cls(name, collection)["groups"]}


# ------------------------------------------------------------------ types
@pytest.mark.parametrize("name, collection, expected", [
    ("blues", "colorbrewer", "sequential"), ("rdbu", "colorbrewer", "diverging"),
    ("set1", "colorbrewer", "categorical"), ("phase", "cmocean", "cyclic"),
    ("balance", "cmocean", "diverging"), ("batlow", "scientific", "sequential"),
    ("romao", "scientific", "cyclic"), ("oleron", "scientific", "other"),
    ("cet_c_mrybm", "colorcet", "cyclic"), ("cet_g_category10", "colorcet", "categorical"),
    ("seasons", "cmasher", "cyclic"), ("tableau_10", "tableau", "categorical"),
    ("MPL_viridis", "ncar_ncl", "sequential"), ("MPL_RdBu", "ncar_ncl", "diverging"),
])
def test_documented_types(name, collection, expected):
    assert cls(name, collection)["type"] == expected
    assert cls(name, collection)["basis"] == "source"


@pytest.mark.parametrize("name, expected", [
    ("WhiteBlue", "sequential"), ("CBR_wet", "sequential"), ("MPL_hot", "sequential"),
    ("temp_diff_18lev", "diverging"), ("BlWhRe", "diverging"), ("precip_diff_12lev", "diverging"),
    ("Cat12", "categorical"), ("default", "categorical"), ("srip_reanalysis", "categorical"),
    ("MPL_jet", "other"), ("rainbow", "other"), ("MPL_terrain", "other"),
    ("NMCRef", "other"),            # radar levels zig-zag in lightness but are ordered
    ("MPL_Set1", "other"),          # NCL stores it as a smooth blend, not classes
    ("cyclic", "categorical"),      # NCL's line palette, despite the name
    ("circular_2", "cyclic"),
])
def test_measured_and_curated_types(name, expected):
    assert cls(name, "ncar_ncl")["type"] == expected


def test_measured_rules_agree_with_documented_taxonomies():
    """Where a collection documents its classes, the measurement mostly agrees.

    This validates the rules used for the undocumented NCL/SciVisColor tables.
    """
    agree = total = 0
    for col in nc.collections():
        for name in nc.list_cmaps(col):
            doc = C.source_type(col, name)
            if doc is None:
                continue
            total += 1
            agree += C.measured_type(nc.get(name, collection=col).rgb) == doc
    assert total > 550 and agree / total > 0.9


# ----------------------------------------------------------------- groups
def test_rainfall_group_is_precipitation_not_rainbows():
    rain = {n for col in nc.collections() for n in nc.list_cmaps(col)
            if "rainfall" in groups(n, col)}
    for n in ["precip_11lev", "precip4_11lev", "prcp_1", "CBR_wet", "WhBlGrYeRe", "blues", "ylgnbu"]:
        assert n in rain
    assert not {n for n in rain if "rainbow" in n.lower()}
    assert "warm_light" not in rain and "MPL_terrain" not in rain


def test_group_orientation():
    assert groups("rdbu")["tempanom"] is True           # stored red -> blue: use rdbu_r
    assert groups("balance", "cmocean")["tempanom"] is False
    assert groups("ice", "cmocean")["rainfall"] is True  # dark -> light: use ice_r
    assert groups("brbg")["wetdry"] is False             # dry brown first
    assert groups("precip_diff_1lev")["wetdry"] is True


def test_purpose_made_maps_are_not_borrowed_by_colour_rules():
    g = groups("precip_diff_12lev")
    assert "wetdry" in g and "anomaly" in g and "tempanom" not in g


def test_other_groups():
    assert "heat" in groups("ylorrd") and "heat" in groups("MPL_hot")
    assert "topo" in groups("MPL_terrain") and "topo" in groups("oleron")
    assert "vegetation" in groups("NEO_modis_ndvi") and "vegetation" in groups("greens")
    assert "temperature" in groups("thermal", "cmocean")
    assert "anomaly" in groups("vik") and "anomaly" not in groups("blues")


def test_colour_words():
    assert cls("rdbu")["words"] == ["red", "blue"]
    assert cls("blues")["words"] == ["white", "blue"]
    assert cls("balance", "cmocean")["words"] == ["red", "blue"]
    assert cls("set1")["words"] == []                    # categorical: no colour words


def test_lab_matches_colorspacious():
    # same constants as colorspacious, whose sRGB matrix maps white a hair off D65
    assert np.allclose(C.lab([[1, 1, 1], [0, 0, 0]] + RGB), [[99.998339, 0.007454, -0.011938], [0, 0, 0]] + REF["lab"],
                       atol=1e-5)


# ------------------------------------------------------------------ build
def test_build_embeds_classification():
    html = build_site.build()
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))
    maps = [m for c in data["collections"] for m in c["maps"]]
    assert len(maps) == sum(len(nc.list_cmaps(c)) for c in nc.collections())
    assert [t["key"] for t in data["types"]] == list(C.TYPES)
    assert [g["key"] for g in data["groups"]] == [g.key for g in C.GROUPS]
    for name, hexes, plain, ti, codes, words, basis in maps:
        assert 0 <= ti < len(C.TYPES) and 0 <= basis < len(C.BASES)
        assert all(0 <= code >> 2 < len(C.GROUPS) for code in codes)
    assert "__DATA__" not in html


# ------------------------------------------------- page colour maths (Node)
# Reference values from colorspacious 1.1.2 (CIELab, CAM02-UCS, and sRGB1+CVD
# at severity 100, clipped to [0, 1]).
RGB = [[1, 0, 0], [0, 0.5, 0.25], [0.2, 0.4, 0.8], [0.95, 0.9, 0.1], [0.5, 0.5, 0.5], [0.05, 0.02, 0.1]]
REF = {
    "lab": [[53.231387, 80.114403, 67.219999], [46.545065, -45.365229, 26.266705],
            [45.033626, 18.71992, -57.859881], [89.536155, -14.288892, 85.923757],
            [53.387971, 0.004459, -0.007141], [2.409502, 5.941479, -9.843665]],
    "ucs": [[60.04824, 38.68938, 24.319416], [47.416372, -22.680356, 13.187516],
            [46.020436, -7.093858, -30.307377], [91.037856, -7.334131, 33.631743],
            [56.027056, -1.261888, -0.759993], [6.286776, 4.511665, -10.239145]],
    "deuteranopia": [[0.64006, 0.565807, 0.0], [0.452422, 0.418703, 0.268234], [0.0, 0.39189, 0.791997],
                     [1.0, 0.895882, 0.199672], [0.5, 0.5, 0.5], [0.006371, 0.033833, 0.098103]],
    "protanopia": [[0.426608, 0.372654, 0.0], [0.500898, 0.453313, 0.22997], [0.156748, 0.446937, 0.814504],
                   [0.983241, 0.866122, 0.0], [0.5, 0.5, 0.5], [0.002266, 0.034396, 0.102746]],
    "tritanopia": [[1.0, 0.0, 0.058386], [0.0, 0.492033, 0.441007], [0.0, 0.495834, 0.561571],
                   [1.0, 0.834868, 0.768402], [0.5, 0.5, 0.5], [0.039161, 0.033743, 0.052179]],
}


def _run_page_js(snippet):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")
    with open(os.path.join(DOCS, "_template.html"), encoding="utf-8") as fh:
        html = fh.read()
    code = (html[html.index("// COLOUR START"):html.index("// COLOUR END")]
            + html[html.index("// DIAG START"):html.index("// DIAG END")] + snippet)
    out = subprocess.run([node, "-e", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_page_colour_science_matches_colorspacious():
    got = _run_page_js(f"""
      const rgb = {json.dumps(RGB)};
      const res = {{ lab: rgb.map(c => Colour.lab(...c)), ucs: rgb.map(c => Colour.ucs(...c)) }};
      for (const m of ["deuteranopia", "protanopia", "tritanopia"])
        res[m] = rgb.map(c => Array.from(Colour.simulate(Float64Array.from(c), m)));
      console.log(JSON.stringify(res));""")
    for key, ref in REF.items():
        assert np.allclose(got[key], ref, atol=1e-5), key


def test_page_diagnostics_verdicts():
    """The page's checks agree with the literature on well-known maps."""
    names = ["MPL_viridis", "batlow", "cet_l_kry", "rdylgn", "rainbow", "set1", "colorblind_10"]
    maps = {n: [nc.get(n).rgb.ravel().tolist(), cls(n)["type"]] for n in names}
    got = _run_page_js(f"""
      const maps = {json.dumps(maps)}, out = {{}};
      for (const [n, [a, t]] of Object.entries(maps)) {{
        const d = Diag.analyse(Float64Array.from(a), t, false);
        out[n] = {{ uniform: d.uniform, cvd: d.cvdFriendly, by: d.steps ? d.steps.by : null }};
      }}
      console.log(JSON.stringify(out));""")
    assert got["MPL_viridis"]["uniform"] and got["MPL_viridis"]["cvd"]
    assert got["batlow"]["uniform"] and got["batlow"]["cvd"]
    assert got["cet_l_kry"]["uniform"] and got["cet_l_kry"]["by"] == "lightness"   # Kovesi's criterion
    assert not got["rdylgn"]["cvd"]                  # red-green fails for deuteranopes
    assert not got["rainbow"]["uniform"] and not got["rainbow"]["cvd"]
    assert not got["set1"]["cvd"] and got["colorblind_10"]["cvd"]
