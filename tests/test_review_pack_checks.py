"""Every review pack generator's `--check`, run as a hand run runs it.

A pack whose check has drifted is worse than no pack: its verdicts still read
as evidence (tools/REVIEW_PACK.md). So `ROWS` holds one row per
`tools/gen_*review_pack*.py` command line, and `test_pack_check_passes` runs
each in its own child (testkit/pack_check_run.py): the tool's main() setup runs
as in a hand run, its art caches are freed on exit, and no game activation
leaks into the worker. A child writes derived-data caches to the developer's
own cache folder, as a hand run does.

A row's `needs` are resolved here before the child starts, and a missing one
skips with its reason. Legacy installs and private sources are opt-in
environment variables, copied at import because the autouse settings fixture
deletes them before any test runs:

- AOC_INSTALL_PATH, HD_INSTALL_PATH, AOE1_INSTALL_PATH: the 1999 game, HD
  Edition and Age of Empires installs.
- DESCAPE_PACK_AOEDE_IDMAP: Age of Empires: Definitive Edition's Corlis.aoescn.
- DESCAPE_PACK_MOD_PROFILE: an AoE2:DE profile with the mod art pack's two mods
  enabled, passed to it as AOE2DE_PROFILE_PATH.

`test_every_pack_check_has_a_row` (quick tier, AST only) keeps the table
complete: a new generator with `--check`, a new `choices=` value or a required
argument no row supplies fails it until a row covers it.
"""

from __future__ import annotations

import ast
import glob
import importlib.util
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

import conftest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
COVERED_FILE = Path(__file__).resolve().parent / "test_review_pack.py"

# Read before the autouse fixture deletes them (collection runs first, as tests/test_hd_game_root.py relies on).
_OPT_IN = {
    "aoc": ("AOC_INSTALL_PATH", "AOC_INSTALL_PATH", "the 1999 game's install"),
    "hd": ("HD_INSTALL_PATH", "HD_INSTALL_PATH", "the HD Edition install"),
    "aoe1": ("AOE1_INSTALL_PATH", "AOE1_INSTALL_PATH", "the Age of Empires install"),
    "aoede_idmap": ("DESCAPE_PACK_AOEDE_IDMAP", "DESCAPE_PACK_AOEDE_IDMAP", "Corlis.aoescn"),
    "mod_profile": ("DESCAPE_PACK_MOD_PROFILE", "AOE2DE_PROFILE_PATH", "a profile with the pack's mods enabled"),
}
_OPT_IN_VALUES = {key: os.environ.get(src, "") for key, (src, _dst, _what) in _OPT_IN.items()}
TAIL_LINES = 40
_CHILD_DROP_PREFIXES = ("DESCAPE_PACK_", "DESCAPE_GBG_")
_CHILD_DROP = frozenset({"AOE2DE_PROFILE_PATH", "DESCAPE_STALL_DUMP", "DESCAPE_PERF_TRACE"})


@dataclass(frozen=True)
class XFail:
    """A filed failure: the child must exit 1 with every pinned line and the count."""

    task: str
    cause: str
    lines: tuple[str, ...]
    count: int


@dataclass(frozen=True)
class PackCheck:
    tool: str  # a tools/ file stem
    args: tuple[str, ...] = ()
    needs: frozenset[str] = frozenset({"install"})
    prepare: Callable[[Path, dict], list[str]] | None = None
    supplies: tuple[str, ...] = ()  # required flags `prepare` provides
    covered_by: str | None = None  # a test in test_review_pack.py runs this check in-process
    xfail: XFail | None = None
    timeout: int = 300

    def name(self) -> str:
        short = self.tool.removeprefix("gen_").removesuffix("_review_pack")
        return "-".join([short, *(a for a in self.args if not a.startswith("--"))])


def _needs(*keys: str) -> frozenset[str]:
    return frozenset({"install", *keys})


def _wedge_source(tmp_path: Path, env: dict) -> list[str]:
    """Builds the public stand-in for the pack's private source map (testkit/wedge_source.py)."""
    out = tmp_path / "wedge_source.aoe2scenario"
    proc = subprocess.run(
        [sys.executable, "-m", "testkit.wedge_source", str(out)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=False,
    )
    if proc.returncode != 0:
        pytest.fail(f"testkit.wedge_source exited {proc.returncode}:\n{_tail(proc.stdout + proc.stderr)}")
    return ["--source", str(out)]


_GRP_COVERED = {
    "shadow_band": "test_gen_review_pack_check_passes",
    "ground_texture": "test_ground_texture_pack_check_passes",
    "sloped_mip": "test_sloped_mip_pack_check_passes",
    "sloped_fine": "test_sloped_fine_pack_check_passes",
    "ground_borders": "test_ground_borders_pack_check_passes",
    "sprite_shrink": "test_sprite_shrink_pack_check_passes",
    "sprite_grow": "test_sprite_grow_pack_check_passes",
    "garrison_flags": "test_garrison_flags_pack_check_passes",
    "particle_doodads": "test_particle_doodads_pack_check_passes",
    "native_tier": "test_native_tier_pack_check_passes",
    "unit_state": "test_unit_state_pack_check_passes",
}

ROWS: tuple[PackCheck, ...] = (
    *(PackCheck("gen_review_pack", ("--pack", pack), covered_by=test) for pack, test in _GRP_COVERED.items()),
    PackCheck("gen_ground_zoom_review_pack", covered_by="test_ground_views_pack_check_passes"),
    PackCheck("gen_clipped_sprite_review_pack", covered_by="test_clipped_sprite_pack_check_passes"),
    PackCheck("gen_instruction_box_review_pack", covered_by="test_instruction_box_pack_check_passes"),
    PackCheck("gen_aoe1_id_map_review_pack", ("--source", "somin"), _needs("aoe1")),
    PackCheck("gen_aoe1_id_map_review_pack", ("--source", "aoescn"), _needs("aoede_idmap")),
    PackCheck("gen_aoe1_review_pack", needs=_needs("aoe1")),
    PackCheck("gen_blocker_review_pack"),
    PackCheck("gen_building_faces_review_pack", needs=_needs("native")),
    PackCheck(
        "gen_civ_art_review_pack",
        needs=_needs(
            "examples:2_Joan_coop_2_v0_15.aoe2scenario",
            "examples:old-allies-final-v2.aoe2scenario",
            "examples:ring75_v0_scx_resaved.aoe2scenario",
        ),
    ),
    PackCheck("gen_classic_art_review_pack", needs=_needs("aoc", "examples:atilla_1.scn", "examples:*.scx2")),
    PackCheck("gen_classic_terrain_review_pack", needs=_needs("aoc", "examples:atilla_1.scn", "examples:wallace_5.scn")),
    PackCheck("gen_cliff_run_review_pack"),
    PackCheck("gen_coarse_reduce_review_pack", needs=_needs("native", "qt", "examples:old-allies-final-v2.aoe2scenario")),
    PackCheck("gen_doodad_review_pack", needs=_needs("qt")),
    PackCheck("gen_edge_ticks_review_pack", needs=_needs("qt")),
    PackCheck("gen_fish_review_pack", needs=_needs("qt")),
    PackCheck("gen_fish_ring_review_pack", needs=_needs("qt")),
    PackCheck("gen_flat_cliffs_review_pack", ("--game", "aoe2")),
    PackCheck("gen_flat_cliffs_review_pack", ("--game", "aoe1"), _needs("aoe1")),
    PackCheck("gen_flat_structures_review_pack"),
    PackCheck(
        "gen_gbg_shell_review_pack", needs=_needs("profile", "genieutils"),
        xfail=XFail("TASK-820", "sibling-file inject over its localized ceiling",
                    ("FAIL: inject sibling-file on b: changed ",), 1),
    ),
    PackCheck(
        "gen_grid_review_pack",
        xfail=XFail(
            "TASK-817", "grid-over-sprites reaches no unit body",
            tuple(f"FAIL: grid-over-sprites is too faint on the unit in {f}" for f in ("figure_b", "figure_c", "keep"))
            + tuple(f"FAIL: no-occlusion is not smaller than grid-over-sprites on {f}"
                    for f in ("figure_b", "figure_c", "keep", "rise_a", "rise_b", "step")),
            9,
        ),
    ),
    PackCheck(
        "gen_hd_review_pack", needs=_needs("hd"), timeout=540,
        xfail=XFail("TASK-821", "tree-remap part alone changes no frame",
                    ("FAIL: part tree-remap: alone it changes [], expected ['d', 'e', 'g']",), 1),
    ),
    PackCheck("gen_height_reuse_review_pack", needs=_needs("native")),
    PackCheck("gen_hero_glow_review_pack"),
    PackCheck("gen_hover_outline_review_pack", needs=_needs("qt")),
    PackCheck(
        "gen_marker_review_pack",
        xfail=XFail("TASK-818", "no-skip inject changes no pixels", ("FAIL: inject no-skip: changed no pixels",), 1),
    ),
    PackCheck("gen_mod_art_review_pack", needs=_needs("mod_profile")),
    PackCheck("gen_pasture_review_pack"),
    PackCheck("gen_selection_review_pack", needs=_needs("qt")),
    PackCheck("gen_ship_sails_review_pack"),
    PackCheck("gen_stack_badge_review_pack", needs=_needs("qt")),
    PackCheck("gen_start_upgrade_review_pack", needs=_needs("examples:blank_map.aoe2scenario")),
    PackCheck("gen_static_span_review_pack", needs=_needs("qt")),
    PackCheck("gen_tie_building_review_pack", needs=_needs("qt")),
    PackCheck(
        "gen_trigger_overlay_review_pack", needs=_needs("qt"),
        xfail=XFail(
            "TASK-819", "its injects change no pixels",
            tuple(f"FAIL: inject {i}: changed no pixels" for i in ("quad", "offset", "short")),
            6,
        ),
    ),
    PackCheck("gen_trigger_unit_ref_review_pack", needs=_needs("qt")),
    PackCheck("gen_unit_art_review_pack"),
    PackCheck("gen_wall_shapes_review_pack", ("--pack", "shapes")),
    PackCheck("gen_wall_shapes_review_pack", ("--pack", "junctions"), _needs("examples:C2_ElCid_coop_2_v0_13.aoe2scenario")),
    PackCheck("gen_waterfall_review_pack", needs=_needs("examples:R4_LeLoi_4.aoe2scenario")),
    PackCheck("gen_wedge_review_pack", needs=_needs("qt"), prepare=_wedge_source, supplies=("--source",)),
)

# Generators with `--check` that no row runs, each with its reason.
EXEMPT: dict[str, str] = {}

# `choices=` arguments that are not variants of what --check measures.
NOT_VARIANTS: dict[tuple[str, str], str] = {
    ("*", "--inject"): "the injects are check()'s own",
    ("gen_review_pack", "--sloped-pct"): "check() measures the default step only",
}


# ------------------------------------------------------------------ the run


def _tail(text: str) -> str:
    return "\n".join(text.splitlines()[-TAIL_LINES:])


def _missing(need: str) -> str | None:
    """Why `need` is not met here, or None."""
    if need == "install":
        from descape import asset_source

        return None if asset_source.get_install_path() else "no AoE2:DE install (AOE2DE_INSTALL_PATH)"
    if need == "profile":
        from descape import content_roots

        return None if content_roots.profile_path() else "no AoE2:DE profile visible from the install"
    if need == "native":
        from descape import composite_backend

        return None if composite_backend.native is not None else f"native kernel: {composite_backend.describe()}"
    if need == "qt":
        return None if conftest.PYQT5_AVAILABLE else "PyQt5 not importable"
    if need == "genieutils":
        return None if importlib.util.find_spec("genieutils") else "genieutils not importable"
    if need.startswith("examples:"):
        name = need.removeprefix("examples:")
        return None if glob.glob(str(ROOT / "examples" / name)) else f"examples/{name} missing"
    if need in _OPT_IN:
        src, _dst, what = _OPT_IN[need]
        return None if _OPT_IN_VALUES[need] else f"{what}: set {src}"
    raise AssertionError(f"unknown need {need!r}")


def _child_env(row: PackCheck, tmp_path: Path) -> dict:
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["TMPDIR"] = str(tmp_path / "tmp")
    (tmp_path / "tmp").mkdir(exist_ok=True)
    # A developer's per-tool source pick or debug dump must not reach a child: rows get only their opt-ins.
    for name in list(env):
        if name.startswith(_CHILD_DROP_PREFIXES) or name in _CHILD_DROP:
            del env[name]
    for key, (_src, dst, _what) in _OPT_IN.items():
        if key in row.needs:
            env[dst] = _OPT_IN_VALUES[key]
    if "profile" in row.needs:
        from descape import content_roots

        env["AOE2DE_PROFILE_PATH"] = str(content_roots.profile_path())
    return env


def judge(row: PackCheck, returncode: int, output: str) -> tuple[str, str]:
    """('pass' | 'xfail' | 'fail', message) for one child's result."""
    if row.xfail is None:
        if returncode == 0:
            return "pass", ""
        return "fail", f"{row.name()} --check exited {returncode}:\n{_tail(output)}"
    xf = row.xfail
    if returncode == 0:
        return "fail", f"{row.name()} --check passed: {xf.task} is fixed, drop the xfail"
    lines = output.splitlines()
    missing = [p for p in xf.lines if not any(line.startswith(p) for line in lines)]
    counted = re.search(rf"(?<!\d){xf.count} check\(s\) failed", output) is not None
    if returncode == 1 and not missing and counted:
        return "xfail", f"{xf.task}: {xf.cause}"
    why = [f"exit {returncode}"] + [f"missing line {p!r}" for p in missing]
    if not counted:
        why.append(f"not '{xf.count} check(s) failed'")
    return "fail", f"{row.name()} no longer fails as {xf.task} filed ({'; '.join(why)}):\n{_tail(output)}"


_RUN_ROWS = [row for row in ROWS if row.covered_by is None]


@pytest.mark.slow
@pytest.mark.corpus
@pytest.mark.parametrize("row", _RUN_ROWS, ids=[row.name() for row in _RUN_ROWS])
def test_pack_check_passes(row: PackCheck, tmp_path: Path) -> None:
    for need in sorted(row.needs):
        reason = _missing(need)
        if reason:
            pytest.skip(reason)
    env = _child_env(row, tmp_path)
    extra = row.prepare(tmp_path, env) if row.prepare else []
    cmd = [
        sys.executable, "-m", "testkit.pack_check_run", "--config-dir", str(tmp_path / "config"),
        str(TOOLS / f"{row.tool}.py"), *row.args, *extra,
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=row.timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{row.name()} --check ran past {row.timeout} s")
    verdict, message = judge(row, proc.returncode, proc.stdout + proc.stderr)
    if verdict == "xfail":
        pytest.xfail(message)
    if verdict == "fail":
        pytest.fail(message)


# ------------------------------------------------------------------ the lint


@dataclass
class _Arg:
    flag: str
    choices: tuple[str, ...] | None  # None: no choices=
    unresolved: bool
    required: bool
    default: str | None


def _module_dict_keys(tree: ast.Module) -> dict[str, tuple[str, ...]]:
    """Module-level dict literals with string keys, less any one a subscript assignment grows later."""
    grown = {
        t.value.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
        for t in node.targets if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
    }
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            keys = node.value.keys
            if all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in keys):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id not in grown:
                        out[target.id] = tuple(k.value for k in keys)
    return out


def _resolve_choices(node: ast.expr, dicts: dict[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    if isinstance(node, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) for e in node.elts):
        return tuple(str(e.value) for e in node.elts)
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sorted"
        and len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id in dicts
    ):
        return tuple(sorted(dicts[node.args[0].id]))
    return None


def parser_args(path: Path) -> list[_Arg]:
    """Every add_argument() in a tool, from its source alone: an option by its long flag, a positional
    by its name (always required)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    dicts = _module_dict_keys(tree)
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        names = [str(a.value) for a in node.args if isinstance(a, ast.Constant)]
        flag = next((n for n in names if n.startswith("--")), names[0] if names else None)
        if flag is None:
            continue
        kw = {k.arg: k.value for k in node.keywords}
        choices = unresolved = None
        if "choices" in kw:
            choices = _resolve_choices(kw["choices"], dicts)
            unresolved = choices is None
        required = (isinstance(kw.get("required"), ast.Constant) and kw["required"].value is True) or (
            not flag.startswith("-") and not (isinstance(kw.get("nargs"), ast.Constant) and kw["nargs"].value in ("?", "*"))
        )
        default = kw.get("default")
        out.append(_Arg(
            flag, choices, bool(unresolved), required,
            str(default.value) if isinstance(default, ast.Constant) else None,
        ))
    return out


def _value(args: tuple[str, ...], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def completeness_findings(tools_dir: Path, rows, exempt: dict, not_variants: dict, covered_file: Path) -> list[str]:
    findings = []
    tools = {p.stem: p for p in sorted(tools_dir.glob("gen_*review_pack*.py"))}
    by_tool: dict[str, list] = {}
    for row in rows:
        by_tool.setdefault(row.tool, []).append(row)
        if row.tool not in tools:
            findings.append(f"{row.name()}: no tools/{row.tool}.py")
    findings.extend(f"{name}: both in the table and exempt" for name in sorted(set(by_tool) & set(exempt)))
    findings.extend(f"{name}: exempt, but no tools/{name}.py" for name in sorted(set(exempt) - set(tools)))
    for stem, flag in sorted(not_variants):
        if stem != "*" and (stem not in tools or all(a.flag != flag for a in parser_args(tools[stem]))):
            findings.append(f"{stem} {flag}: listed as not a variant, but no such argument")
    covered_tests = set(re.findall(r"^def (test_\w+)", covered_file.read_text(encoding="utf-8"), re.M))
    findings.extend(
        f"{row.name()}: covered_by {row.covered_by} is no test in {covered_file.name}"
        for row in rows
        if row.covered_by is not None and row.covered_by not in covered_tests
    )
    for stem, path in tools.items():
        args = parser_args(path)
        if not any(a.flag == "--check" for a in args):
            continue
        if stem in exempt:
            continue
        tool_rows = by_tool.get(stem)
        if not tool_rows:
            findings.append(f"{stem}: has --check and no row (add one, or exempt it with a reason)")
            continue
        for a in args:
            if a.required:
                findings.extend(
                    f"{row.name()}: supplies no required {a.flag}"
                    for row in tool_rows
                    if a.flag not in row.args and a.flag not in row.supplies
                )
            if a.choices is None and not a.unresolved:
                continue
            if (stem, a.flag) in not_variants or ("*", a.flag) in not_variants:
                continue
            if a.unresolved:
                findings.append(f"{stem} {a.flag}: choices= is not a literal or sorted(<module dict>)")
                continue
            covered = {_value(row.args, a.flag) or a.default for row in tool_rows}
            findings.extend(f"{stem} {a.flag} {c}: no row runs it" for c in a.choices if c not in covered)
    return findings


def test_every_pack_check_has_a_row() -> None:
    assert completeness_findings(TOOLS, ROWS, EXEMPT, NOT_VARIANTS, COVERED_FILE) == []


# ------------------------------------------------------------------ contract


def _tools_copy(tmp_path: Path) -> Path:
    out = tmp_path / "tools"
    out.mkdir()
    for path in TOOLS.glob("gen_*review_pack*.py"):
        (out / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return out


def _append(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + "\n" + text + "\n", encoding="utf-8")


def _lint(tools: Path, rows=ROWS) -> list[str]:
    return completeness_findings(tools, rows, EXEMPT, NOT_VARIANTS, COVERED_FILE)


def test_lint_reports_each_gap_on_a_copy_of_tools(tmp_path: Path) -> None:
    tools = _tools_copy(tmp_path)
    assert _lint(tools) == []

    assert _lint(tools, tuple(r for r in ROWS if r.tool != "gen_blocker_review_pack")) == [
        "gen_blocker_review_pack: has --check and no row (add one, or exempt it with a reason)"
    ]
    (tools / "gen_new_review_pack.py").write_text('parser.add_argument("--check", action="store_true")\n')
    _append(tools / "gen_wall_shapes_review_pack.py", 'PACKS = {"junctions": 1, "shapes": 2, "corners": 3}')
    _append(tools / "gen_cliff_run_review_pack.py", 'parser.add_argument("--side", choices=("left", "right"))')
    _append(tools / "gen_marker_review_pack.py", 'parser.add_argument("--kind", choices=list(KINDS))')
    _append(tools / "gen_hero_glow_review_pack.py", 'parser.add_argument("--source", type=Path, required=True)')
    bogus = PackCheck("gen_ship_sails_review_pack", covered_by="test_no_such_test")
    assert sorted(_lint(tools, (*ROWS, bogus))) == sorted([
        "gen_new_review_pack: has --check and no row (add one, or exempt it with a reason)",
        "gen_wall_shapes_review_pack --pack corners: no row runs it",
        "gen_cliff_run_review_pack --side left: no row runs it",
        "gen_cliff_run_review_pack --side right: no row runs it",
        "gen_marker_review_pack --kind: choices= is not a literal or sorted(<module dict>)",
        "hero_glow: supplies no required --source",
        "ship_sails: covered_by test_no_such_test is no test in test_review_pack.py",
    ])


def test_lint_reports_stale_and_conflicting_entries(tmp_path: Path) -> None:
    tools = _tools_copy(tmp_path)
    rows = (*ROWS, PackCheck("gen_gone_review_pack"))
    exempt = {"gen_blocker_review_pack": "r", "gen_old_review_pack": "r"}
    not_variants = {**NOT_VARIANTS, ("gen_marker_review_pack", "--mode"): "r"}
    assert sorted(completeness_findings(tools, rows, exempt, not_variants, COVERED_FILE)) == sorted([
        "gone: no tools/gen_gone_review_pack.py",
        "gen_blocker_review_pack: both in the table and exempt",
        "gen_old_review_pack: exempt, but no tools/gen_old_review_pack.py",
        "gen_marker_review_pack --mode: listed as not a variant, but no such argument",
    ])


def test_lint_reads_a_short_flag_first_a_positional_and_a_grown_dict(tmp_path: Path) -> None:
    tools = _tools_copy(tmp_path)
    (tools / "gen_new_review_pack.py").write_text('parser.add_argument("-c", "--check", action="store_true")\n')
    _append(tools / "gen_blocker_review_pack.py", 'parser.add_argument("source")')
    _append(tools / "gen_wall_shapes_review_pack.py", 'PACKS["corners"] = 3')
    assert sorted(_lint(tools)) == sorted([
        "gen_new_review_pack: has --check and no row (add one, or exempt it with a reason)",
        "blocker: supplies no required source",
        "gen_wall_shapes_review_pack --pack: choices= is not a literal or sorted(<module dict>)",
    ])


def test_lint_counts_a_default_as_its_variant_and_exempts_injects(tmp_path: Path) -> None:
    tools = _tools_copy(tmp_path)
    rows = (*(r for r in ROWS if r.args != ("--game", "aoe2")), PackCheck("gen_flat_cliffs_review_pack"))
    assert _lint(tools, rows) == []
    rows = tuple(r for r in ROWS if r.args != ("--game", "aoe1"))
    assert _lint(tools, rows) == ["gen_flat_cliffs_review_pack --game aoe1: no row runs it"]


_FILED = XFail("TASK-1", "cause", ("FAIL: inject a: changed no pixels",), 1)
_ROW = PackCheck("gen_marker_review_pack", xfail=_FILED)
_OUT = "FAIL: inject a: changed no pixels\nSystemExit: 1 check(s) failed\n"


def test_a_filed_failure_xfails_only_as_filed() -> None:
    assert judge(_ROW, 1, _OUT)[0] == "xfail"
    assert judge(_ROW, 0, "OK")[1].endswith("TASK-1 is fixed, drop the xfail")
    assert judge(_ROW, 1, _OUT.replace("inject a", "inject b"))[0] == "fail"
    assert judge(_ROW, 1, _OUT.replace("1 check(s)", "2 check(s)"))[0] == "fail"
    assert judge(_ROW, 1, _OUT.replace("1 check(s)", "11 check(s)"))[0] == "fail"
    assert judge(_ROW, 2, _OUT)[0] == "fail"
    assert judge(PackCheck("gen_marker_review_pack"), 1, _OUT)[0] == "fail"
