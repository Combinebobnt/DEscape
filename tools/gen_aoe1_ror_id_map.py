#!/usr/bin/env python3
"""
Regenerates descape/id_maps/aoe1_to_ror.json: for every Age of Empires (1997,
Rise of Rome) object id, the Return of Rome object id that shows it when an
Age of Empires 1.15 or Age of Empires: Definitive Edition `.aoescn` file is
drawn with Return of Rome's data (descape/id_map.py). Most AoE1 ids name
other objects in Return of Rome. AoE:DE keeps AoE1's ids (its classic .dat
names every placed one alike) and adds its own past them (shrubs, newer
trees, heroes): those rows come from its VER 4.5 empires.dat
(tools/_dat45.py) and carry `"from": "aoede"` and their class.

Rows come from a ladder of match keys, first hit wins, each row recording
which one hit (`how`):

- `hand`: _HAND_ROWS below, each with its reason.
- `unit`: the AoE1 string id plus 300000 is a Return of Rome string id (its
  own units, buildings and heroes are numbered so), or the AoE1 display name
  is a Return of Rome `code`. Same class, unless both agree on the row.
  Never decor, whose string ids collide.
- `forest`: an AoE1 tree that the 1997 data scatters on terrain t takes the
  densest tree Return of Rome scatters on t (terrain ids mean the same in both).
- `name`: display names equal on lowercase letters and digits.
- `name-nonum`: the same with a trailing number dropped ("Rock 4" to "Rock 1").
- `same-id`: the same id and class, decor and class 11 (corpses, missiles,
  smoke) excluded.
- `fallback`: in class 11 a corpse for a `Dead_*` object, else an invisible
  object; otherwise _CLASS_FALLBACK, else the lowest visible row of the class.

The `terrains` section (TASK-769) has a row for every named AoE:DE terrain
id (0-37), drawn (descape/id_map.py's drawn_terrain_ids()) and written by a mapped copy's tiles: `hand`
(_HAND_TERRAINS), `same` for AoE1's own ids 0-22, whose art Return of Rome
draws there, and `name` (words equal to AoE1's name, or to a Return of Rome
code past its first 38 ids). A hand or name row never targets a farm,
foundation, construction, hidden, obsolete or untextured terrain.

Reads the shipped descape/aoe1/ and descape/ror/ object catalogs and terrain
unit maps, Return of Rome's terrain texture map and classes, the 1997 install's string DLLs, AoE2:DE's English strings file
(Return of Rome's names) and AoE:DE's empires.dat and English strings. It is
not one of tools/regen_game_data.py's generators: run it by hand after
either game's tables are regenerated; tests/test_id_map.py then checks every
target exists.

    python3 tools/gen_aoe1_ror_id_map.py "<Age of Empires install>" "<AoE2DE install>" "<AoEDE install>" [--report FILE SCENARIO...]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import _dat45

from descape import id_map, legacy_content

DE_STRINGS = Path("resources/en/strings/key-value/key-value-strings-utf8.txt")
AOE1_DLLS = ("language.dll", "languagex.dll")
DECOR = 14
TREE = 15
# Corpses, missiles, smoke and rubble: ids diverge between the games, so no same-id key.
EFFECT = 11
_CORPSE = 26  # CARCH_D: an AoE1 Dead_* object's fallback
_INVISIBLE = 1733  # Projectile Lightning: no graphic, drawn only as an invisible-object marker
# Bumped by 300000, an AoE1 string id is Return of Rome's string id for the same unit.
ROR_STRING_OFFSET = 300000

# AoE1 id -> (Return of Rome id, reason). Ahead of every key, so a row here corrects one.
_HAND_ROWS: dict[int, tuple[int, str]] = {
    80: (1981, "Shallows: no shallows object in RoR; kelp is its nearest water decor"),
    343: (1250, "Dead tree is decor in AoE1, a tree (Tree (Dead)) in RoR"),
    **dict.fromkeys((167, 168, 170, 171, 172, 173, 174, 175, 176, 177), (301, "Grass Clump: RoR's Grass Patch, Green")),
    **dict.fromkeys((181, 182, 183), (710, "Bones: RoR's Skeleton")),
    **dict.fromkeys((178, 179, 180), (1033, "Desert Patch: RoR's Grass Patch, Dry")),
    **dict.fromkeys((187, 188, 189, 190, 191), (241, "Terrain crack: RoR's Cracks")),
    385: (1148, "Beach articles: RoR's Rock (Beach)"),
    **dict.fromkeys((150, 151, 152, 153), (2583, "Tree - Palm (single): RoR's Wax Palm")),
    140: (1717, "Tree - Beech: RoR has no beech; Birch is the nearest broadleaf"),
    134: (349, "Tree (plain): RoR's Tree (Oak)"),
    **dict.fromkeys((260, 263), (69, "Fish - Shore: RoR's Shore Fish")),
    60: (1029, "Lion - Tame: RoR has only the wild Lion"),
    94: (358, "Phalanx: RoR's Phalangite (string id + 300000), in another class"),
    **dict.fromkeys((115, 130, 131), (809, "Tree Stump: RoR's generic stump, decor there")),
    273: (272, "Cliffs_10: RoR's cliff consts stop at 09 (264-272); same cliff art"),
    396: (96, "Bird - Hawk (code Dragon): RoR's Hawk"),
    **dict.fromkeys((51, 301), (1796, "Fence-Wood/Fence-Stone: RoR's Wooden Fence (51 is Dock Age4 there)")),
    **dict.fromkeys((95, 96), (303, "Pigeon: RoR has no pigeon; Seagull is its nearest small bird")),
    236: (79, "Hero_Tower: RoR's Watch Tower, in another class"),
    **dict.fromkeys((241, 337), (_INVISIBLE, "Hero_Traitor_01/Space_Ship: no RoR kind; drawn invisible")),
    254: (_CORPSE, "Dead_Miner: a corpse (the unit key names RoR's Raft)"),
    # AoE:DE's own ids (aoede_entries), which no key matches past a grass patch or Oak Forest.
    **dict.fromkeys(range(402, 406), (1363, "Shrub Dry 1-4: RoR's Plant (Shrub, Dry), hidden from its palette but drawn")),
    **dict.fromkeys(range(406, 410), (1362, "Shrub Green 1-4: RoR's Plant (Shrub, Green)")),
    410: (1365, "Shrub Dead: RoR's Plant (Dead)"),
    **dict.fromkeys(range(411, 415), (1351, "Shrub Jungle 1-4: RoR's Plant (Jungle)")),
    416: (623, "Pebbles Grey: RoR has no pebbles; Rock 1"),
    417: (1148, "Pebbles Sand: RoR's Rock (Beach)"),
    418: (2731, "Tree Fir Blue (Forest): RoR has no fir; Spruce is the nearest conifer"),
    419: (1250, "Tree Fir Dead (Forest): RoR's Tree (Dead)"),
    **dict.fromkeys((420, 421), (2731, "Tree Spruce Red: RoR's Tree (Spruce)")),
    423: (1248, "Tree Oak Autumn (Forest): RoR's Tree (Oak Autumn)"),
    424: (2567, "Tree Ash (Forest): RoR has no ash; Tree (Oak Green) is the nearest broadleaf"),
    426: (1349, "Tree Olive (Forest): RoR's Tree (Olive)"),
    429: (350, "Tree Pine (Straggler): RoR's Tree (Pine Forest), as 428 by name"),
    430: (1347, "Tree Cypress (Forest): RoR's Tree (Cypress)"),
}
# AoE1 class -> Return of Rome id, for a class whose lowest visible row is a poor stand-in.
_CLASS_FALLBACK: dict[int, int] = {
    DECOR: 301,  # Grass Patch, Green: draws as low ground cover
    TREE: 411,  # Tree (Oak Forest)
}
HOWS = ("hand", "unit", "forest", "name", "name-nonum", "same-id", "fallback")

# Terrain id -> (Return of Rome terrain id, reason), ahead of the same and name keys (TASK-769).
_HAND_TERRAINS: dict[int, tuple[int, str]] = {
    21: (19, "Pine Edge: RoR's 21 is Snow Forest; Pine Forest"),
    **dict.fromkeys((24, 25), (41, "Grass Sand 1/2: sandy grass, RoR's Savannah")),
    26: (102, "Sand Rocky: RoR's Desert, Gravel"),
    **dict.fromkeys((27, 34), (6, "Sand Plain/Sand Dunes: AoE1's Desert art (g_des)")),
    28: (12, "Grass Gravel: grass first, RoR's Grass 2"),
    29: (70, "Gravel: RoR's Gravel Default"),
    30: (76, "Grass Dirt: grassy dirt, RoR's Dirt Mud (g_gr4)"),
    32: (24, "Road Stone: RoR's Road"),
    33: (78, "Road Sand: sand-coloured road, RoR's Road, Gravel (Desert)"),
    36: (88, "Forest Mesopotamian: AoE:DE gives it 35's ground texture and minimap colour"),
    37: (13, "Forest Oasis: AoE:DE gives it 13's ground texture and minimap colour"),
}
# A `name` terrain row's RoR side: AoE1's own names below this id, RoR codes from it up.
_FIRST_NEW_ROR_TERRAIN = 38


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _de_strings(path: Path) -> dict[int, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[0].isdigit():
            out[int(parts[0])] = parts[1].strip().strip('"')
    return out


def _norm(text: str, drop_number: bool = False) -> str:
    text = re.sub(r"[^a-z0-9]", "", text.lower())
    return re.sub(r"\d+$", "", text) if drop_number else text


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Matcher:
    def __init__(self, aoe1: dict, ror: dict, aoe1_names: dict[int, str], ror_names: dict[int, str],
                 aoe1_scatter: dict, ror_scatter: dict):
        self.a, self.r = aoe1, ror
        self.a_names, self.r_names = aoe1_names, ror_names
        self.by_sid = self._index(lambda v: v.get("string_id", -1) if v.get("string_id", -1) > 0 else None)
        self.by_code = self._index(lambda v: v["code"].lower())
        self.by_name = self._index(lambda v: _norm(self._r_name(v)) or None)
        self.by_name_nonum = self._index(lambda v: _norm(self._r_name(v), True) or None)
        self.forest = self._forest(aoe1_scatter, ror_scatter)

    def _r_name(self, v) -> str:
        return self.r_names.get(v.get("string_id", -1), "")

    def a_name(self, k: str) -> str:
        if "name" in self.a[k]:  # an AoE:DE-only id: its own strings file, not the 1997 DLLs
            return self.a[k]["name"]
        return self.a_names.get(self.a[k].get("string_id", -1), "")

    def _index(self, key):
        out = collections.defaultdict(list)
        for k, v in self.r.items():
            found = key(v)
            if found:
                out[found].append(k)
        return out

    def _best(self, cands, cls):
        pool = [c for c in cands if self.r[c]["class"] == cls]
        pool.sort(key=lambda c: (self.r[c].get("hidden", False), int(c)))
        return pool[0] if pool else None

    def _forest(self, aoe1_scatter, ror_scatter) -> dict[str, str]:
        out = {}
        for terrain, rows in sorted(aoe1_scatter.items(), key=lambda kv: int(kv[0])):
            trees = [e for e in ror_scatter.get(terrain, []) if self.r.get(str(e["id"]), {}).get("class") == TREE]
            if not trees:
                continue
            target = str(max(trees, key=lambda e: (e["density"], -e["id"]))["id"])
            for e in rows:
                if self.a.get(str(e["id"]), {}).get("class") == TREE:
                    out.setdefault(str(e["id"]), target)
        return out

    def _unit(self, k: str) -> str | None:
        v = self.a[k]
        cls, sid, name = v["class"], v.get("string_id", -1), self.a_name(k)
        if cls == DECOR:
            return None
        by_sid = self.by_sid.get(sid + ROR_STRING_OFFSET, []) if sid > 0 else []
        by_code = self.by_code.get(name.lower(), []) if name else []
        agreed = sorted(set(by_sid) & set(by_code), key=int)
        if agreed:
            return self._best(agreed, cls) or agreed[0]
        sid_hit, code_hit = self._best(by_sid, cls), self._best(by_code, cls)
        if sid_hit and code_hit and sid_hit != code_hit:
            return None
        return sid_hit or code_hit

    def _fallback(self, k: str) -> str | None:
        cls = self.a[k]["class"]
        if cls == EFFECT:
            return str(_CORPSE if self.a[k]["code"].lower().startswith("dead") else _INVISIBLE)
        if cls in _CLASS_FALLBACK:
            return str(_CLASS_FALLBACK[cls])
        visible = [r for r, v in self.r.items() if v["class"] == cls and not v.get("hidden") and not v.get("no_graphic")]
        return min(visible, key=int) if visible else None

    def row(self, k: str) -> tuple[str, str | None]:
        v = self.a[k]
        cls, name = v["class"], self.a_name(k)
        if int(k) in _HAND_ROWS:
            return "hand", str(_HAND_ROWS[int(k)][0])
        hit = self._unit(k)
        if hit:
            return "unit", hit
        if k in self.forest:
            return "forest", self.forest[k]
        for how, index, drop in (("name", self.by_name, False), ("name-nonum", self.by_name_nonum, True)):
            hit = self._best(index.get(_norm(name, drop), []), cls) if _norm(name, drop) else None
            if hit:
                return how, hit
        if cls not in (DECOR, EFFECT) and self.r.get(k, {}).get("class") == cls:
            return "same-id", k
        return "fallback", self._fallback(k)


def _words(text: str) -> tuple[str, ...]:
    return tuple(sorted(set(re.findall(r"[a-z0-9]+", text.lower()))))


def terrain_targets(ror_terrains: dict, ror_textures: dict, ror_classes: dict) -> set[int]:
    """RoR terrains a hand or name row may draw: textured, not hidden or obsolete, not excluded."""
    return {
        int(k) for k, v in ror_terrains.items()
        if k in ror_textures and not v.get("hidden") and "OBSOLETE" not in v["code"]
        and ror_classes.get(k, {}).get("family") != "obsolete" and int(k) not in id_map.EXCLUDED_TERRAIN_TARGETS
    }


def terrain_rows(aoede_names: list[str], aoe1_terrains: dict, ror_terrains: dict, targets: set[int]) -> dict[str, dict]:
    """A row for every named AoE:DE terrain id: `hand`, then `same` for AoE1's own
    ids (RoR draws AoE1's art there), then `name` (sorted lowercase words equal
    to AoE1's name or to a target RoR code at _FIRST_NEW_ROR_TERRAIN and up)."""
    by_words: dict[tuple[str, ...], int] = {}
    for k in sorted(aoe1_terrains, key=int):
        by_words.setdefault(_words(aoe1_terrains[k]["code"]), int(k))
    for k in sorted(t for t in targets if t >= _FIRST_NEW_ROR_TERRAIN):
        by_words.setdefault(_words(ror_terrains[str(k)]["code"]), k)
    rows = {}
    for tid, name in enumerate(aoede_names):
        if not name:
            continue
        if tid in _HAND_TERRAINS:
            how, target = "hand", _HAND_TERRAINS[tid][0]
        elif str(tid) in aoe1_terrains:
            how, target = "same", tid
        elif _words(name) in by_words:
            how, target = "name", by_words[_words(name)]
        else:
            raise SystemExit(f"terrain {tid} {name!r}: no row; add a _HAND_TERRAINS entry")
        if how != "same" and target not in targets:
            raise SystemExit(f"terrain {tid} {name!r}: {how} target {target} is not a drawable RoR terrain")
        rows[str(tid)] = {"ror": target, "how": how}
    return rows


def aoede_entries(aoede_install: Path, aoe1: dict) -> dict[str, dict]:
    """Catalog-shaped entries for the ids AoE:DE's empires.dat adds past the 1997 catalog."""
    dat, strings_file = aoede_install / _dat45.DAT, aoede_install / _dat45.STRINGS
    if not dat.is_file() or not strings_file.is_file():
        raise SystemExit(f"no {_dat45.DAT} and {_dat45.STRINGS} under {aoede_install}")
    names = _dat45.strings(strings_file)
    out = {}
    for uid, unit in sorted(_dat45.units(dat).items()):
        if str(uid) not in aoe1:
            out[str(uid)] = {**unit, "name": names.get(unit["string_id"], "")}
    return out


def build(aoe1_install: Path, aoe2de_install: Path, aoede_install: Path) -> tuple[dict, Matcher]:
    tables = {
        "aoe1_catalog": REPO / "descape/aoe1/object_catalog.json",
        "ror_catalog": REPO / "descape/ror/object_catalog.json",
        "aoe1_scatter": REPO / "descape/aoe1/terrain_unit_map.json",
        "ror_scatter": REPO / "descape/ror/terrain_unit_map.json",
        "ror_textures": REPO / "descape/ror/terrain_texture_map.json",
        "ror_terrain_classes": REPO / "descape/ror/terrain_classes.json",
    }
    strings_file = aoe2de_install / DE_STRINGS
    if not strings_file.is_file():
        raise SystemExit(f"no {DE_STRINGS} under {aoe2de_install}")
    aoe1_names, _lang = legacy_content._read_strings(aoe1_install, AOE1_DLLS)
    if not aoe1_names:
        raise SystemExit(f"no {' or '.join(AOE1_DLLS)} string table under {aoe1_install}")
    aoe1 = _load(tables["aoe1_catalog"])["objects"]
    aoede = aoede_entries(aoede_install, aoe1)
    matcher = Matcher(
        {**aoe1, **aoede}, _load(tables["ror_catalog"])["objects"],
        aoe1_names, _de_strings(strings_file),
        _load(tables["aoe1_scatter"])["terrains"], _load(tables["ror_scatter"])["terrains"],
    )
    units = {}
    for k in sorted(matcher.a, key=int):
        how, target = matcher.row(k)
        if target is not None:
            units[k] = {"ror": int(target), "how": how}
            if k in aoede:
                units[k].update({"from": "aoede", "class": aoede[k]["class"]})
    ror_terrains = _load(tables["ror_catalog"])["terrains"]
    targets = terrain_targets(
        ror_terrains, _load(tables["ror_textures"])["mapping"], _load(tables["ror_terrain_classes"])["classes"]
    )
    terrains = terrain_rows(
        _dat45.terrains(aoede_install / _dat45.DAT), _load(tables["aoe1_catalog"])["terrains"], ror_terrains, targets
    )
    source = {name: _sha256(path) for name, path in tables.items()}
    source["aoe2de_strings"] = _sha256(strings_file)
    source["aoede_dat"] = _sha256(aoede_install / _dat45.DAT)
    source["aoede_strings"] = _sha256(aoede_install / _dat45.STRINGS)
    for dll in AOE1_DLLS:
        found = legacy_content._find(aoe1_install, dll)
        if found is not None and found.is_file():
            source[dll] = _sha256(found)
    table = {
        "_comment": "AoE1 (and AoE:DE) object id -> the Return of Rome id that shows it, and the key that "
                    "matched (tools/gen_aoe1_ror_id_map.py); terrains likewise, drawn and written by a mapped copy. Factual id "
                    "correspondence, no game text.",
        "_source": source,
        "terrains": terrains,
        "units": units,
    }
    return table, matcher


def report(table: dict, matcher: Matcher, scenarios: list[Path]) -> str:
    from descape import scenario_io

    lines = ["# AoE1 to Return of Rome id map: coverage", ""]
    rows = collections.Counter(row["how"] for row in table["units"].values())
    missing = sorted((k for k in matcher.a if k not in table["units"]), key=int)
    lines += [f"Catalog rows by key: {dict(rows)}; no row: {missing}", ""]
    terrain_by = collections.Counter(row["how"] for row in table["terrains"].values())
    lines += [f"Terrain rows by key: {dict(terrain_by)}", ""]
    seen, total = set(), collections.Counter()
    lines += ["| File | Units | Ids | " + " | ".join(HOWS) + " | no row |", "|" + "---|" * (len(HOWS) + 4)]
    for path in scenarios:
        digest = _sha256(path)
        if digest in seen:
            continue
        seen.add(digest)
        loaded = scenario_io.load_map_and_units(path)
        placed = collections.Counter(str(u.unit_const) for units in loaded.unit_manager.units for u in units)
        total.update(placed)
        lines.append(_report_row(path.name, placed, table))
    lines.append(_report_row(f"**all {len(seen)}**", total, table))
    outside = sorted((k for k in total if k not in matcher.a), key=int)
    lines += ["", f"Placed ids outside the AoE1 catalog: {outside or 'none'}"]
    return "\n".join(lines) + "\n"


def _report_row(name: str, placed: collections.Counter, table: dict) -> str:
    by = collections.Counter()
    for k, n in placed.items():
        by[table["units"][k]["how"] if k in table["units"] else "none"] += n
    tot = sum(placed.values()) or 1
    cells = [f"{by[h]} ({100 * by[h] / tot:.0f}%)" for h in HOWS]
    return f"| {name} | {sum(placed.values())} | {len(placed)} | " + " | ".join(cells) + f" | {by['none']} |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("aoe1_install", type=Path, help="the 1997 Age of Empires install (language.dll)")
    parser.add_argument("aoe2de_install", type=Path, help="the AoE2:DE install (resources/en/strings/...)")
    parser.add_argument("aoede_install", type=Path, help="the AoE:DE install (Data/empires.dat, Data/Localization/en)")
    parser.add_argument("--out", type=Path, default=REPO / "descape/id_maps/aoe1_to_ror.json")
    parser.add_argument("--report", type=Path, help="write a coverage report over SCENARIO files here")
    parser.add_argument("scenarios", type=Path, nargs="*")
    args = parser.parse_intermixed_args()
    table, matcher = build(args.aoe1_install, args.aoe2de_install, args.aoede_install)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(table['units'])} rows {dict(collections.Counter(r['how'] for r in table['units'].values()))}")
    print(f"  {len(table['terrains'])} terrain rows {dict(collections.Counter(r['how'] for r in table['terrains'].values()))}")
    if args.report:
        args.report.write_text(report(table, matcher, args.scenarios), encoding="utf-8")
        print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
