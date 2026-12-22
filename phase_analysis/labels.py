"""Human-readable tags for candidate phases, taken from their CIF files.

Candidate names in the caches are derived from CIF filenames
(``Cd_S.cif`` -> powder ``Cd_S.cif.xy`` / peaks ``Cd_S.csv``). Plots show the
filename always, plus a CIF-derived tag when one could be found. Tags are
stored next to the caches in a hidden sidecar (``.cif_labels.json``) so a
library keeps its labels without needing the CIFs on hand again.
"""

import json
import os
import re

SIDECAR = ".cif_labels.json"   # leading dot: the powder loader skips dotfiles

# Tried in order; first usable value wins.
CIF_TAG_KEYS = (
    "_chemical_name_systematic",
    "_chemical_formula_structural",
    "_chemical_name_mineral",
    "_chemical_formula_sum",
)

_CIF_ESCAPES = {r"\a": "α", r"\b": "β", r"\g": "γ", r"\d": "δ"}
_SUFFIXES = (".xy", ".csv", ".cif")


def _clean(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    for esc, ch in _CIF_ESCAPES.items():
        value = value.replace(esc, ch)
    value = re.sub(r"\s+", " ", value).strip()
    return "" if value in ("?", ".") else value


def read_cif_tag(path: str):
    """Return a short descriptive tag from a CIF, or None."""
    try:
        with open(path, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None

    found = {}
    i = 0
    while i < len(lines):
        parts = lines[i].split(None, 1)
        if parts and parts[0] in CIF_TAG_KEYS and parts[0] not in found:
            rest = parts[1] if len(parts) > 1 else ""
            if not rest.strip() and i + 1 < len(lines):
                nxt = lines[i + 1]
                if nxt.startswith(";"):          # multi-line text block
                    block, j = [nxt[1:]], i + 2
                    while j < len(lines) and not lines[j].startswith(";"):
                        block.append(lines[j])
                        j += 1
                    rest, i = " ".join(block), j
                else:
                    rest, i = nxt, i + 1
            found[parts[0]] = _clean(rest)
        i += 1

    for key in CIF_TAG_KEYS:
        if found.get(key):
            return found[key]
    return None


def base_name(name: str) -> str:
    """Strip cache suffixes: 'Cd_S.cif.xy' / 'Cd_S.csv' -> 'Cd_S'."""
    changed = True
    while changed:
        changed = False
        for suf in _SUFFIXES:
            if name.lower().endswith(suf):
                name, changed = name[:-len(suf)], True
    return name


def labels_from_cif_folder(folder: str) -> dict:
    """{cif basename: tag} for every CIF in the folder that has a usable tag."""
    labels = {}
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(".cif"):
            tag = read_cif_tag(os.path.join(folder, f))
            if tag:
                labels[f[:-4]] = tag
    return labels


def load_labels(*folders) -> dict:
    labels = {}
    for folder in folders:
        path = os.path.join(folder, SIDECAR) if folder else None
        if path and os.path.isfile(path):
            try:
                with open(path) as f:
                    labels.update(json.load(f))
            except (OSError, ValueError):
                pass
    return labels


def save_labels(labels: dict, *folders) -> int:
    """Merge labels into the sidecar of each existing folder. Returns count written."""
    n = 0
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        merged = load_labels(folder)
        merged.update(labels)
        try:
            with open(os.path.join(folder, SIDECAR), "w") as f:
                json.dump(merged, f, indent=1, ensure_ascii=False)
            n += 1
        except OSError:
            pass
    return n


def display_name(name: str, labels: dict | None) -> str:
    """Axis label: 'Tag (filename)' when a CIF tag is known, else the filename."""
    tag = (labels or {}).get(base_name(name))
    if not tag:
        return name
    return f"{tag} ({base_name(name)})".replace("$", r"\$")
