"""Qt-free helpers for the dialog: colours, labels, project state, cell lookup."""

from __future__ import annotations

import json

from .builder import BuildResult, TypeInfo
from .mdff import expand_system

DISPLAY_MODES = {
    "none": "Off",
    "charge_colours": "Colour atoms by charge",
    "charge_labels": "Colour by charge + charge labels",
    "type_labels": "Atom-type labels",
}

MAX_LABELS = 3000


def charge_colour(q, limit=1.0):
    """Red (negative) - white - blue (positive) hex colour, as in ESP maps."""
    limit = limit if limit > 0 else 1.0
    t = max(-1.0, min(1.0, q / limit))
    if t >= 0:
        r, g, b = round(255 * (1 - t)), round(255 * (1 - t)), 255
    else:
        r, g, b = 255, round(255 * (1 + t)), round(255 * (1 + t))
    return f"#{r:02x}{g:02x}{b:02x}"


def charge_colours(charges):
    if not charges:
        return {}
    limit = max(abs(q) for q in charges) or 1.0
    limit = min(limit, 1.0)
    return {i: charge_colour(q, limit) for i, q in enumerate(charges)}


def per_atom_data(mdff):
    """(types, charges) for every host atom from an mdff description."""
    types, charges = [], []
    for mt, _copy, _first in expand_system(mdff):
        for atom in mt["atoms"]:
            types.append(atom["type"])
            charges.append(atom["charge"])
    return types, charges


def molecule_fingerprint(mol):
    """Topology fingerprint: atom count, elements, formal charges, and bond orders.

    Lists only: it is compared with the copy read back from the project's JSON.
    """
    if mol is None:
        return None
    atoms = [
        [a.GetSymbol(), a.GetFormalCharge(), a.GetIsotope()] for a in mol.GetAtoms()
    ]
    bonds = sorted(
        [
            min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            round(float(b.GetBondTypeAsDouble()), 2),
        ]
        for b in mol.GetBonds()
    )
    return [mol.GetNumAtoms(), atoms, bonds]


def unusable_terms(mdff):
    """What makes a run meaningless: atoms without size, bonds without force.

    Hydrogens without Lennard-Jones terms are normal (water, hydroxyl groups).
    """
    problems = []
    for mt in mdff["molecule_types"]:
        atoms = mt["atoms"]
        bare = [
            a["name"]
            for a in atoms
            if a.get("element") != "H"
            and not (a["sigma"] > 0 and a["epsilon"] > 0)
        ]
        loose = [
            f"{atoms[b['i']]['name']}-{atoms[b['j']]['name']}"
            for b in mt.get("bonds", [])
            if not b["k"]
        ]
        for found, text in (
            (bare, "no Lennard-Jones parameters for the atom(s)"),
            (loose, "no force constant for the bond(s)"),
        ):
            if found:
                more = " ..." if len(found) > 5 else ""
                problems.append(f"{mt['name']}: {text} {', '.join(found[:5])}{more}")
    return problems


def result_to_state(result, fingerprint, options=None):
    return {
        "mdff": result.mdff,
        "fingerprint": fingerprint,
        "options": options,
        "types": [
            {
                "name": t.name,
                "kind": t.kind,
                "count": t.count,
                "smiles": t.smiles,
                "warnings": list(t.warnings),
                "charge_method": t.charge_method,
                "charges_from_force_field": t.charges_from_force_field,
            }
            for t in result.types
        ],
        "warnings": list(result.warnings),
        "edited": bool(getattr(result, "edited", False)),
    }


def state_to_result(state):
    result = BuildResult()
    result.mdff = state["mdff"]
    for t in state.get("types", []):
        info = TypeInfo(t["name"], t.get("kind", "molecule"))
        info.count = t.get("count", 0)
        info.smiles = t.get("smiles", "")
        info.warnings = list(t.get("warnings", []))
        info.charge_method = t.get("charge_method", "")
        info.charges_from_force_field = bool(t.get("charges_from_force_field", False))
        result.types.append(info)
    result.warnings = list(state.get("warnings", []))
    result.atom_types, result.atom_charges = per_atom_data(result.mdff)
    result.edited = bool(state.get("edited", False))
    return result


def _cell_version_ok(record) -> bool:
    """True for a ``moleditpy_cell`` record of version 1 (no ``version`` means 1)."""
    version = record.get("version", 1)
    return type(version) is int and version == 1


def molecule_cell(mol):
    """The ``moleditpy_cell`` dict of *mol*, or None."""
    if mol is None:
        return None
    try:
        if mol.HasProp("moleditpy_cell"):
            cell = json.loads(mol.GetProp("moleditpy_cell"))
            if (
                isinstance(cell, dict)
                and _cell_version_ok(cell)
                and len(cell.get("lattice", [])) == 3
            ):
                return cell
    except (ValueError, TypeError, AttributeError):
        return None
    return None


def molecule_positions(mol):
    if mol is None or not mol.GetNumConformers():
        return []
    conf = mol.GetConformer()
    out = []
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        out.append([p.x, p.y, p.z])
    return out
