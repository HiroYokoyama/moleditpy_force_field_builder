"""Scientific, force-field, and export regression tests."""

import math
import xml.etree.ElementTree as ET

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from force_field_builder import (
    builder,
    charges,
    display,
    elements_table,
    external,
    mdff,
    smirnoff,
    topology,
    water,
    writers,
)


def _make_mol(smiles: str, embed: bool = True):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if embed:
        AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def test_openmm_xml_emits_amber_impropers_with_center_first_and_unique_residue_atoms():
    # Minimal 2-residue peptide-like molecule type with duplicate atom names ("N", "CA")
    # and an Amber-ordered improper (p1=0, p2=1, center=2, p3=3) with 2 Fourier terms.
    data = {
        "format": "moleditpy-mdff",
        "version": 1,
        "fudge_lj": 0.5,
        "fudge_qq": 0.8333333333,
        "combination_rule": 2,
        "molecule_types": [
            {
                "name": "PROTEIN",
                "atoms": [
                    {"name": "N", "element": "N", "type": "N1", "charge": -0.3, "mass": 14.0, "sigma": 0.32, "epsilon": 0.7},
                    {"name": "CA", "element": "C", "type": "C1", "charge": 0.3, "mass": 12.0, "sigma": 0.34, "epsilon": 0.4},
                    {"name": "N", "element": "N", "type": "N2", "charge": -0.3, "mass": 14.0, "sigma": 0.32, "epsilon": 0.7},
                    {"name": "CA", "element": "C", "type": "C2", "charge": 0.3, "mass": 12.0, "sigma": 0.34, "epsilon": 0.4},
                ],
                "bonds": [
                    {"i": 0, "j": 2, "r0": 0.14, "k": 100000.0},
                    {"i": 1, "j": 2, "r0": 0.14, "k": 100000.0},
                    {"i": 3, "j": 2, "r0": 0.14, "k": 100000.0},
                ],
                "angles": [],
                "torsions": [
                    {"i": 0, "j": 1, "k_atom": 2, "l": 3, "periodicity": 2, "phase": 180.0, "k": 4.6, "improper": True},
                    {"i": 0, "j": 1, "k_atom": 2, "l": 3, "periodicity": 4, "phase": 0.0, "k": 0.5, "improper": True},
                ],
                "exclusions_nrexcl": 3,
            }
        ],
        "system": [{"type": "PROTEIN", "count": 1, "atom_offset": 0}],
    }
    xml_text = writers.openmm_xml(data)
    root = ET.fromstring(xml_text)

    # All <Atom name=...> within <Residue name="PROTEIN"> must be unique
    res = root.find("./Residues/Residue")
    atom_names = [a.attrib["name"] for a in res.findall("Atom")]
    assert len(atom_names) == len(set(atom_names))
    # Every <Bond> must reference valid unique atom names
    for b in res.findall("Bond"):
        assert b.attrib["atomName1"] in atom_names
        assert b.attrib["atomName2"] in atom_names

    # Amber improper must be emitted under ordering="amber" with central atom (index 2 -> PROTEIN-3) as class1
    amber_forces = [
        f for f in root.findall("./PeriodicTorsionForce") if f.attrib.get("ordering") == "amber"
    ]
    assert len(amber_forces) == 1
    impropers = amber_forces[0].findall("Improper")
    assert len(impropers) == 1
    imp = impropers[0]
    assert imp.attrib["class1"] == "PROTEIN-3"
    assert imp.attrib["periodicity1"] == "2"
    assert imp.attrib["periodicity2"] == "4"


def test_parse_gromacs_itp_accepts_sulfur_atomtype_named_s():
    itp = """
[ atomtypes ]
S   16  32.0600  0.0000  A  0.356359  1.04600

[ moleculetype ]
THIO 3

[ atoms ]
1  S  1  THIO  S1  1  0.0  32.0600
"""
    mtype, warns = external.parse_gromacs_itp(itp)
    assert not warns
    assert mtype["atoms"][0]["sigma"] == pytest.approx(0.356359)
    assert mtype["atoms"][0]["epsilon"] == pytest.approx(1.04600)


def test_lammps_box_preserves_chirality_on_left_handed_cell_and_guards_singular():
    lh_cell = {"lattice": [[-10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]}
    pts = [[2.0, 2.0, 2.0], [3.5, 2.0, 2.0], [2.0, 3.4, 2.0], [2.0, 2.0, 3.3]]

    def signed_vol(p):
        v1 = [p[1][k] - p[0][k] for k in range(3)]
        v2 = [p[2][k] - p[0][k] for k in range(3)]
        v3 = [p[3][k] - p[0][k] for k in range(3)]
        return (
            v1[0] * (v2[1] * v3[2] - v2[2] * v3[1])
            - v1[1] * (v2[0] * v3[2] - v2[2] * v3[0])
            + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0])
        ) / 6.0

    _hdr, out = writers.lammps_box(pts, lh_cell)
    assert signed_vol(out) == pytest.approx(signed_vol(pts), abs=1e-6)

    collinear = {"lattice": [[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 0.0, 10.0]]}
    with pytest.raises(ValueError):
        writers.lammps_box(pts, collinear)


def test_smirnoff_parse_quantity_division_and_radians():
    k_div = smirnoff.parse_quantity("400.0 * kilocalorie_per_mole / angstrom ** 2")
    k_pow = smirnoff.parse_quantity("400.0 * kilocalorie_per_mole * angstrom ** -2")
    assert k_div == pytest.approx(k_pow)
    assert k_div == pytest.approx(400.0 * 418.4)

    deg = smirnoff.parse_quantity(f"{math.pi} * radian", angle_unit="degree")
    assert deg == pytest.approx(180.0)

    k_ang_deg = smirnoff.parse_quantity(
        "1.0 * kilojoule_per_mole * degree ** -2", angle_unit="radian"
    )
    assert k_ang_deg == pytest.approx((180.0 / math.pi) ** 2)

    with pytest.raises(smirnoff.SmirnoffError):
        smirnoff.parse_quantity("1.0 * angstrom garbage")


def test_smirnoff_1_3_constraint_and_idivf_auto():
    offxml = """<?xml version='1.0' encoding='ASCII'?>
<SMIRNOFF version="0.3" aromaticity_model="OEAroModel_MDL">
  <Bonds version="0.4" potential="harmonic">
    <Bond smirks="[#8:1]-[#1:2]" id="b1" length="0.9572 * angstrom" k="500.0 * kilocalorie_per_mole / angstrom ** 2"/>
  </Bonds>
  <Angles version="0.3" potential="harmonic">
    <Angle smirks="[#1:1]-[#8:2]-[#1:3]" id="a1" angle="104.52 * degree" k="100.0 * kilocalorie_per_mole / radian ** 2"/>
  </Angles>
  <ImproperTorsions version="0.3" potential="k*(1+cos(periodicity*theta-phase))" default_idivf="auto">
    <Improper smirks="[*:1]~[#6X3:2](~[*:3])~[*:4]" id="i1" periodicity1="2" phase1="180.0 * degree" k1="1.1 * kilocalorie_per_mole" idivf1="auto"/>
  </ImproperTorsions>
  <vdW version="0.3" potential="Lennard-Jones-12-6" combining_rules="Lorentz-Berthelot" scale12="0.0" scale13="0.0" scale14="0.5" scale15="1.0" cutoff="9.0 * angstrom" method="cutoff">
    <Atom smirks="[#8:1]" id="n1" sigma="3.15 * angstrom" epsilon="0.15 * kilocalorie_per_mole"/>
    <Atom smirks="[#1:1]" id="n2" sigma="1.0 * angstrom" epsilon="0.0 * kilocalorie_per_mole"/>
  </vdW>
  <Constraints version="0.3">
    <Constraint smirks="[#1:1]-[#8X2H2+0]-[#1:2]" id="c-hh" distance="1.5139 * angstrom"/>
  </Constraints>
</SMIRNOFF>
"""
    ff = smirnoff.SmirnoffForceField(text=offxml)
    mol = _make_mol("O")
    res = smirnoff.assign_parameters(ff, mol)
    assert any(abs(c["r0"] - 0.15139) < 1e-6 for c in res.constraints)


def test_topology_isotopes_d2o_and_graph_permutation_bonds():
    d2o = Chem.MolFromSmiles("[2H]O[2H]")
    h2o = _make_mol("O", embed=False)
    sig_d = topology.block_signature(d2o, 0, d2o.GetNumAtoms())
    sig_h = topology.block_signature(h2o, 0, h2o.GetNumAtoms())
    assert sig_d != sig_h
    assert topology.classify_block(sig_h) == "water"
    assert topology.classify_block(sig_d) == "molecule"

    # Acyclic 3-carbon radical vs cyclopropane: same atom count, different bond count
    acyclic = Chem.AddHs(Chem.MolFromSmiles("[CH2]C[CH2]"))
    ring = Chem.AddHs(Chem.MolFromSmiles("C1CC1"))
    assert topology.graph_permutation(acyclic, ring) is None


def test_charges_average_equivalent_preserves_mixed_valence_and_gaussian_last_charge():
    # Mixed-valence Fe2+ and Fe3+ must NOT be averaged to +2.5
    fe_pair = Chem.MolFromSmiles("[Fe+2].[Fe+3]")
    avg, changed = charges.average_equivalent(fe_pair, [2.0, 3.0])
    assert changed == 0
    assert avg == [2.0, 3.0]

    # Gaussian --Link1-- log: last Charge = line must win
    glog = "Charge =  0 Multiplicity = 1\n...\nCharge = -1 Multiplicity = 1\n"
    assert charges.gaussian_net_charge(glog) == -1

    with pytest.raises(charges.ChargeError):
        charges.normalise([float("nan"), 0.0], 0.0)


def test_imported_system_charges_not_collapsed_across_identical_molecules():
    # Two identical methane molecules with different per-system imported charges
    m1 = _make_mol("C")
    m2 = _make_mol("C")
    both = Chem.CombineMols(m1, m2)
    q1 = [-0.4, 0.1, 0.1, 0.1, 0.1]
    q2 = [-0.2, 0.05, 0.05, 0.05, 0.05]
    res = builder.build(
        both,
        options={"charge_method": "imported", "average_equivalent": False},
        imported_charges=q1 + q2,
        imported_elements=[a.GetSymbol() for a in both.GetAtoms()],
    )
    assert len(res.mdff["molecule_types"]) == 2
    assert res.atom_charges[:5] == pytest.approx(q1)
    assert res.atom_charges[5:] == pytest.approx(q2)


def test_display_fingerprint_and_elements_table_and_water_validation():
    ethane = _make_mol("CC", embed=False)
    ethene = Chem.AddHs(Chem.MolFromSmiles("C=C"))
    assert display.molecule_fingerprint(ethane) != display.molecule_fingerprint(ethene)

    assert elements_table.atomic_number("U") == 92
    assert elements_table.atomic_number("Og") == 118

    with pytest.raises(ValueError):
        water.water_molecule_type("TIP3P", o_index=-1)

    errs = mdff.validate(
        {
            "format": "moleditpy-mdff",
            "version": 1,
            "molecule_types": [{"name": "A", "atoms": [{"charge": 0.0, "mass": 1.0, "sigma": 0.1, "epsilon": 0.1}]}],
            "system": [{"type": "A", "count": 0, "atom_offset": None}],
        }
    )
    assert errs
