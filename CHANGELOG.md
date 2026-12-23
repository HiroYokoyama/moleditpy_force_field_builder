# Changelog

## 0.2.9 - 2026-12-23

### Wrong results

- Charges imported for one molecule went to the wrong atoms of another copy of it when that copy has a different atom order with the same sequence of elements (ethanol drawn from the CH3 end and from the CH2 end). They now follow the bonds, in every copy. Affected: 0.2.4 to 0.2.8, systems with copies of one molecule drawn separately and charges imported for one molecule. Import the charges, assign and save again.
- Metal ions such as Ca2+, Zn2+ and Fe3+ could be saved without Lennard-Jones parameters, and metal bonds without a force constant, with only a note in the Warnings tab. Water falls onto such an ion. The plugin now names them and asks before saving; the preset answer is No. Do not use files saved for such an ion unless you entered values yourself.
- Gaussian natural charges (NPA) of a radical were read from the beta-spin table instead of the total. Import them again if you used NPA charges of an open-shell molecule.
- A closed and reopened window lost the assigned and edited parameters, or showed those of the loaded project instead. The window now keeps them. Check files that were saved after reopening the window.
- After File > New the window kept the old tables, and the next molecule could get the parameters of the project loaded before. Check projects started with File > New after a project with parameters had been open.
- Changing a setting after Assign Parameters (the water model, for example) had no effect on the saved files and nothing said so. The plugin now says that the parameters are out of date and asks before saving.

### Fixed

- Saving no longer says that the molecule changed after a project is reopened, and the charge colours and labels appear again. Projects saved with 0.2.8 or earlier benefit too.
- Imported charges for the whole system no longer make a separate water type for every water molecule, which GROMACS and OpenMM refuse.
- The OpenMM XML holds one residue template for a molecule (or water) present in several atom orders; OpenMM refused the file before. When two types have the same bonds but different parameters, which OpenMM cannot tell apart, a message says so after saving.
- mol2 files can be imported as charges, as the README says.
- Psi4 MBIS charges are found in Psi4 outputs.
- A free amino acid (a ligand named GLY or GLU, for example) is treated as an ordinary molecule instead of stopping the build.
- A residue is no longer split when its atoms have blank and empty insertion codes, as after RDKit adds hydrogens.
- "No charge method worked" now gives the reason for each method and mentions importing charges.
- A warning is shown when imported charges are used by atom position for an isomer of the molecule they fit.

## 0.2.8 - 2026-12-23

- Fixed wrong charges: whole-system charges imported before the "Reorder the atoms molecule by molecule?" step stayed in the old atom order and went to the wrong atoms. They now follow their atoms, also when the reorder is undone. Files that name the elements stopped the build instead and work now. If you made parameters for several molecules with imported whole-system charges and answered Yes to that question after the import, import the charges and save the files (MDFF, GROMACS, OpenMM, LAMMPS) again. Charges imported for one molecule were not affected.

## 0.2.7 - 2026-12-14

- Metadata release: added `CITATION.cff` naming Hiromichi Yokoyama as the sole author, so Zenodo archives the release with the correct creator. No functional changes.

## 0.2.6 - 2026-12-14

- Add the Zenodo concept DOI badge (10.5281/zenodo.25158958) to the README so the shipped ZIP carries it; no functional changes.

## 0.2.5 - 2026-12-14

- Metadata-only patch release to register a Zenodo DOI for citation; no functional changes.
