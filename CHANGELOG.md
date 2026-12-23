# Changelog

## 0.2.8 - 2026-12-23

- Fixed wrong charges: whole-system charges imported before the "Reorder the atoms molecule by molecule?" step stayed in the old atom order and went to the wrong atoms. They now follow their atoms, also when the reorder is undone. Files that name the elements stopped the build instead and work now. If you made parameters for several molecules with imported whole-system charges and answered Yes to that question after the import, import the charges and save the files (MDFF, GROMACS, OpenMM, LAMMPS) again. Charges imported for one molecule were not affected.

## 0.2.7 - 2026-12-14

- Metadata release: added `CITATION.cff` naming Hiromichi Yokoyama as the sole author, so Zenodo archives the release with the correct creator. No functional changes.

## 0.2.6 - 2026-12-14

- Add the Zenodo concept DOI badge (10.5281/zenodo.25158958) to the README so the shipped ZIP carries it; no functional changes.

## 0.2.5 - 2026-12-14

- Metadata-only patch release to register a Zenodo DOI for citation; no functional changes.
