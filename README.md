# Molecular Orbital Preset Creator for Numerical Workshop

The code files in this repository helps you create presets for [Molecular Orbitals in VR](https://numerical.deepfriedpancake.com/molecule-orbitals-vr/) under [Numerical Workshop](https://numerical.deepfriedpancake.com/) using PySCF, to let you visualuze different molecule's molecular orbitals in Web XR.

The notebooks `generate_settings.ipynb` and `generate_settings_advanced.ipynb` serves as usage examples and entry points and they generates the preset molecules one can select when accessing the default version of the website.

You can also generate the MOs of a molecule with a specific atomic basis set other than STO-6G or cc-pVDZ, or a different MO transformation other than the default Hartree-Fock basis, up to PySCF support.

Supported MO bases:
- Hartree-Fock MOs (default)
- Meta-Lowdin

### Notes on running the code yourself to generate new presets

~~**PySCF does not work natively on Windows**.~~ [Starting with PySCF 2.15.0 native windows wheels are available now.](https://pyscf.org/user/install.html#install-with-pip) \
To run these python code files and notebooks on Windows, if needed, you can install PySCF on WSL2 and launch Jupyter from there.

### Todo

- add more base atomic orbitals with their encoding

### Known issues
TBA

by DeepFriedPancake
