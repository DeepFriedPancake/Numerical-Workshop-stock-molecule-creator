import numpy as np
from pyscf import gto, scf, lo
from pyscf.dft import numint

orbitals_by_name = {
    "1s": 0, 
    "2s": 1, "2px": 2, "2py": 3, "2pz": 4, 
    "3s": 5, "3px": 6, "3py": 7, "3pz": 8, "3dxy": 9, "3dyz": 10, "3dz^2": 11, "3dxz": 12, "3dx2-y2": 13,
    "4s": 14, "4px": 15, "4py": 16, "4pz": 17, "4dxy": 18, "4dyz": 19, "4dz^2": 20, "4dxz": 21, "4dx2-y2": 22, "4f-3": 23, "4f-2": 24, "4f-1": 25, "4f+0": 26, "4f+1": 27, "4f+2": 28, "4f+3": 29,
}

def generate_bounding_box(mol, atom_paddings=[3, 4, 5.5]):
    '''
    generate the shells of all MO's
    mol: pyscf.gto.mol molecule object
    atom_paddings: how many bohr units of padding given to any atoms, min and max of which will be the bounding box for the render
                   list of 3 items, represent desired padding for atoms in period 1, 2, 3 or up
    '''
    # estimate a bounding box
    # ._atoms will always give bohr units
    atoms = mol._atom
    xmin = ymin = zmin = 999999
    xmax = ymax = zmax = -999999
    for el, coord in zip(mol.atom_charges(), mol.atom_coords(unit='Bohr')):
        # for each atom, have a padding according to period
        padding = atom_paddings[0]
        if el >= 3 and el <= 10: # 2nd period
            padding = atom_paddings[1]
        elif el >= 11:  # 3rd period or up
            padding = atom_paddings[2]
        # the calculate the min max, for the bounding box containing all atoms
        xmin = min(xmin, coord[0] - padding)
        xmax = max(xmax, coord[0] + padding)
        ymin = min(ymin, coord[1] - padding)
        ymax = max(ymax, coord[1] + padding)
        zmin = min(zmin, coord[2] - padding)
        zmax = max(zmax, coord[2] + padding)
    return [(xmin, xmax), (ymin, ymax), (zmin, zmax)]

def to_mo_coefficients_list(c_matrix, tol=1e-4):
    num_mo = c_matrix.shape[1]
    res = []
    for i in range(num_mo):
        res.append([float(c) if abs(c) > tol else 0 for c in c_matrix[:, i]])
    return res

def gen_obj(mol, atom_paddings=[3, 4, 5.5], mo_basis="HF"):
    hf_res = scf.RHF(mol).run()
    c_matrix = hf_res.mo_coeff
    
    res = {}
    charges_coords = zip(mol.atom_charges(), mol.atom_coords(unit='Bohr'))
    res["atoms"] = [{"elem": int(a), "coord": c.tolist()} for a, c in charges_coords]
    res["box"] = generate_bounding_box(mol, atom_paddings=atom_paddings)

    # if we want a MO basis set other than Hartree-Fock
    if mo_basis.lower() == "meta_lowdin":
        # C = lo.orth_ao(mol, mo_basis)
        # c_matrix = C.T @ hf_res.intor('int1e_ovlp') @ c_matrix
        c_matrix = lo.orth_ao(mol, mo_basis)
        res["mo_basis"] = "meta-lowdin"
    
    res["mo_coeffs"] = to_mo_coefficients_list(c_matrix)
    
    orbtls = mol.ao_labels()
    orbs_ints = []
    for o in orbtls:
        sp = o.strip().split(' ')
        orbs_ints.append([int(sp[0]), orbitals_by_name[sp[2]]])

    res["orbital_indices"] = orbs_ints
    
    return res