import numpy as np
from pyscf import gto, scf, lo
from pyscf.dft import numint

orbitals_by_name = {
    "1s": 0, 
    "2s": 1, "2px": 2, "2py": 3, "2pz": 4, 
    "3s": 5, "3px": 6, "3py": 7, "3pz": 8, "3dxy": 9, "3dyz": 10, "3dz^2": 11, "3dxz": 12, "3dx2-y2": 13,
    "4s": 14, "4px": 15, "4py": 16, "4pz": 17, "4dxy": 18, "4dyz": 19, "4dz^2": 20, "4dxz": 21, "4dx2-y2": 22, "4f-3": 23, "4f-2": 24, "4f-1": 25, "4f+0": 26, "4f+1": 27, "4f+2": 28, "4f+3": 29,
    "5s": 30, "5px": 31, "5py": 32, "5pz": 33, "5dxy": 34, "5dyz": 35, "5dz^2": 36, "5dxz": 37, "5dx2-y2": 38, "5f-3": 39, "5f-2": 40, "5f-1": 41, "5f+0": 42, "5f+1": 43, "5f+2": 44, "5f+3": 45, "5g-4": 46, "5g-3": 47, "5g-2": 48, "5g-1": 49, "5g+0": 50, "5g+1": 51, "5g+2": 52, "5g+3": 53, "5g+4": 54,
    "6s": 55, "6px": 56, "6py": 57, "6pz": 58, "6dxy": 59, "6dyz": 60, "6dz^2": 61, "6dxz": 62, "6dx2-y2": 63, "6f-3": 64, "6f-2": 65, "6f-1": 66, "6f+0": 67, "6f+1": 68, "6f+2": 69, "6f+3": 70, "6g-4": 71, "6g-3": 72, "6g-2": 73, "6g-1": 74, "6g+0": 75, "6g+1": 76, "6g+2": 77, "6g+3": 78, "6g+4": 79, "6h-5": 80, "6h-4": 81, "6h-3": 82, "6h-2": 83, "6h-1": 84, "6h+0": 85, "6h+1": 86, "6h+2": 87, "6h+3": 88, "6h+4": 89, "6h+5": 90,
    "7s": 91, "7px": 92, "7py": 93, "7pz": 94, "7dxy": 95, "7dyz": 96, "7dz^2": 97, "7dxz": 98, "7dx2-y2": 99, "7f-3": 100, "7f-2": 101, "7f-1": 102, "7f+0": 103, "7f+1": 104, "7f+2": 105, "7f+3": 106, "7g-4": 107, "7g-3": 108, "7g-2": 109, "7g-1": 110, "7g+0": 111, "7g+1": 112, "7g+2": 113, "7g+3": 114, "7g+4": 115, "7h-5": 116, "7h-4": 117, "7h-3": 118, "7h-2": 119, "7h-1": 120, "7h+0": 121, "7h+1": 122, "7h+2": 123, "7h+3": 124, "7h+4": 125, "7h+5": 126, "7i-6": 127, "7i-5": 128, "7i-4": 129, "7i-3": 130, "7i-2": 131, "7i-1": 132, "7i+0": 133, "7i+1": 134, "7i+2": 135, "7i+3": 136, "7i+4": 137, "7i+5": 138, "7i+6": 139,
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
    elif mo_basis.lower() == "iao":
        orbocc = hf_res.mo_coeff[:, hf_res.mo_occ > 0]
        iao_coeff = lo.iao.iao(mol, orbocc)
    
    res["mo_coeffs"] = to_mo_coefficients_list(c_matrix)
    
    orbtls = mol.ao_labels()
    orbs_ints = []
    for o in orbtls:
        sp = o.strip().split(' ')
        orbs_ints.append([int(sp[0]), orbitals_by_name[sp[2]]])

    res["orbital_indices"] = orbs_ints
    
    return res