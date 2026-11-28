"""Molecular graph featurizer — a dependency-free port of OpenPOM's GraphFeaturizer.

Node features (134-d): total valence, total degree, total #Hs, formal charge,
atomic number (1..100) and hybridization, each one-hot with an "unknown" slot.
Edge features (6-d): [0, single, double, triple, aromatic, in-ring], one row per
directed edge (each bond appears twice).
"""
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

VALENCE = [0, 1, 2, 3, 4, 5, 6]
DEGREE = [0, 1, 2, 3, 4, 5]
NUM_HS = [0, 1, 2, 3, 4]
FORMAL_CHARGE = [-1, -2, 1, 2, 0]
ATOMIC_NUM = list(range(100))
HYBRIDIZATION = ["SP", "SP2", "SP3", "SP3D", "SP3D2"]

ATOM_FDIM = sum(len(c) + 1 for c in (VALENCE, DEGREE, NUM_HS, FORMAL_CHARGE, ATOMIC_NUM)) + len(HYBRIDIZATION) + 1
BOND_FDIM = 6


def _one_hot(value, allowable):
    vec = [0] * (len(allowable) + 1)
    vec[allowable.index(value) if value in allowable else -1] = 1
    return vec


def atom_features(atom):
    return (
        _one_hot(atom.GetTotalValence(), VALENCE)
        + _one_hot(atom.GetTotalDegree(), DEGREE)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + _one_hot(atom.GetFormalCharge(), FORMAL_CHARGE)
        + _one_hot(atom.GetAtomicNum() - 1, ATOMIC_NUM)
        + _one_hot(str(atom.GetHybridization()), HYBRIDIZATION)
    )


def bond_features(bond):
    bt = bond.GetBondType()
    return [
        0,
        bt == Chem.rdchem.BondType.SINGLE,
        bt == Chem.rdchem.BondType.DOUBLE,
        bt == Chem.rdchem.BondType.TRIPLE,
        bt == Chem.rdchem.BondType.AROMATIC,
        bond.IsInRing(),
    ]


@dataclass
class MolGraph:
    x: np.ndarray           # [n_atoms, ATOM_FDIM]
    edge_index: np.ndarray  # [2, n_edges]  (src, dst)
    edge_attr: np.ndarray   # [n_edges, BOND_FDIM]


def featurize(smiles: str) -> MolGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    x = np.asarray([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    src, dst, ea = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        src += [i, j]
        dst += [j, i]
        ea += [f, f]
    edge_index = np.asarray([src, dst], dtype=np.int64).reshape(2, -1)
    edge_attr = np.asarray(ea, dtype=np.float32).reshape(-1, BOND_FDIM)
    return MolGraph(x, edge_index, edge_attr)
