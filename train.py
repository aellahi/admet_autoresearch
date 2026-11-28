"""The only file the agent edits.

featurize() turns SMILES into a feature matrix. make_model() returns an
unfitted sklearn-style regressor. Everything else is in prepare.py.
"""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from sklearn.ensemble import HistGradientBoostingRegressor

import prepare

RDLogger.DisableLog("rdApp.*")

_fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Whole-molecule physicochemical properties, appended to the fingerprint bits.
_descriptors = (
    Crippen.MolLogP,
    Crippen.MolMR,
    Descriptors.MolWt,
    rdMolDescriptors.CalcTPSA,
    rdMolDescriptors.CalcLabuteASA,
    Lipinski.NumHDonors,
    Lipinski.NumHAcceptors,
    Lipinski.NumRotatableBonds,
    Lipinski.NumHeteroatoms,
    Lipinski.HeavyAtomCount,
    Lipinski.RingCount,
    Lipinski.NumAromaticRings,
    Lipinski.FractionCSP3,
    Chem.GetFormalCharge,
    # fraction of heavy atoms that are aromatic
    lambda m: sum(a.GetIsAromatic() for a in m.GetAtoms()) / max(m.GetNumHeavyAtoms(), 1),
    # number of disconnected fragments (salts, mixtures)
    lambda m: len(Chem.GetMolFrags(m)),
)

_n_features = 2048 + len(_descriptors)


def featurize(smiles):
    """list[str] -> (len(smiles), n_features) float32, finite, deterministic."""
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append(np.zeros(_n_features, dtype=np.float32))
            continue
        bits = np.array(_fpgen.GetFingerprint(mol), dtype=np.float32)
        props = np.array([f(mol) for f in _descriptors], dtype=np.float32)
        rows.append(np.concatenate([bits, np.nan_to_num(props, posinf=0.0, neginf=0.0)]))
    return np.vstack(rows)


def make_model(seed):
    # Boosting on absolute error, the scored metric. Early stopping is off so
    # every training row is used and the number of rounds is fixed.
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=1000,
        max_leaf_nodes=63,
        early_stopping=False,
        random_state=seed,
    )


if __name__ == "__main__":
    # A manual scoring run. Experiments go through experiment.py, which also
    # decides whether to keep the change.
    print(prepare.format_summary(prepare.run_validation(featurize, make_model)))
