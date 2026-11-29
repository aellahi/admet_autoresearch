"""The only file the agent edits.

featurize() turns SMILES into a feature matrix. make_model() returns an
unfitted sklearn-style regressor. Everything else is in prepare.py.
"""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR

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

_n_base = 2048 + len(_descriptors)
# The full RDKit 2D set follows the base columns; only the third model reads it.
_n_features = _n_base + len(Descriptors.descList)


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
        # Clip in float64: some values (Ipc) would overflow a float32 cast.
        full = np.array([f(mol) for _, f in Descriptors.descList], dtype=np.float64)
        full = np.clip(np.nan_to_num(full, nan=0.0, posinf=0.0, neginf=0.0),
                       -prepare.CLIP_TO, prepare.CLIP_TO)
        rows.append(np.concatenate([
            bits,
            np.nan_to_num(props, posinf=0.0, neginf=0.0),
            full.astype(np.float32),
        ]))
    return np.vstack(rows)


def make_model(seed):
    # Boosting on absolute error, the scored metric. Early stopping is off so
    # every training row is used and the number of rounds is fixed.
    boosting = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=1000,
        max_leaf_nodes=63,
        early_stopping=False,
        random_state=seed,
    )
    # A smooth kernel model errs differently from the trees. Descriptors are
    # standardised (fitted on train only, inside the pipeline) so they are
    # comparable with the 0/1 fingerprint bits, which pass through unscaled.
    kernel = make_pipeline(
        make_column_transformer(
            ("passthrough", slice(0, 2048)),
            (StandardScaler(), slice(2048, _n_base)),
        ),
        SVR(kernel="rbf", C=5.0, gamma=0.02, epsilon=0.1, cache_size=1000),
    )
    # A second kernel model sees only the full descriptor set. Ranks mapped to
    # [0, 1] (fitted on train only) keep huge values and outliers bounded.
    descriptor_kernel = make_pipeline(
        make_column_transformer(
            (
                QuantileTransformer(n_quantiles=1000, random_state=seed),
                slice(_n_base, None),
            ),
        ),
        SVR(kernel="rbf", C=5.0, gamma="scale", epsilon=0.1, cache_size=1000),
    )
    # Boosting keeps exactly the base columns it had before.
    trees = make_pipeline(
        make_column_transformer(("passthrough", slice(0, _n_base))),
        boosting,
    )
    # Unweighted mean of the three predictions.
    return VotingRegressor(
        [("boosting", trees), ("svr", kernel), ("descriptor_svr", descriptor_kernel)]
    )


if __name__ == "__main__":
    # A manual scoring run. Experiments go through experiment.py, which also
    # decides whether to keep the change.
    print(prepare.format_summary(prepare.run_validation(featurize, make_model)))
