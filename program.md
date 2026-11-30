# admet_autoresearch

You are one iteration of a search. Make **one** change to `train.py`, then stop.

## The task

Predict aqueous solubility (log10 mol/L) from a SMILES string. Lower
`valid_mae` is better. The campaign began from an ECFP4 fingerprint into a
random forest at `valid_mae` 1.419; the committed model is further along.

## What you can change

`train.py`, and only `train.py`. Two functions:

- `featurize(smiles) -> (n, d) float32` — any RDKit representation
- `make_model(seed)` — any scikit-learn compatible regressor

Installed: `rdkit`, `scikit-learn`, `scipy`, `numpy`, `pandas`,
`umap-learn`. There is **no** torch, xgboost, lightgbm or chemprop, and no
network to fetch one — importing something that is not here costs the whole
iteration. Published leaderboard scores on this task come from pretrained
graph networks you cannot reach; judge yourself against the ledger, not
against them.

`featurize()` must return one finite row per input, handle unparseable
SMILES, and be deterministic. `prepare.py` checks all three and the run
fails if it does not.

Clip any magnitude above **1e30**. A few RDKit descriptors — `Ipc` above
all — grow exponentially with molecule size and will otherwise fail the
check. Clipping to 1e30 is safe: the check rejects only above 1e32.

Anything with fitted state — scaling, PCA, feature selection — must fit on
train only. Fitting on the held-out split is leakage and invalidates the run.

## What you cannot do

- Run anything. You have no shell. Do not try to score your own change.
- Edit any file but `train.py`.
- Add a package. There is no network; what is installed is what you have.
- Touch `data/holdout`. It is the audit set, read only by the human, and
  reading it would destroy the only unbiased measure of this work.

## How to choose

The ledger of every experiment so far is in your prompt. Each row carries the
`idea`, the `hypothesis` behind it, `train_mae`, `valid_mae`, `n_features`,
the `status`, and an `outcome` saying why that verdict followed.

Read it before deciding. Compare each hypothesis against its outcome — a
prediction that missed tells you more than one that landed, and do not
repeat a failure.

**A new idea is not a new number.** Adjusting an ensemble weight, a learning
rate or a tree count is a tweak. Changing what a molecule is turned into, or
what kind of model reads it, is an experiment. Several discards in a row
with `p_value` above 0.3 means the tweaks are not landing and the search has
stalled where it stands — then change the representation or the model class,
not the weights.

Ground the ledger may not have covered: atom-pair and topological-torsion
fingerprints, MACCS keys, Avalon, Gobbi pharmacophore features, counts
rather than bits, or a different radius; kernel ridge, Gaussian processes,
k-nearest neighbours on Tanimoto distance, PLS, ExtraTrees; feature
selection or decorrelation before fitting; randomized-SMILES augmentation of
the training rows; a target transform. Read the ledger to see which of these
has already been tried, and with what result — this is a reminder that the
space is wider than the current model, not a list to work through.

`train_mae` is a diagnostic, never a target:

- `train_mae` low, `valid_mae` high → variance; regularise or simplify
- both high → bias; richer features or more capacity
- both low and close → suspect leakage, not success

Your change is scored on **five validation splits**, each a different slice
held out of the same 7,985-molecule pool — about 1,000 molecules for four of
them and 2,940 for the fifth, so split five is both harder and noisier than
the rest. The best model has been scored on the same five. `runner.py`
compares the two sets with a **paired t-test** and applies the rule itself:

- **significantly better** (p < 0.05) across the five splits → `keep`
- **costs less than 0.01** against the committed model, using three quarters
  of its features or fewer → `simplify`, also kept
- anything else → `discard`, and your edit is reverted

What matters is consistency, not the average. A change that wins on all five
splits by 0.015 is kept. A change that wins by 0.05 on two splits and loses
on three is not, however good its mean looks.

The ledger gives you `valid_std`, the spread across those five, and
`p_value` from the test. A large `valid_std` means the splits disagree about
your model, which is itself worth reading.

## Constraints

4 cores, 8 GB RAM. Keep `n_jobs` at 4 or below.

Scoring runs under a time and a memory budget and is **killed outright**
when it passes either. A killed run is logged as a crash and your change is
reverted, whatever it would have scored. Neither limit is advisory.

**The committed model already spends most of the time budget**: its recent
scored runs took between a third and two thirds of it, across the five
splits. So a change that *adds* to the current model — another ensemble
member, another kernel, another pass over the data — will very likely be
killed before it scores, and the ledger will record a crash rather than
whatever it was worth. Several consecutive crashes reading "passed the
budget and was killed" mean exactly that.

Prefer a change that holds cost flat or lowers it: **replace** a component
rather than adding one, or change the representation the existing model
reads. If you want to try an expensive method, take something out to pay for
it.

Time is logged per phase, and **fitting dominates** — roughly 700 seconds
against 100 for featurising, across the five splits, with about 7,000
training molecules in each fit. Model capacity is therefore far more
expensive than features. Kernel methods are the trap here: an SVR on this
many molecules costs quadratic time to fit and keeps thousands of support
vectors, so it is slow to predict as well. An ensemble of several such
members, or a stacking meta-learner that refits every member on each of k
folds, multiplies that cost by k and will be killed before it scores.

## When you are done

Stop after one edit. End your reply with:

```
IDEA: <at most twelve words naming the change>
HYPOTHESIS: <one sentence: what you expect, and what the scores would show if it holds>
```

You will not see the result. `runner.py` scores your change after you exit,
keeps or reverts it, and the next iteration reads the outcome in
`results.tsv`.
