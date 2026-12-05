# Validation

## Checks

Core tests cover entropy, Repair/Damage denominators, BFCL grouping, fit-only
references, frozen thresholds, LearnedGate label separation, deterministic
hashes, parser fallback, candidate normalization, and manifest alignment.
The tests use synthetic in-memory examples rather than benchmark fixtures.
All 20 tests and all 15 executable-module `--help` checks passed. Local
documentation links were also checked.

Offline replay uses local evaluation records. All 16 Figure 3 method/budget
points (LoTISGate, LearnedGate,
GLM-Air, ABC-3 at 20%, 30%, 40%, and 50%) matched saved accuracy and token
fractions, with Net per 100k differing by less than 1e-12. The three analysis
commands were exercised on the same local inputs and produced eight numerical
output tables.

Validation environment: Python 3.12, NumPy 2.3.5, pandas 2.2.3. GPU inference,
hosted API calls, and raw downloads are not exercised by offline tests.

## Reproduction notes

- StableToolBench finalization requires the matching intermediate cohort
  described in `REPRODUCING.md`. A count of 3,264 alone does not establish
  cohort identity; the supplied constructors are not a verified end-to-end
  reconstruction of that cohort.
- Random uses a deterministic hash recipe. Its 30% replay is 73.10%
  accuracy and 29.92% strong tokens, versus the published 73.22% and 30.19%.
  This implementation does not exactly reproduce that historical Random row.
- Hosted aliases can change deployments. New API responses are not guaranteed
  to match the historical responses used in the paper.

## Packaging

The MIT license covers project code, not third-party datasets or model weights.
The packaging audit checks personal absolute paths, credential-like tokens,
private keys, SSH commands, and literal credential assignments. The ZIP uses
an allowlist and excludes benchmark data, predictions, figures, PDFs, and model
weights. Automated scanning is not a guarantee that all sensitive information
has been detected; review the final archive before publication.

No GitHub repository is created or updated automatically.
