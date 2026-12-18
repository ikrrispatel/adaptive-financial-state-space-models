# Engineering decisions

## D001 — Use a small FRED macro/market panel

FRED DGS10, VIXCLS, and DTB3 are reachable without an API key through the
`fredgraph.csv` endpoint. The acquisition script stores raw files outside Git,
records URL/date/row-count/SHA-256 metadata, and publishes derived results only.
FRED attribution and usage limitations are documented in the license review.

## D002 — Independent NumPy/SciPy Kalman implementation

The filter uses `scipy.linalg.solve` and Joseph-form covariance updates rather
than copied FilterPy/pykalman code or a black-box implementation. Smoothing is
retrospective and never a causal feature.

## D003 — Optional PyTorch neural path

PyTorch is an optional extra because Apple Silicon wheels and Python versions
can differ. The model is a compact gated latent transition with a Gaussian output
head; it is not called Mamba/S4 and does not require CUDA extensions. The core
package remains usable without PyTorch.

## D004 — Causal adaptation only after labels are observable

At time t the filter may update its latent state with y_t and forecast t+1.
Online adaptation is applied only after the corresponding observation arrives.
Regime probabilities use forward filtering; smoothed labels are analysis-only.

## D005 — No raw financial data in the public repository

FRED terms require attribution and restrictions vary by series. Download scripts
and manifests are public; raw downloads are ignored. This keeps provenance
reproducible without redistributing a bulk mirror or implying endorsement.
