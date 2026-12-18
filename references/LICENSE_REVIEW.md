# License and data-use review

This repository contains original code and documentation. External repositories
were inspected for public architecture/documentation; no code, weights, fixtures,
or generated outputs were copied.

Software licenses observed: Mamba/S4 Apache-2.0; pykalman New BSD; FilterPy MIT;
statsmodels modified BSD; GluonTS/StatsForecast/NeuralForecast Apache-2.0;
River BSD-3-Clause; Qlib MIT; ruptures BSD-2-Clause; PyTorch BSD-3-Clause.
HyperMamba is described as proprietary research and has no permissive license
visible on the public repository page, so it is reference-only.

The package is MIT licensed. The optional PyTorch dependency and NumPy/SciPy
dependencies are not vendored; the lockfile should be rechecked before release.

## FRED data

The acquisition script retrieves selected series from the Federal Reserve Bank
of St. Louis FRED `fredgraph.csv` endpoint. FRED requires attribution, keeps
ownership rights for FRED content and third-party series, disclaims warranties,
and imposes additional restrictions outside personal/non-commercial research.
The repository publishes URLs, retrieval timestamps, series IDs, checksums, row
counts, and derived aggregate results, but ignores raw files. Users must confirm
current FRED terms and any series-specific copyright before redistribution or
commercial use. FRED is not affiliated with or endorsing this project.

Primary terms: <https://fred.stlouisfed.org/legal/terms/>.
