# paper_results

Injection/recovery demos of the paper: a signal is injected into a simulated pulsar and recovered with the CARMA product-space search of `treziad`. `pl_recovery.py` injects a **power law**, `carma_recovery.py` a **CARMA(p, q)** process. Each script displays the recovered PSD and the smoothed reconstruction; nothing is written to disk.

## Installation

```bash
pip install -e .                     # from the root of the repository
python -m treziad.backends.compile   # build the C backend
pip install "git+https://github.com/mfalxa/fakepta.git@c363a2d"   # pulsar simulation
```

If `scikit-sparse` fails to build (dependency of fakepta), install SuiteSparse first (`brew install suite-sparse` on macOS, `apt install libsuitesparse-dev` on Debian/Ubuntu).

## Quick start

Each script runs as is with the defaults set at the top of the file (config, seed), and can also be launched from a terminal:

```bash
python pl_recovery.py -c configs/pl_recovery.yml --seed 7
python carma_recovery.py -c configs/carma_recovery.yml --seed 7
```

`PSR_SEED` (config) fixes the pulsar, `--seed` fixes the injected noise and the MCMC.

## Config files

`configs/pl_recovery.yml` and `configs/carma_recovery.yml` set the simulated data (`PSR_SEED`, `Tobs`, `ntoas`, backends), the sampler (`N_CHAINS`, `T_MAX`, `N_BURN`, `N_SAMPLES`) and the injected and searched components, each key being commented in the files. `pl_recovery.yml` is the PL(γ) setting of the paper; `gamma` of the RN component is 2, 3 or 13/3, and `log10_A` is then recomputed by `rescalePL_log10A` (−13.06, −13.5, −14.17). In `carma_recovery.yml` the roots are given as `-γ ± iω` in 1/yr, with a last real root for an odd order.

Units are years, μs, μs² and MHz. YAML exponents need a sign (`1.0e-7`).

## License

MIT, see [LICENSE](../../LICENSE).
