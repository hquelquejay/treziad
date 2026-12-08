# treziad

Bayesian noise modelling of pulsar timing residuals with **CARMA(p, q)** (continuous-time autoregressive moving-average) processes.

The likelihood is evaluated exactly in O(N) with a Kalman filter (C backend), with analytic marginalisation over the timing model (diffuse Kalman filter) and white noise (EFAC / EQUAD / ECORR). A product-space, parallel-tempered MCMC samples jointly the presence and order (p, q) of each noise component and its parameters, giving model-averaged PSDs and evidence estimates.

## Installation

```bash
pip install -e .
python -m treziad.backends.compile   # build the C backend (carma_model_core.so)
```

## Quick start

Units used by default: times in **years**, residuals in **μs**, variances in **μs²**, radio frequencies in **MHz**.

```python
import pickle
import numpy as np
from treziad.model import Model
from treziad.components import TimingModel, CARMAComponent
from treziad.white_noise import WhiteNoise, convertNoisedictUnits
from treziad.postprocess import ProcessResults
from treziad.utils import YR_TO_S

# Load an enterprise Pulsar (or: enterprise.pulsar.FeatherPulsar.read_feather("psr.feather"))
with open("psr.pkl", "rb") as f:
    psr = pickle.load(f)

t    = psr.toas / YR_TO_S        # TOAs [yr], sorted
obs  = psr.residuals * 1e6       # residuals [μs]
freq = psr.freqs                 # radio frequencies [MHz]

# White noise: keys found in noisedict are fixed, missing ones are sampled
noisedict = convertNoisedictUnits(noisedict, units="us")    # enterprise noisedict (s -> μs)
wn = WhiteNoise(obs_var=(psr.toaerrs * 1e6) ** 2, obs_group=psr.backend_flags,
                t=t, noisedict=noisedict)

# Noise components: weight(f) gives the radio-frequency scaling
red = CARMAComponent("red", weight=lambda f: 1.0,               max_order=4)  # achromatic
dm  = CARMAComponent("dm",  weight=lambda f: (1400.0 / f) ** 2, max_order=4)  # DM (∝ ν⁻²)

# Model with analytic timing-model marginalisation
model = Model([red, dm], wn, timing_model=TimingModel(psr.Mmat))
model.run_mcmc(obs, t, freq=freq, n_chains=10, n_burn=5000, n_samples=15000, seed=0)

# Results
res = ProcessResults(model)
res.summary()                                 # presence probabilities, top (p, q) orders
f_yr = np.logspace(-1.5, 1.0, 200)            # [1/yr]
res.psd("red", f_yr)                          # model-averaged PSD
res.corner("dm")                              # posterior at the most visited order
```

## Deterministic signals

Deterministic delays are added with `MuComponent`. The function arguments are the sampled parameters (one `(min, max)` bound each); arguments with a default value (e.g. TOAs bound with `functools.partial`) stay fixed.

```python
from functools import partial
from treziad.components import MuComponent

# Sinusoid (e.g. annual signal): parameters A [μs], f [1/yr], phi
def sine(A, f, phi, toas=None):
    return A * np.sin(2 * np.pi * f * toas + phi)

sin_comp = MuComponent(name="sine", delay_func=partial(sine, toas=t),
                       bounds=[(0, 10), (0.5, 2.0), (0, 2 * np.pi)])

# Constant offset (only needed without a TimingModel, which already absorbs it)
offset = MuComponent(name="offset", delay_func=lambda mu: mu, bounds=[(-50, 50)])

model = Model([red, dm], wn, timing_model=TimingModel(psr.Mmat),
              mu_components=[sin_comp])
```

## License

MIT, see [LICENSE](LICENSE).

## Citation

If you use `treziad` in your research, please cite
[Quelquejay Leclere & de Montella (2026)](https://arxiv.org/abs/2612.04153):

```bibtex
@article{Leclere:2026hhf,
    author = "Quelquejay Leclere, Hippolyte and de Montella, Luc",
    title = "{State-space modeling and Bayesian inference for pulsar timing data with CARMA processes}",
    eprint = "2612.04153",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    month = "12",
    year = "2026"
}
```