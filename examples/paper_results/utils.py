"""Helpers of pl_recovery.py and carma_recovery.py: functions selectable from
the yaml configs (weights, delays) and config / data preparation."""

import logging

import numpy as np

from treziad.carma import CARMA
from treziad.model import sort_root_theta
from treziad.utils import YR_TO_S


# ---------------------------------------------------------------------
# Functions selectable by name from the yaml configs
# ---------------------------------------------------------------------
# Stochastic components weights w(f), f in MHz
def acr_weight(freqs):
    """Achromatic weight."""
    return 1


def dmv_weight(freqs):
    """Dispersion-measure weight."""
    return (1400 / freqs) ** 2


def sv_weight(freqs):
    """Chromatic (scattering-like) weight."""
    return (1400 / freqs) ** 4


# Deterministic delay
def sine_delay(Amp, f0, **kwargs):
    return Amp * np.sin(2 * np.pi * f0 * kwargs['toas'])


FUNCTIONS = {
    'acr_weight': acr_weight,
    'dmv_weight': dmv_weight,
    'sv_weight': sv_weight,
    'sine_delay': sine_delay,
}


# ---------------------------------------------------------------------
# Config preparation
# ---------------------------------------------------------------------
def prepare_carma_comps(carma_comps, functions):
    """Split CARMA_COMPS into (searched, injected) and prepare each entry:
    order as tuple, weight as function, and for injected ones the
    (log gamma, log omega, ..., log sigma^2) vector `theta_comp` (roots given
    as -gamma +/- i omega in the config, conjugate pairs sorted by increasing
    log gamma as in the posterior samples)."""
    searched = [c for c in carma_comps if c['searched']]
    injected = [c for c in carma_comps if c['inject_order'][0] > 0]
    for c in carma_comps:
        p, q = c['inject_order'] = tuple(c['inject_order'])
        c['weight'] = functions[c['weight']]
        c['injected'] = p > 0
        if p > 0:
            c['theta_comp'] = np.concatenate((
                sort_root_theta(np.log(np.array(c['inject_ar_roots'])), p),
                sort_root_theta(np.log(np.array(c['inject_ma_roots'])), q),
                [c['inject_log_sigma2']]))
    return searched, injected


def prepare_mean_comps(mean_comps, functions):
    for c in mean_comps:
        c['delay_func'] = functions[c['delay_func']]
        c['inject_pars'] = np.array(c['inject_pars'])
        c['bounds'] = [tuple(b) for b in c['bounds']]


def prepare_pl_comps(pl_comps, weight_funcs):
    """Split PL_COMPS into (injected, searched) and attach their weight."""
    for c in pl_comps:
        if c['fakepta_key'] not in weight_funcs:
            raise ValueError(f"Unknown fakepta_key {c['fakepta_key']!r} for "
                             f"{c['name']!r}; expected {list(weight_funcs)}.")
        c['weight'] = weight_funcs[c['fakepta_key']]
    return ([c for c in pl_comps if c['inject']],
            [c for c in pl_comps if c['search']])


def noisedict_from_backend_config(backend_config):
    """Injected white-noise parameters: EFAC always, ECORR for multi-band
    backends, EQUAD for single-band ones."""
    noisedict = {}
    for backend, cfg in backend_config.items():
        noisedict[f'{backend}_efac'] = cfg.get('efac', 1.)
        if len(cfg['sub_bands']) > 1:
            noisedict[f'{backend}_log10_ecorr'] = cfg.get('log10_ecorr', -10.)
        else:
            noisedict[f'{backend}_log10_tnequad'] = cfg.get('log10_equad', -10.)
    return noisedict


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def get_tyears_from_toas(toas):
    """ToAs (s) -> years since the first ToA."""
    return (toas - toas[0]) / YR_TO_S


def rescale_psr_props(psr, to="us"):
    """In place: ToAs in years (t0 = 0), residuals and errors in microseconds."""
    if to != "us":
        raise ValueError("Only to='us' is supported.")
    psr.toas = get_tyears_from_toas(psr.toas)
    psr.residuals = psr.residuals * 1e6
    psr.toaerrs = psr.toaerrs * 1e6
    psr.resvar = psr.toaerrs ** 2          # nominal per-TOA variance (us^2)


def get_injected_carma_comps(injected_comps, t_years, freqs, seed):
    """Realisations (s) of the injected CARMA components at the ToAs, with
    their frequency weight."""
    rng = np.random.default_rng(seed + 1)
    res = []
    for c in injected_comps:
        p, q = c['inject_order']
        y = CARMA.from_theta(c['theta_comp'], p, q).simulate(t_years, rng=rng)
        wk = np.array([c['weight'](f) for f in freqs])
        res.append(wk * y * 1e-6)
    return res


# ---------------------------------------------------------------------
# Power law and white noise
# ---------------------------------------------------------------------
def make_pl_psd(log10_A, gamma):
    """Analytic one-sided PL PSD (us^2 yr, f in 1/yr), enterprise convention."""
    A = 10 ** log10_A
    scaling = 1 / (YR_TO_S * 1e-12)

    def psd(f):
        return A ** 2 / (12 * np.pi ** 2) * f ** (-gamma) * YR_TO_S ** 3 * scaling

    return psd


def rescalePL_log10A(gamma, Tobs, fmax, A0=1e-14, gamma0=4):
    """log10 amplitude of a PL of index gamma with the same integrated power
    between 1/Tobs and fmax as a PL of amplitude A0 and index gamma0
    (Tobs in s, fmax in Hz)."""
    cr_g0 = (fmax * YR_TO_S) ** (1 - gamma0) - (YR_TO_S / Tobs) ** (1 - gamma0)
    if gamma == 1:
        num, cr_g = 1, np.log(fmax * Tobs)
    else:
        num = 1 - gamma
        cr_g = (fmax * YR_TO_S) ** (1 - gamma) - (YR_TO_S / Tobs) ** (1 - gamma)
    return np.log10(A0 * np.sqrt(num / (1 - gamma0) * cr_g0 / cr_g))


def wn_psd(resvar, Tobs):
    """White-noise PSD level, Eq. (19) of arXiv:1907.04341."""
    return 2 * Tobs / np.sum(1. / resvar)


# ---------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------
def marginal_smoothing(model, obs, t, freq, n_draws=100):
    """Smoothed signal of each component (s, normalised to the reference
    frequency) marginalised over the posterior: the smoother is run on n_draws
    evenly spaced posterior samples (parameters and orders) and the draws are
    mixed, mean = E[m], var = E[v + m^2] - E[m]^2. Components absent from a
    draw contribute zero (model-averaged). Returns (mean, std), (n_comp, n)."""
    idx = np.linspace(0, len(model.samples) - 1, n_draws).astype(int)
    m1 = m2 = 0.
    # The smoother logs a few lines per call: silence them over the draws
    level = model.logger.level
    model.logger.setLevel(logging.WARNING)
    try:
        for i in idx:
            mean, var = model._run_smoother(obs, t, freq, model.samples[i],
                                            tuple(model.orders_samples[i]),
                                            backend=model.backend,
                                            unit="s", normalized=True)
            if mean is None:    # no active component in this draw
                continue
            m1 = m1 + mean / n_draws
            m2 = m2 + (var + mean ** 2) / n_draws
    finally:
        model.logger.setLevel(level)
    return m1, np.sqrt(np.maximum(m2 - m1 ** 2, 0.))