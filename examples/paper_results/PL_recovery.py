"""
pl_recovery.py — Injection/recovery demo: a classical power-law (PL) signal is
injected into a simulated pulsar (fakepta) and recovered with the CARMA
product-space search (treziad). The recovered PSD and the smoothed
reconstruction are displayed, nothing is written to disk.

Runs as is with the defaults set below (config, seed), and accepts the config
and the seed on the command line:

    python pl_recovery.py -c configs/pl_recovery.yml --seed 7

Pipeline
--------
  1. simulate a pulsar (fakepta) with multi-band epochs and white noise
  2. inject power-law processes (achromatic / DM / chromatic) with known
     (log10_A, gamma)
  3. build the Model (TimingModel, WhiteNoise, CARMAComponents to search)
  4. run the product-space MCMC
  5. display: presence probabilities, recovered vs injected PSD, smoothing
"""

import argparse
import logging
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from fakepta.fake_pta import make_fake_array
from treziad.components import CARMAComponent, MuComponent, TimingModel
from treziad.model import Model
from treziad.postprocess import ProcessResults
from treziad.utils import YR_TO_S
from treziad.white_noise import WhiteNoise, convertNoisedictUnits

# Helpers of the paper scripts (utils.py, next to this file)
from utils import (FUNCTIONS, marginal_smoothing, get_tyears_from_toas, make_pl_psd,
                   noisedict_from_backend_config, prepare_mean_comps,
                   prepare_pl_comps, rescale_psr_props, rescalePL_log10A,
                   wn_psd)

# =====================================================================
# Default settings
# =====================================================================
HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "configs" / "PL_config.yaml"   
DEFAULT_SEED = 42
QUANTILES = (0.16, 0.84)       # credible interval of the displayed PSD
N_SMOOTH = 100                 # posterior samples used for the smoothing

# Frequency weight of each power law, keyed by fakepta injection key (see
# utils.py): RN achromatic, DM (1400 MHz / f)^2, Sv (1400 MHz / f)^4
WEIGHT_FUNCS = {'RN': FUNCTIONS['acr_weight'],
                'DM': FUNCTIONS['dmv_weight'],
                'Sv': FUNCTIONS['sv_weight']}

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# =====================================================================
# 1-2. Simulation and injection
# =====================================================================
def simulate_injection(config, seed):
    """Simulate the pulsar and inject white noise, PL and mean signals."""
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    psr_rng = np.random.default_rng(config.get('PSR_SEED', seed))

    # PL components: injection truth + search settings
    inject_comps, search_comps = prepare_pl_comps(config['PL_COMPS'],
                                                  WEIGHT_FUNCS)

    Tobs = config['Tobs']
    Tobs_sec = Tobs * YR_TO_S
    for c in inject_comps:
        c['n_modes'] = int(Tobs_sec * c['Fmax'] / c['Flow_factor'])
        c['f_psd'] = np.linspace(c['Flow_factor'] / Tobs_sec, c['Fmax'],
                                 c['n_modes'])
        c['df'] = np.diff(c['f_psd'])[0]
        # Truncate the injection with a low-frequency cut-off
        mask = c['f_psd'] > c.get('inject_above', -np.inf) / Tobs_sec
        c['f_psd'] = c['f_psd'][mask]
        logger.info(f"Injected {c['n_modes']} modes for component "
                    f"{c['name']}, from {c['f_psd'][0]:.2e} Hz "
                    f"to {c['f_psd'][-1]:.2e} Hz")

    # Mean components: injection truth + search settings
    mean_comps = config['MEAN_COMPS'] if config.get('MEAN_COMPS') else []
    prepare_mean_comps(mean_comps, FUNCTIONS)

    # White-noise backend configuration
    backend_config = config['backend_config']
    noisedict = noisedict_from_backend_config(backend_config)

    # fakepta needs RN/DM/Sv keys present (None if absent)
    custom_model = {'RN': None, 'DM': None, 'Sv': None}
    for c in inject_comps:
        custom_model[c['fakepta_key']] = c['n_modes']
        prefix = c['noisedict_prefix']
        noisedict[f'{prefix}_log10_A'] = c['log10_A']
        noisedict[f'{prefix}_gamma'] = c['gamma']

    psr = make_fake_array(npsrs=1, Tobs=Tobs, ntoas=config['ntoas'],
                          gaps=True, pdist=None, isotropic=False,
                          noisedict=noisedict, custom_model=custom_model,
                          backend_config=backend_config,
                          rng=psr_rng)[0]
    psr.make_ideal()                          # whiten residuals
    psr.add_white_noise(add_ecorr=True, rng=rng)

    # Inject the power-law process(es) with fakepta's native spectra
    injected_res = {}
    for c in inject_comps:
        current_res = psr.residuals.copy()
        # Rescale the amplitude to get a constant variance between 1/Tobs
        # and fmax
        c['log10_A'] = np.round(rescalePL_log10A(c['gamma'], Tobs=Tobs_sec,
                                                 fmax=c['Fmax']), 2)
        kwargs = dict(spectrum='powerlaw', log10_A=c['log10_A'],
                      gamma=c['gamma'], f_psd=c['f_psd'], df=c['df'],
                      rng=rng)
        if c['fakepta_key'] == 'RN':
            psr.add_red_noise(**kwargs)
        elif c['fakepta_key'] == 'DM':
            psr.add_dm_noise(**kwargs)
        elif c['fakepta_key'] == 'Sv':
            psr.add_chromatic_noise(**kwargs)
        injected_res[c['name']] = psr.residuals - current_res

    # ToAs in years with t0 = 0 (pre-rescaling, same timescale as above)
    t_years = get_tyears_from_toas(psr.toas)

    # Deterministic (mean) components
    for c in mean_comps:
        psr.residuals += c['delay_func'](*c['inject_pars'],
                                         **{'toas': t_years})

    return (psr, rng, noisedict, t_years,
            inject_comps, search_comps, mean_comps, injected_res)


# =====================================================================
# 3. Model
# =====================================================================
def build_model(config, psr, noisedict, search_comps, mean_comps, t_years):
    """Rescale psr to the analysis units (in place) and build the Model."""
    rescale_psr_props(psr, to="us")           # years / microseconds

    timing_model = TimingModel(psr.Mmat) if config['tm_marginalize'] else None

    # White-noise parameters fixed to their injected values
    known_noisedict = {key: v for key, v in noisedict.items()
                       if any(k in key for k in config['known_wn_pars'])}

    white_noise = WhiteNoise(
        obs_var=psr.resvar,
        obs_group=psr.backend_flags,
        t=psr.toas,
        noisedict=convertNoisedictUnits(known_noisedict, units="us"),
    )
    logger.info("\n%s\n", white_noise.epoch_summary())

    model = Model(
        components=[CARMAComponent(name=c['name'], weight=c['weight'],
                                   max_order=c['max_order'])
                    for c in search_comps],
        mu_components=[MuComponent(name=c['name'],
                                   delay_func=partial(c['delay_func'],
                                                      toas=t_years),
                                   bounds=c['bounds'])
                       for c in mean_comps],
        white_noise=white_noise,
        timing_model=timing_model,
        logger=logger,
    )
    logger.info("\n%s", model)
    return model


# =====================================================================
# 5. Displays
# =====================================================================
def plot_psd(results, psr, config, inject_comps, search_comps, rng):
    """Recovered (model-averaged) PSD against the injected power law."""
    Tobs = config['Tobs']
    ci = (100 * QUANTILES[0], 100 * QUANTILES[1])

    max_fmax_yr = YR_TO_S * max((c['Fmax'] for c in inject_comps),
                                default=1e-7)
    f_psd_yr = np.logspace(np.log10(1 / Tobs) - .5, np.log10(max_fmax_yr), 30)

    fig, axs = results.psd_grid([c['name'] for c in search_comps],
                                freqs=f_psd_yr, ci=ci)
    axs = np.atleast_1d(axs)

    pl_psd = {c['name']: make_pl_psd(c['log10_A'], c['gamma'])
              for c in inject_comps}
    band = {c['name']: (min(c['f_psd']) * YR_TO_S, max(c['f_psd']) * YR_TO_S)
            for c in inject_comps}

    for i, c in enumerate(search_comps):
        name = c['name']
        if name not in pl_psd:
            continue
        f_min, f_max = band[name]
        f_inj = f_psd_yr[(f_psd_yr >= f_min) & (f_psd_yr <= f_max)]
        axs[i].loglog(f_inj, pl_psd[name](f_inj), ls="--", color="k", lw=2,
                      label=f"{name} - Injected PL "
                            f"(log10_A={c['log10_A']}, gamma={c['gamma']})")
        axs[i].axvline(x=1 / Tobs, lw=2, ls="dotted", color="#323538",
                       label="1 / Tobs")

    P_WN = wn_psd(psr.resvar, Tobs)
    for ax in axs:
        ax.axhline(y=P_WN, ls="-.", color="#A99B9B", lw=2, label="WN Floor")
        ax.legend(loc="lower left", fontsize=8)
    injected = ", ".join(f"{c['name']}: gamma={c['gamma']:.3g}, "
                         f"log10_A={c['log10_A']}" for c in inject_comps)
    fig.suptitle(f"Recovered PSD (injected power law: {injected})")
    fig.tight_layout(rect=(0, 0, 1, 0.94))     # leave room for the title
    return fig


def plot_smoothing(model, obs, t, freq, t_years, inject_comps, search_comps,
                   injected_res):
    """Posterior-marginalised smoothed reconstruction against the injected
    signals."""
    mean, std = marginal_smoothing(model, obs, t, freq, N_SMOOTH)

    fig = plt.figure(figsize=(10, 6))
    for c in inject_comps:
        inj = injected_res[c['name']] / c['weight'](freq)
        plt.plot(t_years, inj - np.mean(inj), '^', lw=2,
                 label=f"Injected - {c['name']}")
    for k, c in enumerate(search_comps):
        if model.p_present[k] > 0.25:
            c_mean = mean[k] - np.mean(mean[k])
            line, = plt.plot(t_years, c_mean, '.', lw=2,
                             label=f"Mean - {c['name']}")
            plt.fill_between(t_years, c_mean - std[k], c_mean + std[k],
                             alpha=0.35, color=line.get_color(),
                             label=f"68% CI - {c['name']}")
    plt.legend()
    plt.title("Smoothed reconstruction (marginalised over the posterior)")
    plt.xlabel("ToAs [yr]")
    plt.ylabel("Residuals [s]")
    return fig


# =====================================================================
# Main
# =====================================================================
def run_pl_recovery(config_path=DEFAULT_CONFIG, seed=DEFAULT_SEED):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    (psr, rng, noisedict, t_years,
     inject_comps, search_comps, mean_comps,
     injected_res) = simulate_injection(config, seed)

    model = build_model(config, psr, noisedict, search_comps, mean_comps,
                        t_years)

    obs, t, freq = psr.residuals, psr.toas, psr.freqs
    model.run_mcmc(
        obs, t, freq=freq,
        thin=config['THIN'],
        n_chains=config['N_CHAINS'], T_max=config['T_MAX'],
        n_burn=config['N_BURN'], n_samples=config['N_SAMPLES'],
        seed=seed, backend=config['backend'],
        verbose=config.get('verbose', True),
        R0_floor=config.get('R0_floor', None),
        vihola_mode='block',
    )

    results = ProcessResults(model)

    # Presence probability and most visited orders per searched component
    # (a power law has no "true" CARMA order, only an analytic PSD)
    for c in search_comps:
        logger.info(f"\nComponent '{c['name']}': "
                    f"P(present) = {results.presence_probability(c['name']):.3f}")
        for pq, frac in results.order_posterior(c['name'], top=5):
            logger.info(f"    {pq}: {frac:.3f}")

    plot_psd(results, psr, config, inject_comps, search_comps, rng)
    plot_smoothing(model, obs, t, freq, t_years, inject_comps, search_comps,
                   injected_res)
    plt.show()
    return model, results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Recovery of a power-law injection (displays, no output).")
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"Config file [{DEFAULT_CONFIG}]")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Seed of the run [{DEFAULT_SEED}]")
    # parse_known_args: tolerate the extra arguments added by some IDEs
    options, _ = parser.parse_known_args()

    run_pl_recovery(config_path=options.config, seed=options.seed)