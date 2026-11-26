"""
carma_recovery.py — Injection/recovery demo: a CARMA(p, q) process of known
order and roots is injected into a simulated pulsar (fakepta) and recovered
with the CARMA product-space search (treziad). The recovered PSD, the
smoothed reconstruction and the order posterior are displayed, nothing is
written to disk.

Runs as is with the defaults set below (config, seed), and accepts the config
and the seed on the command line:

    python carma_recovery.py -c configs/carma_recovery.yml --seed 7

Pipeline
--------
  1. simulate a pulsar (fakepta) with multi-band epochs and white noise
  2. inject CARMA processes with known order, roots and variance
  3. build the Model (TimingModel, WhiteNoise, CARMAComponents to search)
  4. run the product-space MCMC
  5. display: order recovery, recovered vs injected PSD, smoothing
"""

import argparse
import logging
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from fakepta.fake_pta import make_fake_array
from treziad.carma import CARMA
from treziad.components import CARMAComponent, MuComponent, TimingModel
from treziad.model import Model
from treziad.postprocess import ProcessResults
from treziad.white_noise import WhiteNoise, convertNoisedictUnits

# Helpers of the paper scripts (utils.py, next to this file)
from utils import (FUNCTIONS, marginal_smoothing, get_injected_carma_comps, get_tyears_from_toas,
                   noisedict_from_backend_config, prepare_carma_comps,
                   prepare_mean_comps, rescale_psr_props, wn_psd)

# =====================================================================
# Default settings
# =====================================================================
HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "configs" / "config_wn+rn.yaml"  
DEFAULT_SEED = 42
QUANTILES = (0.16, 0.84)       # credible interval of the displayed PSD
N_SMOOTH = 100                 # posterior samples used for the smoothing

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# =====================================================================
# 1-2. Simulation and injection
# =====================================================================
def simulate_injection(config, seed):
    """Simulate the pulsar and inject white noise, CARMA and mean signals."""
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    psr_rng = np.random.default_rng(config.get('PSR_SEED', seed))

    # CARMA components: injection truth + search settings. Each entry has
    #   name, weight (name of a function of FUNCTIONS), searched, max_order,
    #   inject_order (p, q), inject_ar_roots / inject_ma_roots
    #   (gamma_1, omega_1, ..., [real root if odd order]; roots -gamma +/- i omega),
    #   inject_log_sigma2 (log driving variance)
    searched_comps, injected_comps = prepare_carma_comps(config['CARMA_COMPS'],
                                                         FUNCTIONS)

    # Mean components: injection truth + search settings
    mean_comps = config['MEAN_COMPS'] if config.get('MEAN_COMPS') else []
    prepare_mean_comps(mean_comps, FUNCTIONS)

    # White-noise backend configuration
    backend_config = config['backend_config']
    noisedict = noisedict_from_backend_config(backend_config)

    # fakepta needs RN/DM/Sv keys present (None if absent): the CARMA
    # processes are injected directly into the residuals, so no GP model here
    custom_model = {'RN': None, 'DM': None, 'Sv': None}

    psr = make_fake_array(npsrs=1, Tobs=config['Tobs'], ntoas=config['ntoas'],
                          gaps=True, pdist=None, isotropic=False,
                          noisedict=noisedict, custom_model=custom_model,
                          backend_config=backend_config,
                          rng=psr_rng)[0]
    psr.make_ideal()                          # whiten residuals
    psr.add_white_noise(add_ecorr=True, rng=rng)

    # ToAs in years with t0 = 0 (pre-rescaling): the CARMA realisation is
    # generated at these times so the injected timescales match the search
    t_years = get_tyears_from_toas(psr.toas)

    injected_res = {}
    for c, res in zip(injected_comps,
                      get_injected_carma_comps(injected_comps, t_years,
                                               psr.freqs, seed)):
        psr.residuals += res
        injected_res[c['name']] = res

    # Deterministic (mean) components
    for c in mean_comps:
        psr.residuals += c['delay_func'](*c['inject_pars'],
                                         **{'toas': t_years})

    return (psr, rng, noisedict, t_years,
            searched_comps, injected_comps, mean_comps, injected_res)


# =====================================================================
# 3. Model
# =====================================================================
def build_model(config, psr, noisedict, searched_comps, mean_comps, t_years):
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
                    for c in searched_comps],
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
def log_order_recovery(model, results, searched_comps):
    """Presence probability, P(true order) and most visited wrong orders."""
    n_kept = len(model.orders_samples)
    for k, c in enumerate(searched_comps):
        true_pq = tuple(c['inject_order'])
        n_true = sum(1 for o in model.orders_samples if o[k] == true_pq)
        logger.info(f"\nComponent '{c['name']}' (injected order {true_pq}):")
        logger.info(f"  P(exactly true order) = {n_true / n_kept:.3f}")
        logger.info(f"  P(present)            = "
                    f"{results.presence_probability(c['name']):.3f}")

        wrong = {}
        for o in model.orders_samples:
            if o[k][0] > 0 and o[k] != true_pq:
                wrong[o[k]] = wrong.get(o[k], 0) + 1
        if wrong:
            logger.info("  most visited wrong orders:")
            for pq, cnt in sorted(wrong.items(), key=lambda x: -x[1])[:5]:
                logger.info(f"    {pq}: {cnt / n_kept:.3f}")


def plot_psd(results, psr, config, searched_comps):
    """Recovered (model-averaged) PSD against the injected CARMA PSD."""
    Tobs = config['Tobs']
    ci = (100 * QUANTILES[0], 100 * QUANTILES[1])

    dt_mean = Tobs / len(psr.toas)
    f_psd = np.logspace(np.log10(1 / Tobs) - .5,
                        np.log10(1 / dt_mean) - .5, 30)

    fig, axs = results.psd_grid([c['name'] for c in searched_comps],
                                freqs=f_psd, ci=ci)
    axs = np.atleast_1d(axs)

    for i, c in enumerate(searched_comps):
        p, q = c['inject_order']
        if p == 0:
            continue
        true_psd = CARMA.from_theta(c['theta_comp'], p, q).psd(f_psd)
        axs[i].plot(f_psd, true_psd, ls="--", color="k", lw=2,
                    label=f"{c['name']} - Injected ({p}, {q})")
        axs[i].axvline(x=1 / Tobs, lw=2, ls="dotted", color="#323538",
                       label="1 / Tobs")

    P_WN = wn_psd(psr.resvar, Tobs)
    for ax in axs:
        ax.axhline(y=P_WN, ls="-.", color="#A99B9B", lw=2, label="WN Floor")
        ax.legend(loc="lower left", fontsize=8)
    injected = ", ".join(f"{c['name']}: CARMA{tuple(c['inject_order'])}"
                         for c in searched_comps if c['injected'])
    fig.suptitle(f"Recovered PSD (injected {injected})")
    fig.tight_layout(rect=(0, 0, 1, 0.94))     # leave room for the title
    return fig


def plot_smoothing(model, obs, t, freq, t_years, injected_comps,
                   searched_comps, injected_res):
    """Posterior-marginalised smoothed reconstruction against the injected
    signals."""
    mean, std = marginal_smoothing(model, obs, t, freq, N_SMOOTH)

    fig = plt.figure(figsize=(10, 6))
    for c in injected_comps:
        inj = injected_res[c['name']] / c['weight'](freq)
        plt.plot(t_years, inj - np.mean(inj), '^', lw=2,
                 label=f"Injected - {c['name']}")
    for k, c in enumerate(searched_comps):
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
def run_carma_recovery(config_path=DEFAULT_CONFIG, seed=DEFAULT_SEED):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    (psr, rng, noisedict, t_years,
     searched_comps, injected_comps, mean_comps,
     injected_res) = simulate_injection(config, seed)

    model = build_model(config, psr, noisedict, searched_comps, mean_comps,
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

    log_order_recovery(model, results, searched_comps)

    plot_psd(results, psr, config, searched_comps)
    plot_smoothing(model, obs, t, freq, t_years, injected_comps,
                   searched_comps, injected_res)
    plt.show()
    return model, results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Recovery of a CARMA injection (displays, no output).")
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"Config file [{DEFAULT_CONFIG}]")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Seed of the run [{DEFAULT_SEED}]")
    # parse_known_args: tolerate the extra arguments added by some IDEs
    options, _ = parser.parse_known_args()

    run_carma_recovery(config_path=options.config, seed=options.seed)