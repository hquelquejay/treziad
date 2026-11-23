config_priors = {
    # wn
    "efac": (0.25, 4.0),
    "log10_equad": (-4.0, 3.0), # μs
    "log10_ecorr": (-4.0, 3.0),
    # carma
    "ln_Re_root": (-3.9, 3.9), # ~ 7 day < tau < 50 yr
    "ln_Im_root": (-2.1, 5.8), # (2 pi) / (50 yr) < |Im r| / (2 pi) < 1 / (7 days)
    "ln_sigma2": (-10, 10), # 1/148 us < sigma < 148 us
    # DC component
    "mu": (-50, 50), # μs
}