import inspect
import logging

import astropy.units as u
import numpy as np

YR_TO_S = u.yr.to(u.s)

def check_sep(r, sep_min, eps=1e-15):
    """
    Check that all roots are separated by at least a minimum relative difference.

    Args:
        r (array): Array of roots.
        sep_min (float): Minimum relative separation tolerated.
        eps (float): Small value to prevent division by zero.

    Returns:
        bool: True if all roots are sufficiently separated relatively.
    """
    r = np.asarray(r)

    # Pairwise absolute differences |r_i - r_j|
    diffs = np.abs(r[:, None] - r[None, :])

    # Pairwise max magnitudes max(|r_i|, |r_j|)
    abs_r = np.abs(r)
    max_mags = np.maximum(abs_r[:, None], abs_r[None, :])

    # Relative differences |r_i - r_j| / max(|r_i|, |r_j|)
    rel_diffs = diffs / (max_mags + eps)

    # Check upper triangle excluding the main diagonal
    return not np.any(
        rel_diffs[np.triu_indices(len(r), k=1)] < sep_min
    )

def has_constant_column(arr: np.ndarray) -> bool:
    N_col = arr.shape[1]
    for j in range(N_col):
        col = arr[:,j]
        if np.all(col - col[0] == 0.):
            return True
        
    return False

def getParNamesFromSignature(func):
    # 1. Get the signature
    sig = inspect.signature(func)

    # 2. Filter out *args, **kwargs and arguments with a default value
    #    (fixed inputs such as toas, e.g. bound with functools.partial)
    return [
        name
        for name, param in sig.parameters.items()
        if param.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and param.default is inspect.Parameter.empty
    ]

def set_logger(out_dir=None):
    if out_dir:
        logging.basicConfig(filename=f'{out_dir}/log.log', encoding='utf-8', 
                            level=logging.DEBUG, force=True)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.ticker").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.pyplot").setLevel(logging.WARNING)
    