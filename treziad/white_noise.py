
import warnings

import numpy as np

from . import utils
from .priors import config_priors as cp

# Epoch identification

def _identify_epochs(t: np.ndarray, obs_group: np.ndarray,
                     dt_epoch: float = 1.0):
    """
    Identify the different epoch from ToA list

    NOTE: Could have issue if two observatories observe exactly at the same time,
          but this is not likely at all (see warning)

    Parameters
    ----------
    t : (n,) array
        Sorted ToAs
    obs_group : (n,) array
        Group name associated with each ToA
    dt_epoch : float
        Time difference threshold for qualifying epochs

    Returns
    -------
    epoch_idx : (n,) int array
        Epoch indices associated to each ToA
    """
    epoch_idx = np.zeros(len(t), dtype=int)
    current_epoch = 0
    for i in range(1, len(t)):
        if t[i] - t[i - 1] >= dt_epoch:
            # If large time separation, different epoch in any case
            current_epoch += 1
        else:
            if obs_group[i] != obs_group[i-1]:
                # Only consider same epoch if in the same group!
                current_epoch += 1
                
                # NOTE: problem if g1 g2 g1 and the two g1 belong to the same epoch
                warnings.warn(f"Two observations from different groups are very close in time: \
                               {obs_group[i-1]} {t[i-1]} and {obs_group[i]} {t[i]}, make sure \
                                the former does not belong to a sub-band ToAs epoch!")
                
        epoch_idx[i] = current_epoch
    return epoch_idx


# Helpers

def convertNoisedictUnits(noisedict: dict, units="us"):
    new_noisedict = noisedict.copy()
    if units == "us":
        # Convert to microseconds
        change = 6
    elif units == "s":
        # Convert to seconds
        change = -6
    else:
        raise ValueError("Unsupported units, use either 'us' or 's'.")

    for key, item in noisedict.items():
        if "equad" in key or "ecorr" in key:
            new_noisedict[key] = item + change

    return new_noisedict
    

def _compute_toa_var(obs_var_i: np.ndarray,
                     efac: float,
                     log10_equad: float) -> np.ndarray:
    """
    Compute per-TOA variance from EFAC and EQUAD.

        var_i = (EFAC * sigma_i)^2 + EQUAD^2

    Parameters
    ----------
    obs_var_i : (m,) array
        Nominal TOA variances (sigma_i^2) for a given backend.
    efac : float
    log10_equad : float
        log10 of EQUAD in the same units as sqrt(obs_var).

    Returns
    -------
    (m,) array of rescaled variances.
    """
    return efac**2 * obs_var_i + 10**(2 * log10_equad)

# Per-group parameter descriptor

class _GroupNoiseSpec:
    """
    Internal descriptor for the noise parameters of a single backend group.

    Stores whether each parameter (EFAC, EQUAD, ECORR) is fixed or free,
    and if fixed, its pre-computed value.

    Parameters
    ----------
    label : str
        Backend group label.
    noisedict : dict
        Dictionary of fixed noise parameter values. Keys are expected to
        end with '<label>_efac', '<label>_log10_tnequad',
        '<label>_log10_ecorr'.
    has_multiband : bool
        Whether this backend has at least one multi-band epoch.
        ECORR is only assigned to backends with has_multiband=True.
    """

    def __init__(self, label, noisedict: dict, has_multiband: bool):
        self.label = label
        self.has_multiband = has_multiband

        # ---- EFAC ----
        efac_key = next((k for k in noisedict
                         if k.endswith(f"{label}_efac")), None)
        if efac_key is not None:
            self.efac_fixed  = True
            self.efac_value  = float(noisedict[efac_key])
        else:
            self.efac_fixed  = False
            self.efac_value  = None

        # ---- EQUAD ----
        equad_key = next((k for k in noisedict
                          if k.endswith(f"{label}_log10_tnequad")), None)
        if not has_multiband:
            # We add EQUAD only for backend with no sub-band ToAs
            if equad_key is not None:
                self.equad_fixed  = True
                self.equad_value  = float(noisedict[equad_key])
            else:
                self.equad_fixed  = False
                self.equad_value  = None
        else:
            # Multi-band epochs: EQUAD is irrelevant for this group
            self.equad_fixed = True   # treated as fixed at zero
            self.equad_value = -12.

        # ---- ECORR (only for groups with multi-band epochs) ----
        ecorr_key = next((k for k in noisedict
                          if k.endswith(f"{label}_log10_ecorr")), None)
        if has_multiband:
            if ecorr_key is not None:
                self.ecorr_fixed = True
                self.ecorr_value = 10 ** (2 * float(noisedict[ecorr_key]))
            else:
                self.ecorr_fixed = False
                self.ecorr_value = None
        else:
            # No multi-band epochs: ECORR is irrelevant for this group
            self.ecorr_fixed = True   # treated as fixed at zero
            self.ecorr_value = 0.0

        # ---- wn_pars for the group
        self.group_pars: dict = {
            'efac': self.efac_value,
            'log10_equad': self.equad_value,
            'ecorr': self.ecorr_value
        }


    @property
    def n_free(self) -> int:
        """Number of free parameters for this group."""
        return (
            (0 if self.efac_fixed  else 1)
            + (0 if self.equad_fixed else 1)
            + (0 if self.ecorr_fixed else 1)
        )

    @property
    def has_ecorr(self) -> bool:
        return self.has_multiband

    def free_par_names(self) -> list[str]:
        names = []
        if not self.efac_fixed:
            names.append(f"{self.label}_efac")
        if not self.equad_fixed:
            names.append(f"{self.label}_log10_tnequad")
        if not self.ecorr_fixed:
            names.append(f"{self.label}_log10_ecorr")
        return names

    def free_par_bounds(self) -> list[tuple]:
        bounds = []
        if not self.efac_fixed:
            bounds.append(tuple(cp['efac']))
        if not self.equad_fixed:
            bounds.append(tuple(cp['log10_equad']))
        if not self.ecorr_fixed:
            bounds.append(tuple(cp['log10_ecorr']))
        return bounds

    def update_pars(self, free_pars: np.ndarray):
        """
        Update the group wn parameters using a slice of the free parameter vector.

        Parameters
        ----------
        free_pars : (n_free,) array
            Free parameters for this group in canonical order:
            [efac (if free), log10_equad (if free), log10_ecorr (if free)].
        """
        idx = 0

        if not self.efac_fixed:
            self.group_pars['efac'] = float(free_pars[idx])
            idx += 1

        if not self.equad_fixed:
            self.group_pars['log10_equad'] = float(free_pars[idx])
            idx += 1

        if not self.ecorr_fixed:
            self.group_pars['ecorr'] = 10 ** (2 * float(free_pars[idx]))
    
# WhiteNoise

class WhiteNoise:
    """
    White-noise model for pulsar timing: per-backend EFAC, EQUAD, and ECORR.

    Each parameter is either fixed (value taken from noisedict) or free
    (sampled during inference). ECORR is only modelled for backend groups
    that have at least one multi-band epoch (i.e. an epoch with more than
    one TOA).

    NOTE: Since we use object argument for the white noise variance vector,
    this can only work if we have sequential updates (for loop in the MCMC).
    NOTE: If we parallelize the different temperatures, we MUST have one
    WhiteNoise object per chain.

    Parameters
    ----------
    obs_var : (n,) array
        Nominal TOA variances (sigma_i^2) in microseconds^2.
    obs_group : (n,) array of str
        Backend label for each TOA.
    t : (n,) array
        TOA times in days, sorted in ascending order.
    noisedict : dict
        Dictionary of known noise parameter values. Parameters present
        here are fixed; absent parameters are free (fitted).
        Expected key suffixes: '<group>_efac', '<group>_log10_tnequad',
        '<group>_log10_ecorr'.
    dt_epoch : float
        Time threshold in days used to identify epochs (default 1.0).

    Attributes
    ----------
    Npar : int
        Total number of free parameters.
    par_names : list of str
        Names of the free parameters, in the order expected by vvf().
    bounds : (Npar, 2) array
        Prior bounds for each free parameter.
    epoch_idx : (n,) int array
        Epoch index for each TOA.
    n_epochs : int
    has_ecorr : bool
        True if any group has a modelled ECORR (i.e. has multi-band epochs).
    """

    def __init__(self,
                 obs_var: np.ndarray,
                 obs_group: np.ndarray,
                 t: np.ndarray,
                 noisedict: dict,
                 dt_epoch: float = 30 / utils.YR_TO_S):

        self.obs_var   = np.asarray(obs_var,   dtype=float)
        self.obs_group = np.asarray(obs_group)
        self.t         = np.asarray(t,         dtype=float)
        self.noisedict = noisedict
        self.dt_epoch  = dt_epoch

        # ---- Epoch structure ----------------------------------------
        # Array of epoch indices associated with each ToA
        self.epoch_idx = _identify_epochs(self.t, 
                                          obs_group=self.obs_group,
                                          dt_epoch=dt_epoch)
        self.n_epochs  = int(self.epoch_idx.max()) + 1

        # Members (TOA indices) for each epoch
        self._epoch_members: list[np.ndarray] = [
            np.where(self.epoch_idx == k)[0]
            for k in range(self.n_epochs)
        ]
        self.epoch_sizes = np.array([len(m) for m in self._epoch_members])

        # ---- Backend groups -----------------------------------------
        self.groups: list[str] = sorted(np.unique(obs_group))
        # Dictionnary containing the grouping mask for each group
        self._sel: dict[str, np.ndarray] = {
            g: self.obs_group == g for g in self.groups
        }

        # For each group, does it appear in at least one multi-band epoch?
        self._group_has_multiband: dict[str, bool] = (
            self._detect_multiband_groups()
        )

        # ---- Per-group parameter descriptors ------------------------
        self._specs: dict[str, _GroupNoiseSpec] = {
            g: _GroupNoiseSpec(
                label=g,
                noisedict=noisedict,
                has_multiband=self._group_has_multiband[g],
            )
            for g in self.groups
        }

        # Pre-cache the groups with fixed/varying WN parameters
        self.fixed_groups: list[str] = [
            g for g in self.groups 
            if (self._specs[g].n_free == 0)
        ] 
        self.varied_groups: list[str] = [
            g for g in self.groups 
            if (self._specs[g].n_free > 0)
        ]

        # Pre-cache the groups with varying/fixed EFAC/EQUAD parameters
        self.fixed_var_groups: list[str] = [
            g for g in self.groups 
            if (self._specs[g].efac_fixed and self._specs[g].equad_fixed)
        ]
        self.varied_var_groups: list[str] = [
            g for g in self.groups if g not in self.fixed_var_groups
        ]

        # Pre-cache the groups with fixed/varying ECORR
        self.fixed_ecorr_groups: list[str] = [
            g for g in self.groups 
            if (self._specs[g].has_ecorr and (self._specs[g].n_free == 0))
        ] 
        self.varied_ecorr_groups: list[str] = [
            g for g in self.groups 
            if (self._specs[g].has_ecorr and (self._specs[g].n_free > 0))
        ]

        # ---- Free parameter layout ----------------------------------
        # Parameters are laid out group by group in sorted group order,
        # within each group: [efac?, log10_equad?, log10_ecorr?].
        self.par_names: list[str] = []
        _bounds: list[tuple] = []
        # Cumulative offset into the free-parameter vector per group
        self._group_par_slice: dict[str, slice] = {}
        offset = 0
        for g in self.groups:
            spec   = self._specs[g]
            names  = spec.free_par_names()
            bounds = spec.free_par_bounds()
            self._group_par_slice[g] = slice(offset, offset + spec.n_free)
            self.par_names.extend(names)
            _bounds.extend(bounds)
            offset += spec.n_free

        self.Npar  = offset
        self.bounds = np.array(_bounds, dtype=float) if _bounds else np.empty((0, 2))

        # ---- ECORR summary ------------------------------------------
        self.has_ecorr: bool = any(
            s.has_ecorr for s in self._specs.values()
        )
        # Indices of multi-band epochs (useful for the filter)
        self.multiband_epoch_ids: np.ndarray = np.where(
            self.epoch_sizes > 1
        )[0]

        # Pre-cache structure of multi-band epochs to avoid repeated indexing
        # in update_rot_Ms.
        self._multiband_epoch_members: list[np.ndarray] = [
            self._epoch_members[j] for j in self.multiband_epoch_ids
        ]
        self._multiband_epoch_groups: np.ndarray = np.array([
            self.obs_group[self._epoch_members[j][0]]
            for j in self.multiband_epoch_ids
        ])

        # ---- Pre-initialize outputs of WhiteNoise class -----------------
        
        # Vector of ToA variances (eigenvalues of Nab in the case of ECORR)
        self._init_var_vec()
        
        # Rotation matrices for ECORR
        #   - rotation matrices default to identity (covers all singletons)
        #   - eigenvalues default to the unrotated diagonal variance slice
        # To fasten ECORR computation
        self._init_batched_epochs()

        # Precompute once the value for the fixed ECORR groups
        for group in self.fixed_ecorr_groups:
            self.update_rot_Ms(group=group)

    # ---- Private helpers --------------------------------------------

    def _init_var_vec(self):
        self.var_vec = np.zeros(len(self.obs_var))
        # Necessary to distinguish rotated from unrotated variance diagonal
        self._diag_var = np.zeros(len(self.obs_var))

        # Precompute once the value for the fixed var_vec groups
        for group in self.fixed_var_groups:
            self.update_var_vec(group)


    def _detect_multiband_groups(self) -> dict[str, bool]:
        """
        For each backend group, determine whether it appears in at least
        one epoch that contains more than one TOA.
        """
        result = {g: False for g in self.groups}
        for members in self._epoch_members:
            if len(members) > 1:
                for g in np.unique(self.obs_group[members]):
                    result[g] = True
        return result

    def _init_batched_epochs(self):
        """
        Group multi-band epochs by their size to allow for batched 
        np.linalg.eigh operations. Pre-allocates memory for speed.
        """
        self._batched_epochs = {}
        
        # We only care about groups that have multi-band epochs
        for group in self.groups:
            if not self._specs[group].has_ecorr:
                continue
                
            idx_s = np.where(self._multiband_epoch_groups == group)[0]
            size_dict = {}
            
            # Group by size
            for i in idx_s:
                j = self.multiband_epoch_ids[i]
                members = self._multiband_epoch_members[i]
                size = len(members)
                
                if size not in size_dict:
                    size_dict[size] = {'j_ids': [], 'members': []}
                
                size_dict[size]['j_ids'].append(j)
                size_dict[size]['members'].append(members)
                
            # Convert to numpy arrays for advanced indexing and pre-allocate R
            for size in size_dict:
                size_dict[size]['j_ids'] = np.array(size_dict[size]['j_ids'])
                # members is shape (K, size)
                size_dict[size]['members'] = np.array(size_dict[size]['members'])
                # Number of epochs of given size
                K = len(size_dict[size]['j_ids'])
                size_dict[size]['K'] = K
                # Pre-allocate the batched covariance matrix (K, size, size)
                size_dict[size]['evals'] = np.empty((K, size))
                size_dict[size]['R_batch'] = np.empty((K, size, size))
                size_dict[size]['M_rots']  = np.empty((K, size, size))
                
            self._batched_epochs[group] = size_dict

    # ---- Public interface -------------------------------------------

    def update_wn_pars(self, wn_pars: np.ndarray, group: str):
        # Update the wn parameters associated with the group
        self._specs[group].update_pars(wn_pars[self._group_par_slice[group]])

    def update_var_vec(self, group: str):
        """
        Update the per-TOA diagonal variance vector (EFAC + EQUAD only) of a given group.

        This is the unrotated diagonal variance, used directly by the
        Kalman filter when no ECORR is present, or as input to the
        rotation step when ECORR is present.

        Parameters
        ----------
        group_list : list
            List of the group names for which to update the variance vectors
        """
        
        # Get the ToA mask associated to the group
        mask = self._sel[group]

        # Update the ToA variance vector
        diag_var = _compute_toa_var(self.obs_var[mask],
                                    self._specs[group].group_pars['efac'], 
                                    self._specs[group].group_pars['log10_equad'])
    
        self.var_vec[mask]   = diag_var
        self._diag_var[mask] = diag_var

    def update_rot_Ms(self, group: str):
        """
        Compute the rotated noise representation for the TOA array observed with 'group'.

        For singleton epochs the rotation is the identity and the diagonal
        variance is unchanged. For multi-band epochs the epoch noise
        covariance R_j = diag(d) + c^2 * 1 1^T is diagonalised via
        np.linalg.eigh; the rotation matrix M_j (rows = eigenvectors) and
        the eigenvalues replace the original diagonal variances.
        Only multi-band epochs trigger eigendecompositions.

        NOTE: Since M_j are orthogonal (real symmetric matrix => orthonormal
        eigenvectors), no Jacobian correction to the log-likelihood is
        needed when applying the rotation.
        """
    
        ecorr_val = self._specs[group].group_pars['ecorr']
        
        # Iterate through the distinct sizes of epochs in this group
        for size, batch in self._batched_epochs[group].items():
            members_mat = batch['members']  # shape (K, size)
            R_batch = batch['R_batch']      # shape (K, size, size)

            # Extract all unrotated diagonal variances for this batch
            diag_var_batch = self._diag_var[members_mat] # shape (K, size)

            if size > 2:
                # 1. Fill the pre-allocated batch array with ecorr_val
                R_batch.fill(ecorr_val)

                # 2. Add unrotated variances to the diagonals
                # Advanced indexing to add to the diagonals of the (K, size, size) batch
                idx = np.arange(size)
                R_batch[:, idx, idx] += diag_var_batch
                
                # 3. Batched eigendecomposition (C-level loop)
                batch['evals'], evecs = np.linalg.eigh(R_batch)
            
                # evecs is shape (K, size, size). M_rot = evecs.T for each matrix.
                # We transpose the last two dimensions to get the rotation matrices.
                batch['M_rots'] = evecs.transpose(0, 2, 1)

            # TODO: we could may be fasten the size = 3 case using analytical eigenvalues
            
            else:
                # Analytical
                d1, d2 = diag_var_batch[:,0], diag_var_batch[:,1]

                # Compute eigenvalues
                a = (d1 - d2) * 0.5
                mean = (d1 + d2) * 0.5 + ecorr_val
                det  = np.sqrt(a**2 + ecorr_val**2)

                batch['evals'][:, 0] = mean - det
                batch['evals'][:, 1] = mean + det

                # Compute normalized eigenvectors
                cos2t = a / det
                ct = np.sqrt(0.5 * (1 + cos2t))
                st = np.sqrt(0.5 * (1 - cos2t))

                # Build rotation matrix
                M = batch['M_rots']
                M[:, 0, 0] = -st; M[:, 0, 1] = ct
                M[:, 1, 0] =  ct; M[:, 1, 1] = st

            # 4. Store results back
            # evals is shape (K, size) - we can assign it directly via advanced indexing!
            self.var_vec[members_mat] = batch['evals']

    def update_all(self, wn_pars):
        for group in self.varied_groups:
            # Update the group WN parameters
            self.update_wn_pars(wn_pars, group=group)

            # Unrotated diagonal variances: (n,) — O(n) cost, unavoidable
            if group in self.varied_var_groups:
                self.update_var_vec(group=group)

            if group in self.varied_ecorr_groups:
                # Update the rotation matrices and rotate the variance vector
                self.update_rot_Ms(group=group)

        return self.var_vec


    def apply_ecorr_rotation(self, obs_c: np.ndarray | None, B: np.ndarray | None,
                             inv=False):
        """
        Pre-rotate observations and measurement vectors in-place using 
        batched rotation matrices. Eliminates the per-epoch Python loop.

        Parameters
        ----------
        obs_c : (n,) writable array, centred observations
        B     : (n, p) writable array, measurement matrix
        inv   : Boolean indicating whether to reverse the rotation

        Returns
        -------
        obs_c, B : modified in-place
        """
        if not self.has_ecorr:
            return obs_c, B

        # Check whether we need to rotate obs/B
        rotate_obs = obs_c is not None
        rotate_B   = B is not None

        for group in self.groups:
            # Nothing to do with single-ToA epochs
            if group not in self._batched_epochs:
                continue

            for _, batch in self._batched_epochs[group].items():
                members_mat = batch['members']  # shape (K, size)
                if not inv:
                    M_rots = batch['M_rots']    # shape (K, size, size)
                else:
                    # Transpose to get inverse matrix (orthogonal)
                    M_rots = np.transpose(batch['M_rots'],
                                          axes=(0, 2, 1))

                # 1. Vectorized rotation of obs_c (1D vector)
                # (K, size, size) @ (K, size) -> (K, size)
                if rotate_obs:
                    obs_c[members_mat] = np.einsum('kij,kj->ki', M_rots, obs_c[members_mat])

                if rotate_B: 
                    # 2. Vectorized rotation of B matrix (2D matrix)
                    # (K, size, size) @ (K, size, p) -> (K, size, p)
                    B[members_mat] = M_rots @ B[members_mat]

        return obs_c, B

    # ---- White noise level ----
    def inverse_Tf(self, wn_pars, f, fp=None):
        """
        Inverse-noise-weighted transmission function without timing model,
        Eq. (26) of arXiv:1907.04341:

            N^-1(f, f') = 1/(2T) sum_kl e^{i 2pi f t_k} [C^-1]_kl e^{-i 2pi f' t_l}

        with C the white-noise covariance, using the
        ECORR rotation C^-1 = M^T diag(1 / var_vec) M.

        Parameters
        ----------
        wn_pars : (Npar,) array
            Free white-noise parameters.
        f : float or (nf,) array
            Frequencies, in inverse units of t.
        fp : float or (nfp,) array, optional
            Second frequencies. If None, the diagonal N^-1(f, f) is returned.

        Returns
        -------
        (nf,) real array if fp is None, else (nf, nfp) complex array
        """
        self.update_all(wn_pars)

        Tobs = self.t.max() - self.t.min()
        f = np.atleast_1d(np.asarray(f, dtype=float))

        # Rotated Fourier vectors M a, (n, nf)
        Ma = np.exp(2j * np.pi * self.t[:, None] * f[None, :])
        _, Ma = self.apply_ecorr_rotation(None, Ma)

        if fp is None:
            # b = conj(a) and M is real: sum_i |(M a)_i|^2 / var_i
            Ninv = np.sum(np.abs(Ma) ** 2 / self.var_vec[:, None], axis=0)
            return np.squeeze(Ninv / (2 * Tobs))

        fp = np.atleast_1d(np.asarray(fp, dtype=float))
        Mb = np.exp(-2j * np.pi * self.t[:, None] * fp[None, :])
        _, Mb = self.apply_ecorr_rotation(None, Mb)

        Ninv = Ma.T @ (Mb / self.var_vec[:, None])
        return np.squeeze(Ninv / (2 * Tobs))

    # ---- Diagnostics ------------------------------------------------

    def epoch_summary(self) -> str:
        """Human-readable summary of the epoch structure."""
        n_multi = len(self.multiband_epoch_ids)
        lines = [
            f"n_epochs             : {self.n_epochs}",
            f"has_ecorr            : {self.has_ecorr}",
            f"n_multiband_epochs   : {n_multi}",
            f"epoch size min/max   : "
            f"{self.epoch_sizes.min()} / {self.epoch_sizes.max()}",
            f"epoch size mean      : {self.epoch_sizes.mean():.2f}",
            f"free parameters ({self.Npar}): {self.par_names}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        
        return (
            f"WhiteNoise("
            f"Ngroups={len(self.groups)}, "
            f"Npar={self.Npar}, "
            f"has_ecorr={self.has_ecorr}, "
            f"n_epochs={self.n_epochs}, "
            f"n_multiband={len(self.multiband_epoch_ids)})"
        )