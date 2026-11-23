import ctypes
import os

import numpy as np

# =====================================================================
# C library loading
# =====================================================================

_LIB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "backends",
    "carma_model_core.so",
)
_lib = ctypes.CDLL(_LIB_PATH)

_lib.composite_run_filter.restype = ctypes.c_double
_lib.composite_run_filter.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),   # state_mean
    ctypes.POINTER(ctypes.c_double),   # P
    ctypes.POINTER(ctypes.c_double),   # roots
    ctypes.POINTER(ctypes.c_double),   # V_tilde
    ctypes.POINTER(ctypes.c_double),   # b_tilde_all (n, p_total)
    ctypes.POINTER(ctypes.c_double),   # obs_centered
    ctypes.POINTER(ctypes.c_double),   # dt_arr
    ctypes.POINTER(ctypes.c_double),   # obs_var
]

_lib.composite_run_filter_diffuse.restype = ctypes.c_double
_lib.composite_run_filter_diffuse.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),   # state_mean
    ctypes.POINTER(ctypes.c_double),   # P_star
    ctypes.POINTER(ctypes.c_double),   # P_inf
    ctypes.POINTER(ctypes.c_double),   # roots
    ctypes.POINTER(ctypes.c_double),   # V_tilde
    ctypes.POINTER(ctypes.c_double),   # b_tilde_all (n, p_total)
    ctypes.POINTER(ctypes.c_double),   # obs_centered
    ctypes.POINTER(ctypes.c_double),   # dt_arr
    ctypes.POINTER(ctypes.c_double),   # obs_var
]

## Storing functions

_lib.composite_run_filter_store.restype = ctypes.c_double
_lib.composite_run_filter_store.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),   # roots
    ctypes.POINTER(ctypes.c_double),   # V_tilde
    ctypes.POINTER(ctypes.c_double),   # b_tilde_all (n, p_total)
    ctypes.POINTER(ctypes.c_double),   # obs_centered
    ctypes.POINTER(ctypes.c_double),   # dt_arr
    ctypes.POINTER(ctypes.c_double),   # obs_var
    ctypes.POINTER(ctypes.c_double),   # v_hist
    ctypes.POINTER(ctypes.c_double),   # a_hist
    ctypes.POINTER(ctypes.c_double),   # P_hist
]

_lib.composite_run_filter_diffuse_store.restype = ctypes.c_double
_lib.composite_run_filter_diffuse_store.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),   # state_hist_raw
    ctypes.POINTER(ctypes.c_double),   # Pstar_hist_raw
    ctypes.POINTER(ctypes.c_double),   # Pinf_hist_raw
    ctypes.POINTER(ctypes.c_double),   # roots_raw
    ctypes.POINTER(ctypes.c_double),   # V_tilde_raw
    ctypes.POINTER(ctypes.c_double),   # b_tilde_all_raw
    ctypes.POINTER(ctypes.c_double),   # obs_centered
    ctypes.POINTER(ctypes.c_double),   # dt_arr
    ctypes.POINTER(ctypes.c_double),   # obs_var
    ctypes.POINTER(ctypes.c_double),   # v_hist
    ctypes.POINTER(ctypes.c_int)       # d_idx_out
]

def _ptr(a):
    """Return a ctypes double pointer to a numpy array's data buffer."""
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

# =====================================================================
# Generic Kalman Backend
# =====================================================================

class KalmanBackend():
    def __init__(self, dt_arr, n_obs, n_tm):
        self.dt_arr = dt_arr
        self.n_obs = n_obs
        self.n_diffuse = n_tm

    def add_diffuse_part(self, roots_c, V_c, B_c, 
                         p_carma, M_tm=None):

        if self.n_diffuse == 0:
            # Nothing to add, only CARMA components
            roots = roots_c
            V     = V_c   
            B     = B_c
            p_tot = p_carma
        else:
            # Concatenate timing model to CARMA(s)
            p_tot = p_carma + self.n_diffuse

            roots = np.zeros(p_tot, dtype=np.complex128)
            roots[:p_carma] = roots_c

            V = np.zeros((p_tot, p_tot), dtype=np.complex128)
            V[:p_carma, :p_carma] = V_c

            B = np.zeros((self.n_obs, p_tot), dtype=np.complex128)
            B[:, :p_carma] = B_c
            B[:, p_carma:] = M_tm

        return roots, V, B, p_tot


# =====================================================================
# C Backend
# =====================================================================

class CBackend(KalmanBackend):
    def __init__(self, dt_arr, n_obs, n_tm):
        self.dt_arr = np.ascontiguousarray(dt_arr, dtype=np.float64)
        self.n_obs = n_obs
        self.n_diffuse = n_tm

    def prepare_kalman_inputs(self, roots_c, V_c, B_c, 
                              p_carma, M_tm=None):
        return self.add_diffuse_part(roots_c, V_c, B_c, 
                                     p_carma, M_tm=M_tm)

    def loglike(self, roots, V, B, obs_c, obs_var, sizes, store=False):
        
        if self.n_diffuse == 0:
            state_mean = np.zeros(sizes['p_carma'], dtype=np.complex128)
            P = np.ascontiguousarray(V.copy(), dtype=np.complex128)
        else:
            P_star = np.ascontiguousarray(V.copy(), dtype=np.complex128)
            P_inf  = np.zeros((sizes['p_tot'], sizes['p_tot']), dtype=np.complex128)
            P_inf[np.arange(sizes['p_carma'], sizes['p_tot']),
                  np.arange(sizes['p_carma'], sizes['p_tot'])] = 1.0
            P_inf = np.ascontiguousarray(P_inf, dtype=np.complex128)
            state_mean = np.zeros(sizes['p_tot'], dtype=np.complex128)

        # Ensure C-ready
        obs_c          = np.ascontiguousarray(obs_c,      dtype=np.float64)
        obs_var        = np.ascontiguousarray(obs_var,    dtype=np.float64)
        roots          = np.ascontiguousarray(roots,      dtype=np.complex128)
        V              = np.ascontiguousarray(V,          dtype=np.complex128)
        B              = np.ascontiguousarray(B,          dtype=np.complex128)
        state_mean     = np.ascontiguousarray(state_mean, dtype=np.complex128)

        if not store:
            if self.n_diffuse == 0:
                ll = _lib.composite_run_filter(
                    sizes['p_carma'], self.n_obs,
                    _ptr(state_mean.view(np.float64)),
                    _ptr(P.view(np.float64)),
                    _ptr(roots.view(np.float64)),
                    _ptr(V.view(np.float64)),
                    _ptr(B.view(np.float64)),
                    _ptr(obs_c), _ptr(self.dt_arr), _ptr(obs_var))
            else:
                ll = _lib.composite_run_filter_diffuse(
                    sizes['p_tot'], self.n_obs, self.n_diffuse,
                    _ptr(state_mean.view(np.float64)),
                    _ptr(P_star.view(np.float64)),
                    _ptr(P_inf.view(np.float64)),
                    _ptr(roots.view(np.float64)),
                    _ptr(V.view(np.float64)),
                    _ptr(B.view(np.float64)),
                    _ptr(obs_c), _ptr(self.dt_arr), _ptr(obs_var))
            
            return float(ll) if np.isfinite(ll) else -np.inf

        else:
            # Run store filter to get innovations, covariance matrices, ...
            v_hist = np.empty(self.n_obs, dtype=np.float64)
            # Ensure C-ready
            v_hist = np.ascontiguousarray(v_hist, dtype=np.float64)

            if self.n_diffuse == 0:
                p = sizes['p_carma']
                # NOTE: + 1 since we store x_{t|t} in next step
                state_hist = np.zeros((self.n_obs + 1, p), dtype=np.complex128)
                P_hist = np.empty((self.n_obs, p, p), dtype=np.complex128)
                P_hist[0,:,:] = V.copy()

                # Ensure C-ready
                state_hist = np.ascontiguousarray(state_hist, dtype=np.complex128)
                P_hist     = np.ascontiguousarray(P_hist,     dtype=np.complex128)

                ll = _lib.composite_run_filter_store(
                    p, self.n_obs,
                    _ptr(roots.view(np.float64)),
                    _ptr(V.view(np.float64)),
                    _ptr(B.view(np.float64)),
                    _ptr(obs_c), _ptr(self.dt_arr), _ptr(obs_var),
                    _ptr(v_hist.view(np.float64)), _ptr(state_hist.view(np.float64)),
                    _ptr(P_hist.view(np.float64)))

                # NOTE: We need to truncate the state hist to the first n_obs
                ll = float(ll) if np.isfinite(ll) else -np.inf
                return ll, v_hist, state_hist[:self.n_obs], P_hist, None, -1
            else:
                p_tot = sizes['p_tot']
                state_hist  = np.zeros((self.n_obs + 1, p_tot),    dtype=np.complex128)
                P_star_hist = np.zeros((self.n_obs, p_tot, p_tot), dtype=np.complex128)
                P_star_hist[0,:,:] = V.copy()
                P_inf_hist  = np.zeros((self.n_obs, p_tot, p_tot), dtype=np.complex128)
                P_inf_hist[0, np.arange(sizes['p_carma'], p_tot),
                              np.arange(sizes['p_carma'], p_tot)] = 1.0
                # Store last index of diffuse phase
                d_idx_out = np.zeros(1, dtype=np.int32)
                d_idx_out = np.ascontiguousarray(d_idx_out)

                # Ensure C ready
                state_hist  = np.ascontiguousarray(state_hist,  dtype=np.complex128)
                P_star_hist = np.ascontiguousarray(P_star_hist, dtype=np.complex128)
                P_inf_hist  = np.ascontiguousarray(P_inf_hist,  dtype=np.complex128)
    
                ll = _lib.composite_run_filter_diffuse_store(
                    sizes['p_tot'], self.n_obs, self.n_diffuse,
                    _ptr(state_hist.view(np.float64)),
                    _ptr(P_star_hist.view(np.float64)),
                    _ptr(P_inf_hist.view(np.float64)),
                    _ptr(roots.view(np.float64)),
                    _ptr(V.view(np.float64)),
                    _ptr(B.view(np.float64)),
                    _ptr(obs_c), _ptr(self.dt_arr), _ptr(obs_var),
                    _ptr(v_hist), 
                    d_idx_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

                # Conversions
                ll = float(ll) if np.isfinite(ll) else -np.inf
                d_idx = int(d_idx_out[0])
                # NOTE: We need to truncate the state hist to the first n_obs
                return ll, v_hist, state_hist[:self.n_obs], P_star_hist, P_inf_hist, d_idx


# class PriorBackend(KalmanBackend):
#     def __init__(self, dt_arr, n_obs, n_tm):
#         self.dt_arr = np.ascontiguousarray(dt_arr, dtype=np.float64)
#         self.n_obs = n_obs
#         self.n_diffuse = n_tm

#     def loglike(self, roots, V, B, obs_c, obs_var, sizes, store=False):
#         # Constant value
#         return 1

#     def prepare_kalman_inputs(self, roots_c, V_c, B_c, 
#                               p_carma, M_tm=None):
        
#         return self.add_diffuse_part(roots_c, V_c, B_c, 
#                                         p_carma, M_tm=M_tm)