"""
sponge_profiles.py

Generate randomized sponge/IC temperature-salinity profiles for one ensemble
member, and write the MOM6 sponge files (state + damping).

Design mirrors bed_geometry.py:
  * The POPULATION is fixed: a joint T/S PCA of real GLORYS profiles, with
    the retained mode count and stability constraints set here as constants.
  * The per-member REALIZATION is controlled entirely by `seed`.
  * Returns plain-Python metadata (including the PCA mode coefficients, which
    are the low-dimensional generative parameters of the profile -- the
    natural emulator input features).

Only netCDF4 + numpy are required (no xarray).
"""

import json
import numpy as np
from netCDF4 import Dataset

# ---- source data: real profiles the synthetic ones are drawn from ----
GLORYS_T_FILE = ("/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/full_ensemble/glorys_southwest_loop_T_profiles.nc")
GLORYS_S_FILE = ("/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/full_ensemble/glorys_southwest_loop_S_profiles.nc")

# ---- ensemble design constants ----
N_MODES   = 15       # retained joint-PCA modes
FLOOR_T   = -1.7     # [degC] clamp: no water colder than the surface freezing pt
MAX_DRAWS = 10000    # rejection-sampling budget per member

# ---- model vertical grid: MUST match MOM_input ----
NK = 36              # number of layers (NK in MOM_input)

# ---- sponge geometry / strength ----
TNUDG_DAYS   = 0.1   # nudging timescale at full strength
SPONGE_WIDTH = 10.0  # [km] ramp width at the open (eastern) boundary

# ---- linear equation of state (TEOS-10 at SA=34.6, CT=-1 degC, p=200 dbar) ----
G_ACCEL, RHO0 = 9.81, 1027.0
ALPHA_T, BETA_S = 4.4e-5, 7.8e-4
THETA_REF, S_REF = -1.0, 34.6


def density(theta, S):
    """Linear equation of state in potential temperature and salinity (kg/m3)."""
    return RHO0 * (1.0 - ALPHA_T * (np.asarray(theta, float) - THETA_REF)
                   + BETA_S * (np.asarray(S, float) - S_REF))


def n_squared(theta, S, z):
    """Brunt-Vaisala frequency squared, N^2 = -(g/rho0) drho/dz, z positive up."""
    rho = density(theta, S)
    z = np.asarray(z, float)
    order = np.argsort(z)
    out = np.empty_like(rho)
    out[order] = -(G_ACCEL / RHO0) * np.gradient(rho[order], z[order])
    return out


def is_stable(theta, S, z, tol=1e-12):
    """True if density never decreases downward (N^2 >= 0 everywhere)."""
    n2 = n_squared(theta, S, z)
    return not np.any(np.isfinite(n2) & (n2 < -abs(tol)))


def _load_profiles(path):
    """Read a saved profile DataArray -> (n_profiles, n_z) array and z [m]."""
    with Dataset(path) as ds:
        zname = next((n for n in ('z', 'depth', 'lev') if n in ds.dimensions), None)
        if zname is None:
            raise ValueError(f"{path}: no z/depth/lev dimension found")
        name = next((n for n, v in ds.variables.items()
                     if v.ndim == 2 and zname in v.dimensions), None)
        if name is None:
            raise ValueError(f"{path}: no 2-D variable spanning '{zname}'")
        v = ds[name]
        arr = np.array(v[:], dtype=float)
        if v.dimensions[0] == zname:          # stored as (z, s) -> want (s, z)
            arr = arr.T
        z = np.array(ds[zname][:], dtype=float) if zname in ds.variables \
            else -np.arange(arr.shape[1], dtype=float)
    return arr, z


def generate_profiles(T, S, z, n_curves=1, n_modes=N_MODES, floor_T=FLOOR_T,
                      seed=None, max_draws=MAX_DRAWS):
    """Draw statically stable synthetic (T, S) profile pairs by joint PCA.

    T and S are stacked into one vector [T(z); S(z)] per profile, so a single
    SVD captures both fields and their correlation. Each draw resamples every
    retained mode's amplitude from that mode's own empirical distribution,
    rebuilds T and S, and keeps the pair only if statically stable.

    Returns (T_synth, S_synth, z, coeffs) -- coeffs is (n_curves, n_modes),
    the generative parameters of each accepted profile.
    """
    good = ~np.isnan(T).any(axis=0) & ~np.isnan(S).any(axis=0)
    T, S, z = T[:, good], S[:, good], z[good]
    keep = (T.std(axis=1) > 1e-3) | (S.std(axis=1) > 1e-3)
    T, S = T[keep], S[keep]
    if T.shape[0] < 2:
        raise ValueError(f"Not enough varying profiles ({T.shape[0]}).")

    nz = len(z)
    tmu, smu = T.mean(axis=0), S.mean(axis=0)
    tsd, ssd = T.std() or 1.0, S.std() or 1.0          # put T and S on one scale
    X = np.hstack([(T - tmu) / tsd, (S - smu) / ssd])  # (N, 2*nz) joint vector

    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    scores = U * sv
    k = min(n_modes, scores.shape[1])
    rng = np.random.default_rng(seed)

    T_out, S_out, C_out, draws = [], [], [], 0
    while len(T_out) < n_curves and draws < max_draws:
        draws += 1
        coeff = np.array([rng.choice(scores[:, j]) for j in range(k)])
        vec = coeff @ Vt[:k]
        t = tmu + vec[:nz] * tsd
        s = smu + vec[nz:] * ssd
        if floor_T is not None:
            t = np.maximum(t, floor_T)
        if is_stable(t, s, z):
            T_out.append(t); S_out.append(s); C_out.append(coeff)

    if len(T_out) < n_curves:
        raise RuntimeError(f"Only {len(T_out)}/{n_curves} stable profiles after "
                           f"{draws} draws; try fewer modes.")
    return (np.array(T_out), np.array(S_out), z, np.array(C_out), draws)


def write_sponge_files(Tz, Sz, z, state_path, damping_path, geom_setup, nk=NK):
    """Write the MOM6 sponge state + damping files on the model's grid.

    The 1-D profile is interpolated onto the model z-grid and broadcast across
    the domain; the damping field ramps to full strength over the last
    SPONGE_WIDTH km at the eastern boundary.
    """
    Lx, Ly, res = geom_setup['Lx'], geom_setup['Ly'], geom_setup['res']
    ni, nj = int(round(Lx / res)), int(round(Ly / res))
    lenlon, lenlat = Lx / 1.0e3, Ly / 1.0e3          # [km], as in MOM_input
    max_depth = -geom_setup['zbd']                    # 720 m for this config

    xh = (np.arange(ni) + 0.5) * lenlon / ni
    yh = (np.arange(nj) + 0.5) * lenlat / nj

    z_iface = -np.linspace(0.0, max_depth, nk + 1)
    z_mid   = 0.5 * (z_iface[:-1] + z_iface[1:])
    depth   = -z_mid

    # interpolate the source profile onto the model z grid (np.interp needs
    # increasing x, so sort by positive-down depth first)
    src_depth = -np.asarray(z, float)
    order = np.argsort(src_depth)
    Tz_model = np.interp(depth, src_depth[order], np.asarray(Tz, float)[order])
    Sz_model = np.interp(depth, src_depth[order], np.asarray(Sz, float)[order])

    x0, x1 = lenlon - SPONGE_WIDTH, lenlon
    ramp = np.clip((xh - x0) / (x1 - x0), 0.0, 1.0)
    ramp[xh < x0] = 0.0
    Idamp = np.tile(ramp / (TNUDG_DAYS * 86400.0), (nj, 1))

    Temp = np.broadcast_to(Tz_model[:, None, None], (nk, nj, ni)).copy()
    Salt = np.broadcast_to(Sz_model[:, None, None], (nk, nj, ni)).copy()
    eta  = np.broadcast_to(z_iface[:, None, None], (nk + 1, nj, ni)).copy()

    # ---- damping file ----
    with Dataset(damping_path, 'w', format='NETCDF4_CLASSIC') as ds:
        ds.createDimension('nx', ni); ds.createDimension('ny', nj)
        v = ds.createVariable('Idamp', 'f8', ('ny', 'nx')); v[:] = Idamp
        v.units = 's-1'; v.long_name = 'sponge inverse damping timescale'
        vx = ds.createVariable('x', 'f8', ('nx',)); vx[:] = xh; vx.units = 'km'
        vy = ds.createVariable('y', 'f8', ('ny',)); vy[:] = yh; vy.units = 'km'

    # ---- state file (also serves as the IC file via TS_FILE) ----
    with Dataset(state_path, 'w', format='NETCDF4_CLASSIC') as ds:
        ds.createDimension('nx', ni);  ds.createDimension('ny', nj)
        ds.createDimension('nz', nk);  ds.createDimension('nzi', nk + 1)
        v = ds.createVariable('eta', 'f8', ('nzi', 'ny', 'nx')); v[:] = eta
        v.units = 'm'; v.long_name = 'interface heights (negative downward)'
        v = ds.createVariable('Temp', 'f8', ('nz', 'ny', 'nx')); v[:] = Temp
        v.units = 'degC'; v.long_name = 'sponge target potential temperature'
        v = ds.createVariable('Salt', 'f8', ('nz', 'ny', 'nx')); v[:] = Salt
        v.units = 'ppt'; v.long_name = 'sponge target salinity'
        vx = ds.createVariable('x', 'f8', ('nx',)); vx[:] = xh; vx.units = 'km'
        vy = ds.createVariable('y', 'f8', ('ny',)); vy[:] = yh; vy.units = 'km'
        vz = ds.createVariable('z', 'f8', ('nz',)); vz[:] = z_mid; vz.units = 'm'

    return Tz_model, Sz_model, z_mid


def generate_random_sponge(state_path, damping_path, seed, geom_setup,
                           t_file=GLORYS_T_FILE, s_file=GLORYS_S_FILE, nk=NK):
    """Top-level: draw one member's profile and write both sponge files.

    Returns a plain-Python metadata dict (seed, PCA mode coefficients, and the
    profile on the model grid) suitable for json.dumps().
    """
    T_src, z_src = _load_profiles(t_file)
    S_src, _     = _load_profiles(s_file)

    T_syn, S_syn, z_used, coeffs, draws = generate_profiles(
        T_src, S_src, z_src, n_curves=1, seed=seed)

    Tz_model, Sz_model, z_mid = write_sponge_files(
        T_syn[0], S_syn[0], z_used, state_path, damping_path, geom_setup, nk)

    return {
        'seed': int(seed),
        'n_modes': int(coeffs.shape[1]),
        'mode_coefficients': [float(c) for c in coeffs[0]],
        'draws_to_accept': int(draws),
        'z_model': [float(v) for v in z_mid],
        'Temp_profile': [float(v) for v in Tz_model],
        'Salt_profile': [float(v) for v in Sz_model],
        'T_range': [float(Tz_model.min()), float(Tz_model.max())],
        'S_range': [float(Sz_model.min()), float(Sz_model.max())],
    }