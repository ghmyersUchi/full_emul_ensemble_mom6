"""
bed_geometry.py

Generate a randomized ISOMIP/MISOMIP-style bed geometry + ice-shelf netCDF file.

This is your original one-off script refactored into a function. Design choices:

  * All *ranges* (bump amplitudes, widths, mode coefficients, ...) live here as
    module-level constants. They define the POPULATION the ensemble samples
    from -- part of the fixed experimental design, not per-member data.
  * The per-member REALIZATION is controlled entirely by `seed`. One seed, one
    rng, drives both the Gaussian bumps and the analytic sin/exp modes (your
    original script used two hard-coded seeds, 1 and 5, which would have given
    every member the same bed).
  * The function returns the sampled parameters as a dict, and also stamps them
    into the netCDF global attributes, so every bed file is self-documenting.
"""

from netCDF4 import Dataset
import numpy as np
import json
import xarray as xr

BUMP_CFG = dict(
    n_bumps   = 3,
    x_range   = (400.e3, 700.e3),   # allowed bump-center x-range [m]
    y_range   = ( 15.e3,  65.e3),   # allowed bump-center y-range [m]
    amp_range = ( 80.0,   150.0),   # amplitude range [m]
    sigx_range= ( 20.e2,  25.e3),   # along-x width range [m]
    sigy_range= (  4.e3,  12.e3),   # along-y width range [m]
)

# Analytic bed modes: each entry is (a_range, w_range, c_range).
# w is in cycles (sin) / e-folds (exp) across the domain length.
MODE_CFG = {
    'sin_x': dict(a=(-55., 55.),  w=(0.2, 4.0), c_frac=(0., 1.)),
    'sin_y': dict(a=(-55., 55.), w=(0.2, 4.0), c_frac=(0., 1.)),
    'exp_x': dict(a=(-25., 25.),   w=(-5.0, 5.0), c_frac=(0., 1.)),
    'exp_y': dict(a=(-25., 25.),  w=(-5.0, 5.0), c_frac=(0., 1.)),
}
MODES_TO_USE = ['sin_x', 'sin_y', 'exp_x', 'exp_y']   # repeat a name for another draw


# Normalization of the total random perturbation (bumps + modes), applied
# before it is added to the deterministic MISMIP+ backbone:
#   demean  : subtract the domain mean, so the randomness can NEVER shift the
#             whole bed up or down -- it only reshapes it. (exp-type modes
#             with one-signed amplitudes otherwise add a systematic offset.)
#   max_abs : if |perturbation| exceeds this anywhere [m], rescale the whole
#             field down so its peak equals this. Features are preserved
#             exactly (uniform scaling); only overall amplitude is bounded.
# NOTE: do NOT shift the bed to be everywhere submarine. The MISMIP+ bed is
# a marine ice sheet where it matters (grounding line in the overdeepened
# trough); the inland/side-wall bed sits ~350 m above sea level BY DESIGN,
# and the ocean's vertical grid (MAXIMUM_DEPTH = -zbd = 720 m) requires the
# deepest bed to stay at zbd, which the existing clamp guarantees.
PERT_CFG = dict(
    demean=True,
    max_abs=150.0,      # [m]; set None to disable amplitude capping
)


def generate_random_bed(out_path, seed, geom_setup,
                        add_random_bumps=True, add_random_functions=True):
    """
    Write a randomized bed/ice-shelf geometry file to `out_path`.

    Parameters
    ----------
    out_path : str
        Where to write the netCDF file (e.g. RUNDIR/INPUT/<name expected by MOM_input>).
    seed : int
        Per-member seed. Same seed + same code => bit-identical bed.
    geom_setup : dict
        The geom_setup dict from ENSEMBLE_CONFIG (Lx, Ly, res, B0..B6, ...).

    Returns
    -------
    dict of the sampled random parameters (also written as nc global attrs).
    """
    Lx, Ly   = geom_setup['Lx'], geom_setup['Ly']
    y_extent = Ly                       # or Ly/2 for the symmetric half-domain
    res      = geom_setup['res']
    x_extent_shelf = geom_setup['x_extent_shelf']
    B0, B2, B4, B6 = (geom_setup[k] for k in ('B0', 'B2', 'B4', 'B6'))
    xtil, fc, dc, wc, zbd = (geom_setup[k] for k in ('xtil', 'fc', 'dc', 'wc', 'zbd'))
    rhoi, rhow = geom_setup['rhoi'], geom_setup['rhow']

    nnx = int(Lx / res + 1)
    nny = int(y_extent / res + 1)
    x2 = np.linspace(res/2, Lx - res/2, nnx - 1)
    y2 = np.linspace(res/2, y_extent - res/2, nny - 1)
    xc, yc = np.meshgrid(np.linspace(0, Lx, nnx), np.linspace(0, y_extent, nny))
    xh, yh = np.meshgrid(x2, y2)

    # ---- deterministic base bed ----
    xt = xh / xtil
    Bx = B0 + B2*xt**2 + B4*xt**4 + B6*xt**6

    rng = np.random.default_rng(seed)
    sampled = {'seed': int(seed), 'bumps': [], 'modes': []}

    # ---- accumulate ALL randomness in a separate perturbation field ----
    pert = np.zeros_like(xh)

    if add_random_bumps:
        c = BUMP_CFG
        for _ in range(c['n_bumps']):
            amp  = rng.uniform(*c['amp_range'])
            x0   = rng.uniform(*c['x_range'])
            y0   = rng.uniform(*c['y_range'])
            sigx = rng.uniform(*c['sigx_range'])
            sigy = rng.uniform(*c['sigy_range'])
            pert += amp * np.exp(-((xh - x0)**2)/(2.0*sigx**2)
                               - ((yh - y0)**2)/(2.0*sigy**2))
            sampled['bumps'].append(dict(amp=amp, x0=x0, y0=y0, sigx=sigx, sigy=sigy))

    # ---- random analytic modes ----
    if add_random_functions:
        fns = {
            'sin_x': lambda a, w, c: a*np.sin(2*np.pi*w*(xh - c)/Lx),
            'sin_y': lambda a, w, c: a*np.sin(2*np.pi*w*(yh - c)/Ly),
            'exp_x': lambda a, w, c: a*np.exp(w*(xh - c)/Lx),
            'exp_y': lambda a, w, c: a*np.exp(w*(yh - c)/Ly),
        }
        for name in MODES_TO_USE:
            s = MODE_CFG[name]
            L = Lx if name.endswith('_x') else Ly
            a = rng.uniform(*s['a'])
            w = rng.uniform(*s['w'])
            c = rng.uniform(s['c_frac'][0]*L, s['c_frac'][1]*L)
            pert += fns[name](a, w, c)
            sampled['modes'].append(dict(name=name, a=a, w=w, c=c))

    # ---- normalize the perturbation: no net shift, bounded amplitude ----
    pert_mean = float(pert.mean())
    if PERT_CFG['demean']:
        pert = pert - pert_mean
    pert_scale = 1.0
    max_abs = PERT_CFG['max_abs']
    peak = float(np.abs(pert).max())
    if max_abs is not None and peak > max_abs:
        pert_scale = max_abs / peak
        pert = pert * pert_scale
    sampled['perturbation'] = dict(mean_removed=pert_mean,
                                   scale_applied=pert_scale,
                                   final_min=float(pert.min()),
                                   final_max=float(pert.max()))
    Bx = Bx + pert

    # ---- cross-channel walls, clamp, sign convention ----
    By = (dc / (1 + np.exp(-2*(yh - Ly/2 - wc)/fc))
          + dc / (1 + np.exp( 2*(yh - Ly/2 + wc)/fc)))
    depth = Bx + By
    depth[depth < zbd] = zbd
    depth = -depth

    # GUARDRAIL: the ocean's vertical grid has MAXIMUM_DEPTH = -zbd (720 m for
    # this config). Any bed deeper than that gets silently clamped by MOM6's
    # ocean initialization while the ice model still sees the full depth --
    # an inconsistency that destabilizes the coupled run. Fail loudly instead.
    if depth.max() > -zbd + 1e-6:
        raise ValueError(
            f"bed depth max {depth.max():.1f} m exceeds -zbd = {-zbd:.1f} m "
            f"(the ocean MAXIMUM_DEPTH). Do not shift/deepen the bed beyond "
            f"the zbd clamp; the ocean vertical grid cannot represent it.")

    # ---- cell-centered ice-shelf fields ----
    h_mask = np.where(xh < x_extent_shelf, 1.0, 0.0)
    h_shelf = h_mask * 100.0
    shelf_area = np.full_like(xh, res * res)
    smb = np.full_like(xh, 0.3/(365.*86400.)*rhoi)
    ground_frac = np.where(h_shelf*rhoi/rhow > depth, 1.0, 0.0)

    # ---- corner fields ----
    ufacemask = np.zeros_like(xc) - 2.0
    vfacemask = np.zeros_like(xc) - 2.0
    ufacemask[:, 0] = 3
    vfacemask[0, :] = 5
    vfacemask[nny-1, :] = 5
    zeros_c = np.zeros_like(xc)

    # ---- write ----
    with Dataset(out_path, mode='w', format='NETCDF4_CLASSIC') as ds:
        ds.createDimension('nx',  nnx - 1); ds.createDimension('ny',  nny - 1)
        ds.createDimension('nxp', nnx);     ds.createDimension('nyp', nny)

        def cvar(name, data, dims=('ny', 'nx')):
            v = ds.createVariable(name, 'f4', dims)
            v[:, :] = data

        cvar('depth', depth);           cvar('h_mask', h_mask)
        cvar('h_shelf', h_shelf);       cvar('shelf_area', shelf_area)
        cvar('smb', smb);               cvar('shelf_mass', h_shelf * rhoi)
        cvar('ground_frac', ground_frac)
        cvar('ufacemask', ufacemask, ('nyp', 'nxp'))
        cvar('vfacemask', vfacemask, ('nyp', 'nxp'))
        cvar('ubdry_val', zeros_c,   ('nyp', 'nxp'))
        cvar('vbdry_val', zeros_c,   ('nyp', 'nxp'))
        cvar('u_shelf',   zeros_c,   ('nyp', 'nxp'))
        cvar('v_shelf',   zeros_c,   ('nyp', 'nxp'))

        # provenance: the file records exactly how it was made
        # (stored as a string: seeds may exceed netCDF's 64-bit attribute limit)
        ds.bed_seed = str(seed)
        ds.bed_random_params = json.dumps(sampled)

    return sampled, depth

def smooth_window(coord, lo, hi, edge):
    # ~1 inside [lo, hi], ~0 outside, tanh taper of width `edge`
    return 0.5*(np.tanh((coord - lo)/edge) - np.tanh((coord - hi)/edge))

def generate_bed_modes(out_path, seed, geom_setup, mode_type = 'bumps'):
    """
    Write a randomized bed/ice-shelf geometry file to `out_path`.

    Parameters
    ----------
    out_path : str
        Where to write the netCDF file (e.g. RUNDIR/INPUT/<name expected by MOM_input>).
    seed : int
        Per-member seed. Same seed + same code => bit-identical bed.
    geom_setup : dict
        The geom_setup dict from ENSEMBLE_CONFIG (Lx, Ly, res, B0..B6, ...).

    Returns
    -------
    dict of the sampled random parameters (also written as nc global attrs).
    """
    Lx, Ly   = geom_setup['Lx'], geom_setup['Ly']
    y_extent = Ly                       # or Ly/2 for the symmetric half-domain
    res      = geom_setup['res']
    x_extent_shelf = geom_setup['x_extent_shelf']
    B0, B2, B4, B6 = (geom_setup[k] for k in ('B0', 'B2', 'B4', 'B6'))
    xtil, fc, dc, wc, zbd = (geom_setup[k] for k in ('xtil', 'fc', 'dc', 'wc', 'zbd'))
    rhoi, rhow = geom_setup['rhoi'], geom_setup['rhow']

    nnx = int(Lx / res + 1)
    nny = int(y_extent / res + 1)
    x2 = np.linspace(res/2, Lx - res/2, nnx - 1)
    y2 = np.linspace(res/2, y_extent - res/2, nny - 1)
    xc, yc = np.meshgrid(np.linspace(0, Lx, nnx), np.linspace(0, y_extent, nny))
    xh, yh = np.meshgrid(x2, y2)

    # ---- deterministic base bed ----
    xt = xh / xtil
    Bx = B0 + B2*xt**2 + B4*xt**4 + B6*xt**6

    rng = np.random.default_rng(seed)
    sampled = {'seed': int(seed), 'bumps': [], 'modes': []}

    # ---- accumulate ALL randomness in a separate perturbation field ----
    pert = np.zeros_like(xh)

    fns = {
            'sin_x': lambda a, w, c: a*np.sin(2*np.pi*w*(xh - c)/Lx),
            'sin_y': lambda a, w, c: a*np.sin(2*np.pi*w*(yh - c)/Ly),
            'exp_x': lambda a, w, c: a*np.exp(w*(xh - c)/Lx),
            'exp_y': lambda a, w, c: a*np.exp(w*(yh - c)/Ly),
        }   

    if mode_type == 'bumps':
        c = dict(
                n_bumps   = 12,
                x_range   = (300.e3, 600.e3),   # allowed bump-center x-range [m]
                y_range   = ( 20.e3,  60.e3),   # allowed bump-center y-range [m]
                amp_range = ( 80.0,   650.0),   # amplitude range [m]
                sigx_range= ( 10.e2,  50.e3),   # along-x width range [m]
                sigy_range= (  10.e2,  50.e3),   # along-y width range [m]
            )
        for _ in range(c['n_bumps']):
            amp  = rng.uniform(*c['amp_range'])
            x0   = rng.uniform(*c['x_range'])
            y0   = rng.uniform(*c['y_range'])
            print('Location: ', x0/1000, 'km', y0/1000, 'km')
            sigx = rng.uniform(*c['sigx_range'])
            sigy = rng.uniform(*c['sigy_range'])
            pert += amp * np.exp(-((xh - x0)**2)/(2.0*sigx**2)
                               - ((yh - y0)**2)/(2.0*sigy**2))
            sampled['bumps'].append(dict(amp=amp, x0=x0, y0=y0, sigx=sigx, sigy=sigy))
    elif mode_type in fns:
        # High-frequency mode
        # w = 10

        # Middle-frequency mode
        w = 5

        # Low-frequency mode
        # w = 0.5

        a = 100.0
        # c = -1*np.pi / 2
        # c = Ly / (4*w)
        c = 0
        edge_x, edge_y = 100.e3, 10.e3    # taper widths [m]
        x_lo, x_hi = 100.e3, 750.e3
        y_lo, y_hi = 10.e3, 70.e3
        mask = (smooth_window(xh, x_lo, x_hi, edge_x)
            * smooth_window(yh, y_lo, y_hi, edge_y))

        pert_to_add = mask*fns[mode_type](a, w, c)   # now a float in [0, 1]

        pert += pert_to_add
        sampled['modes'].append(dict(name=mode_type, a=a, w=w, c=c))

    elif mode_type == 'mixed':
        for name in MODES_TO_USE:
            s = MODE_CFG[name]
            L = Lx if name.endswith('_x') else Ly
            a = rng.uniform(*s['a'])
            w = rng.uniform(*s['w'])
            c = rng.uniform(s['c_frac'][0]*L, s['c_frac'][1]*L)
            pert += fns[name](a, w, c)
            sampled['modes'].append(dict(name=name, a=a, w=w, c=c))
    elif mode_type == 'mixed_sin':
        # High-frequency mode
        # w = 10

        # Middle-frequency mode
        w = 5

        # Low-frequency mode
        # w = 0.5

        a = 100.0
        # c = -1*np.pi / 2
        c_y = Ly / (4*w)
        c_x = 0
        edge_x, edge_y = 100.e3, 10.e3    # taper widths [m]
        x_lo, x_hi = 100.e3, 750.e3
        y_lo, y_hi = 10.e3, 70.e3
        mask = (smooth_window(xh, x_lo, x_hi, edge_x) * smooth_window(yh, y_lo, y_hi, edge_y))

        pert_to_add = mask*(fns['sin_x'](a, w, c_x) + fns['sin_y'](a, w, c_y))
        pert += pert_to_add

        sampled['modes'].append(dict(name='mixed_sin', a=a, w=w, c=c_x))
    elif mode_type == 'rotated_sin':
        # High-frequency mode
        # w = 12

        # Middle-frequency mode
        w = 10

        # Low-frequency mode
        # w = 0.5

        a = 200.0
        c = -1*np.pi / 2
        theta = np.deg2rad(60.0)      # rotation angle; change as desired

        # rotated coordinate, same units as xh so the /Lx scaling still applies
        x_rot = xh*np.cos(theta) + yh*np.sin(theta)

        edge_x, edge_y = 30.e2, 20.e2    # taper widths [m]
        x_lo, x_hi = 100.e3, 750.e3
        y_lo, y_hi = 10.e3, 70.e3
        mask = (smooth_window(xh, x_lo, x_hi, edge_x)
            * smooth_window(yh, y_lo, y_hi, edge_y))

        pert_to_add = mask*a*np.sin(2*np.pi*w*(x_rot - c)/Lx)   # now a float in [0, 1]

        pert += pert_to_add

        sampled['modes'].append(
            dict(name=mode_type, a=a, w=w, c=c, theta=theta))
    else:
        print('Mode name not in available list.')
        quit()
    
    # ---- normalize the perturbation: no net shift, bounded amplitude ----
    pert_mean = float(pert.mean())
    if PERT_CFG['demean']:
        pert = pert - pert_mean
    pert_scale = 1.0
    max_abs = PERT_CFG['max_abs']
    peak = float(np.abs(pert).max())
    if max_abs is not None and peak > max_abs:
        pert_scale = max_abs / peak
        pert = pert * pert_scale
    sampled['perturbation'] = dict(mean_removed=pert_mean,
                                   scale_applied=pert_scale,
                                   final_min=float(pert.min()),
                                   final_max=float(pert.max()))
    Bx = Bx + pert

    # ---- cross-channel walls, clamp, sign convention ----
    By = (dc / (1 + np.exp(-2*(yh - Ly/2 - wc)/fc))
          + dc / (1 + np.exp( 2*(yh - Ly/2 + wc)/fc)))
    depth = Bx + By
    depth[depth < zbd] = zbd
    depth = -depth

    # GUARDRAIL: the ocean's vertical grid has MAXIMUM_DEPTH = -zbd (720 m for
    # this config). Any bed deeper than that gets silently clamped by MOM6's
    # ocean initialization while the ice model still sees the full depth --
    # an inconsistency that destabilizes the coupled run.
    if depth.max() > -zbd + 1e-6:
        raise ValueError(
            f"bed depth max {depth.max():.1f} m exceeds -zbd = {-zbd:.1f} m "
            f"(the ocean MAXIMUM_DEPTH). Do not shift/deepen the bed beyond "
            f"the zbd clamp; the ocean vertical grid cannot represent it.")

    # ---- cell-centered ice-shelf fields ----
    h_mask = np.where(xh < x_extent_shelf, 1.0, 0.0)
    h_shelf = h_mask * 100.0
    shelf_area = np.full_like(xh, res * res)
    smb = np.full_like(xh, 0.3/(365.*86400.)*rhoi)
    ground_frac = np.where(h_shelf*rhoi/rhow > depth, 1.0, 0.0)

    # ---- corner fields ----
    ufacemask = np.zeros_like(xc) - 2.0
    vfacemask = np.zeros_like(xc) - 2.0
    ufacemask[:, 0] = 3
    vfacemask[0, :] = 5
    vfacemask[nny-1, :] = 5
    zeros_c = np.zeros_like(xc)

    # ---- write ----
    with Dataset(out_path, mode='w', format='NETCDF4_CLASSIC') as ds:
        ds.createDimension('nx',  nnx - 1); ds.createDimension('ny',  nny - 1)
        ds.createDimension('nxp', nnx);     ds.createDimension('nyp', nny)

        def cvar(name, data, dims=('ny', 'nx')):
            v = ds.createVariable(name, 'f4', dims)
            v[:, :] = data

        cvar('depth', depth);           cvar('h_mask', h_mask)
        cvar('h_shelf', h_shelf);       cvar('shelf_area', shelf_area)
        cvar('smb', smb);               cvar('shelf_mass', h_shelf * rhoi)
        cvar('ground_frac', ground_frac)
        cvar('ufacemask', ufacemask, ('nyp', 'nxp'))
        cvar('vfacemask', vfacemask, ('nyp', 'nxp'))
        cvar('ubdry_val', zeros_c,   ('nyp', 'nxp'))
        cvar('vbdry_val', zeros_c,   ('nyp', 'nxp'))
        cvar('u_shelf',   zeros_c,   ('nyp', 'nxp'))
        cvar('v_shelf',   zeros_c,   ('nyp', 'nxp'))

        # provenance: the file records exactly how it was made
        # (stored as a string: seeds may exceed netCDF's 64-bit attribute limit)
        ds.bed_seed = str(seed)
        ds.bed_random_params = json.dumps(sampled)

    return sampled, depth


def _xy_names(da):
    """Return (xdim, ydim) names for a 2-D field."""
    xdim = [d for d in da.dims if d.lower().startswith(("x", "lon", 'nx'))]
    ydim = [d for d in da.dims if d.lower().startswith(("y", "lat", 'ny'))]
    return xdim[0], ydim[0]


def _coord_vals(da, dim):
    """Coordinate values for a dim, or an index range if none stored."""
    return da[dim].values if dim in da.coords else np.arange(da.sizes[dim])
 


def _plot_bed(ax, bed_file, geom_setup, bed_var=None, dz=500):
    """Bed geometry panel in the style of the ISOMIP+ Ocean1 geometry figure."""
    dsb = xr.open_mfdataset(bed_file)
    if bed_var is None:                        # auto-detect the variable name
        for cand in ("bed elevation", "bed_elevation", "bedElevation", "bed",
                     "bedrock", "bathymetry", "topo", "depth"):
            if cand in dsb:
                bed_var = cand
                break
        else:
            bed_var = list(dsb.data_vars)[0]
    bed = dsb[bed_var]
    xdim, ydim = _xy_names(bed)
    extra = [d for d in bed.dims if d not in (xdim, ydim)]   # e.g. Time
    if extra:
        bed = bed.isel({d: 0 for d in extra})
    xb, yb = _coord_vals(bed, xdim), _coord_vals(bed, ydim)
    z = bed.values
    z = -1*z
 
    # filled: deep = dark blue, shallow = white  (Blues_r: low value -> dark)
    lo = np.floor(np.nanmin(z) / 100) * 100
    hi = np.ceil(np.nanmax(z) / 100) * 100
    if xdim == 'nx':
        sc = geom_setup['res'] / 1e3
        ax.contourf(xb*sc, yb*sc, z, levels=np.arange(lo, hi + 1, 50),
                    cmap="Blues_r", extend="both")
        cs = ax.contour(xb*sc, yb*sc, z, levels=np.arange(lo, hi + 1, dz),
                        colors="k", linewidths=0.7)
        ax.clabel(cs, fmt="%d m", fontsize=6)
    else:
        ax.contourf(xb, yb, z, levels=np.arange(lo, hi + 1, 50),
                    cmap="Blues_r", extend="both")
        cs = ax.contour(xb, yb, z, levels=np.arange(lo, hi + 1, dz),
                        colors="k", linewidths=0.7)
        ax.clabel(cs, fmt="%d m", fontsize=6)
    # deepest point marker + label, like the "-644 m" dot
    j, i = np.unravel_index(np.nanargmin(z), z.shape)
    ax.plot(xb[i], yb[j], "ko", ms=5)
    ax.annotate(f"{np.nanmin(z):.0f} m", (xb[i], yb[j]),
                textcoords="offset points", xytext=(6, -2), fontsize=7)
 
    # boundary-condition labels (fixed features of the Ocean1 setup)
    ax.text(0.03, 0.5, "No slip", transform=ax.transAxes, rotation=90,
            va="center", ha="left", fontsize=7)
    ax.text(0.55, 0.93, "Free slip", transform=ax.transAxes,
            va="top", ha="center", fontsize=7)
    ax.text(0.55, 0.07, "Free slip", transform=ax.transAxes,
            va="bottom", ha="center", fontsize=7)
 
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
 

 

if __name__ == '__main__':
    from ENSEMBLE_CONFIG import geom_setup
    import matplotlib.pyplot as plt
    # sampled, depth = generate_random_bed(out_path='/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/ensemble_test/sample_test_bed.nc', seed=250608168389120204375554401236082047888, geom_setup=geom_setup,
    #                     add_random_bumps=True, add_random_functions=True)

    # out_file_path = '/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/bed_modes_project/bed_files/rotated_sin_med_freq_60.nc'
    # seed = 8675309
    # sampled, depth = generate_bed_modes(out_file_path, seed, geom_setup, mode_type = 'rotated_sin')

    #----- quick look: heatmap of the bed depth in the (x,y) plane -----
    # ny, nx = depth.shape
    # print('_________________________checking that the depth fix worked____________________')
    # print(np.min(depth))
    # print(np.max(depth))

    # x2 = np.linspace(0, geom_setup['Lx'], nx)
    # y2 = np.linspace(0, geom_setup['Ly'], ny)
    # plt.figure(figsize=(11,2.8))
    # plt.pcolormesh(x2/1.e3, y2/1.e3, depth, cmap='viridis')
    # plt.colorbar(label='bed depth (m)')
    # plt.xlabel('x (km)'); plt.ylabel('y (km)')
    # plt.title('MISMIP+ bed depth')
    # plt.tight_layout()
    # plt.savefig('/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/bed_modes_project/med_freq_sin_x.png', dpi=150)

    fig, axs = plt.subplots()

    # _plot_bed(axs, out_file_path, geom_setup, bed_var=None, dz=200)
    # plt.savefig('/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/bed_modes_project/plots/rotated_sin_med_freq_60.png', dpi=200)

    _plot_bed(axs, '/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/bed_modes_project/bed_files/mixed_sin_high_freq.nc', geom_setup, bed_var=None, dz=200)
    plt.savefig('/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/bed_modes_project/plots/mixed_sin_high_freq.png', dpi=200)

    # test_thread_bed = '/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/IceOcean1r/INPUT/MISOMIP_IS.nc'
    # _plot_bed(axs, test_thread_bed, geom_setup, bed_var=None, dz=500)
    # plt.savefig('/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/bed_modes_project/orig_bed.png', dpi=200)

    plt.show()

        
