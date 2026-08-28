#!/usr/bin/env python3
"""
make_ice_init.py -- package the ice-only run's final state as the coupled
run's ice-shelf initialization file.

Strategy: copy the reference MISMIP_shelf_steady.nc as a TEMPLATE (so every
variable/dimension the coupled initialization expects is guaranteed to exist,
with sensible values for config-constant fields like AGlen_visc,
C_basal_friction, SMB, and the boundary masks), then overwrite the EVOLVED
state fields with the final values from the ice-only run's RESTART files.

Usage (as called from the slurm script):
    python3 make_ice_init.py \
        --restart-dir  $S1/RESTART \
        --template     $S2/INPUT/MISMIP_shelf_steady.nc \
        --out          $S2/INPUT/MISMIP_shelf_steady_ICE_ONLY_FINAL.nc

Exit is nonzero (with a listing of every variable found in RESTART/) if any
required field can't be located, so a variable-name mismatch on your MOM6
fork is a loud failure + a one-line fix to CANDIDATES below, never a silent
mis-initialization.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

# Fields to overwrite in the template, mapped to candidate names as they may
# appear in the ice-shelf restart files (first match wins). Verified against
# Shelf.res.nc from this MOM6 build: the primary names below all match.
CANDIDATES = {
    # --- evolved state (the point of the handoff) ---
    'h_shelf':     ['h_shelf'],
    'shelf_area':  ['shelf_area', 'area_shelf_h'],
    'shelf_mass':  ['shelf_mass', 'mass_shelf'],
    'u_shelf':     ['u_shelf'],
    'v_shelf':     ['v_shelf'],
    'ground_frac': ['ground_frac', 'float_frac'],
    'float_frac':  ['float_frac', 'ground_frac'],   # Shelf.res has only ground_frac
    'OD_av':       ['OD_av'],
    'h_mask':      ['h_mask', 'hmask'],
    # --- passthrough for self-consistency (identical values either way,
    #     EXCEPT 'bed elevation', which in stage 1 is the RANDOMIZED bed and
    #     must not remain the template's stale reference bed) ---
    'bed elevation':    ['bed elevation'],
    'u_bdry_val':       ['u_bdry_val'],
    'v_bdry_val':       ['v_bdry_val'],
    'u_face_mask_bdry': ['u_face_mask_bdry'],
    'v_face_mask_bdry': ['v_face_mask_bdry'],
    'h_bdry_val':       ['h_bdry_val'],
}

# Fields whose absence in RESTART/ is fatal (the coupled MOM_override reads
# these via ICE_THICKNESS/ICE_AREA/ICE_U_VEL/ICE_V_VEL/ICE_FLOAT_FRAC/
# SURFACE_PRESSURE varnames). The rest fall back to template values with a
# warning.
REQUIRED = {'h_shelf', 'shelf_area', 'u_shelf', 'v_shelf', 'ground_frac'}


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def index_restart_vars(restart_dir):
    """Map every variable name found in RESTART/*.nc -> (file, varname)."""
    index = {}
    files = sorted(Path(restart_dir).glob('*.nc'))
    if not files:
        sys.exit(f"ERROR: no .nc files in {restart_dir}")
    for f in files:
        with Dataset(f) as ds:
            for v in ds.variables:
                index.setdefault(v, (f, v))
    return index, files


def fetch(index, names):
    """Return array for the first candidate name present, else None."""
    for name in names:
        if name in index:
            f, v = index[name]
            with Dataset(f) as ds:
                data = np.array(ds[v][:])
            # restart fields can carry a degenerate leading Time dim
            while data.ndim > 2 and data.shape[0] == 1:
                data = data[0]
            return data, f, v
    return None, None, None


def conform(data, target_shape, name):
    """Match restart array shape to the template variable's shape.

    Handles the symmetric/non-symmetric corner-grid off-by-one: if the
    restart array is exactly one smaller in a trailing row/col than an
    (nyp, nxp) template field, edge-replicate to pad (with a warning).
    """
    if data.shape == target_shape:
        return data
    dy, dx = (target_shape[0] - data.shape[0], target_shape[1] - data.shape[1])
    if dy in (0, 1) and dx in (0, 1):
        log(f"  WARNING: padding {name} {data.shape} -> {target_shape} "
            f"by edge replication (non-symmetric restart corner field)")
        if dy:
            data = np.vstack([data, data[-1:, :]])
        if dx:
            data = np.hstack([data, data[:, -1:]])
        return data
    sys.exit(f"ERROR: {name} shape {data.shape} incompatible with template "
             f"shape {target_shape} -- grids differ between stages?")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--restart-dir', required=True)
    p.add_argument('--template', required=True,
                   help='reference MISMIP_shelf_steady.nc (defines format)')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    index, files = index_restart_vars(args.restart_dir)
    log(f"scanned {len(files)} restart file(s) in {args.restart_dir}")

    shutil.copyfile(args.template, args.out)

    updated, kept, missing_required = [], [], []
    with Dataset(args.out, 'a') as out:
        for tmpl_name, cands in CANDIDATES.items():
            if tmpl_name not in out.variables:
                log(f"  (template has no '{tmpl_name}'; skipping)")
                continue
            data, src_f, src_v = fetch(index, cands)
            if data is None:
                if tmpl_name in REQUIRED:
                    missing_required.append(tmpl_name)
                else:
                    kept.append(tmpl_name)
                    log(f"  WARNING: {tmpl_name} not found in RESTART/ "
                        f"(tried {cands}); keeping template values")
                continue
            data = conform(data, out[tmpl_name].shape, tmpl_name)
            out[tmpl_name][:] = data
            updated.append(tmpl_name)
            log(f"  {tmpl_name:12s} <- {src_v} from {Path(src_f).name}")

        out.setncattr('history',
                      f'evolved fields {updated} overwritten from ice-only '
                      f'restart in {args.restart_dir}; other fields inherited '
                      f'from template {Path(args.template).name}')

    if missing_required:
        log("ERROR: required field(s) not found in any RESTART file: "
            f"{missing_required}")
        log("Variables available in RESTART/:")
        for v, (f, _) in sorted(index.items()):
            log(f"    {v:24s} ({Path(f).name})")
        log("-> add the correct restart name to CANDIDATES in this script.")
        sys.exit(1)

    log(f"wrote {args.out}  (updated: {updated}; kept from template: {kept})")


if __name__ == '__main__':
    main()