#!/usr/bin/env python3
"""
prepare_member.py -- per-member setup for the 2-stage MOM6 ensemble.

Called once per stage by the slurm script. For array task N it:

  1. reads row N of ensemble_params.csv,
  2. writes the relevant columns into MOM_override in the given run directory
     (in-place edit if a "#override KEY = ..." line exists, else append),
  3. applies any extra --set KEY=VALUE overrides from the command line
     (used by the slurm script for per-stage things like DAYMAX),
  4. optionally rewrites input_filename in input.nml ('n' new run / 'r' restart),
  5. if BED_SEED is present and non-empty, generates that member's randomized
     bed geometry netCDF into INPUT/ (same seed => bit-identical file, so
     stage 1 and stage 2 are guaranteed to see the same bed),
  6. prints the member id (and nothing else) to stdout, so bash can do
         MEMBER=$(python3 prepare_member.py ...)
     All logging goes to stderr.

CSV contract:
  * Reserved columns (case-insensitive):
        MEMBER    -> names the output dir (optional)
        BED_SEED  -> integer seed for generate_random_bed (optional;
                     empty cell = keep the staged reference bed file)
  * Any other column is a MOM6 parameter, optionally stage-targeted by prefix:
        ISOMIP_T_BOT      -> applied in BOTH stages
        S1:DAYMAX         -> applied only when --stage 1
        S2:ISOMIP_T_BOT   -> applied only when --stage 2
    (Unprefixed columns keep the old single-stage behavior.)
  * Empty cell = leave that parameter at the reference value.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

RESERVED = {'member', 'bed_seed', 'sponge_seed'}   # compared case-insensitively
STAGE_PREFIXES = {'s1': 1, 's2': 2}

# Every MOM6 parameter that names the bed-geometry file. Whenever a random
# bed is generated, ALL of these are forced to point at it -- the reference
# MOM_override's contents must never be trusted for this (a stale filename
# here means the model runs ice from one bed over the bathymetry of another).
BED_FILE_PARAMS = ('TOPO_FILE', 'BED_TOPO_FILE', 'ICE_SHELF_BC_FILE',
                   'CALVING_MASK_FILE', 'ICE_SMB_FILE')


# Sponge/IC filenames written into INPUT/ when SPONGE_SEED is present.
SPONGE_STATE_NAME   = 'sponge_state.nc'
SPONGE_DAMPING_NAME = 'sponge_damping.nc'


# Parameters that switch the sponge AND the initial condition from the ISOMIP
# analytic linear profile to the generated files. NOTE: once these are set,
# ISOMIP_T_SUR / ISOMIP_S_SUR / ISOMIP_T_BOT / ISOMIP_S_BOT (and the
# ISOMIP_*_SPONGE values) are NEVER READ by MOM6.
SPONGE_PARAMS = (
    ('SPONGE',                              'True'),
    ('SPONGE_CONFIG',                       '"file"'),
    ('SPONGE_DAMPING_FILE',                 f'"{SPONGE_DAMPING_NAME}"'),
    ('SPONGE_STATE_FILE',                   f'"{SPONGE_STATE_NAME}"'),
    ('SPONGE_IDAMP_VAR',                    '"Idamp"'),
    ('SPONGE_ETA_VAR',                      '"eta"'),
    ('SPONGE_PTEMP_VAR',                    '"Temp"'),
    ('SPONGE_SALT_VAR',                     '"Salt"'),
    ('SPONGE_REMAPPING_USE_OM4_SUBCELLS',   'False'),
    ('SPONGE_REMAPPING_SCHEME',             '"PPM_H4"'),
    ('TS_CONFIG',                           '"file"'),
    ('TS_FILE',                             f'"{SPONGE_STATE_NAME}"'),
    ('TEMP_IC_VAR',                         '"Temp"'),
    ('SALT_IC_VAR',                         '"Salt"'),
)

# ISOMIP scalars that become inert once the sponge/IC come from files.
ISOMIP_TS_PARAMS = ('ISOMIP_T_SUR', 'ISOMIP_S_SUR', 'ISOMIP_T_BOT', 'ISOMIP_S_BOT',
                    'ISOMIP_T_SUR_SPONGE', 'ISOMIP_S_SUR_SPONGE',
                    'ISOMIP_T_BOT_SPONGE', 'ISOMIP_S_BOT_SPONGE')


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def read_member_row(csv_path, task_id):
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    if task_id >= len(rows):
        sys.exit(f"ERROR: no CSV data row for array task {task_id} "
                 f"(CSV has {len(rows)} members)")
    return {k.strip(): (v.strip() if v is not None else '')
            for k, v in rows[task_id].items() if k is not None and k.strip()}


def set_override(text, key, val):
    """Set '#override KEY = VAL' (exact-key match, edit in place or append)."""
    pat = re.compile(rf'^(\s*#override\s+{re.escape(key)}\s*=\s*).*$', re.M)
    if pat.search(text):
        return pat.sub(lambda m: m.group(1) + str(val), text)
    if text and not text.endswith('\n'):
        text += '\n'
    return text + f'#override {key} = {val}\n'


def split_stage_key(key):
    """'S1:DAYMAX' -> (1, 'DAYMAX'); 'DAYMAX' -> (None, 'DAYMAX')."""
    if ':' in key:
        pre, _, rest = key.partition(':')
        if pre.lower() in STAGE_PREFIXES:
            return STAGE_PREFIXES[pre.lower()], rest.strip()
    return None, key


def apply_overrides(rundir, row, stage, extra_sets):
    ov_path = Path(rundir) / 'MOM_override'
    text = ov_path.read_text() if ov_path.exists() else ''

    for key, val in row.items():
        if key.lower() in RESERVED:
            continue
        key_stage, param = split_stage_key(key)
        if key_stage is not None and key_stage != stage:
            log(f"  (skip {key}: targeted at stage {key_stage})")
            continue
        if val == '':
            log(f"  (skip {param}: empty cell -> keep reference value)")
            continue
        text = set_override(text, param, val)
        log(f"  set {param} = {val}")

    for kv in extra_sets:                       # from --set KEY=VALUE
        param, _, val = kv.partition('=')
        param, val = param.strip(), val.strip()
        if not param or val == '':
            sys.exit(f"ERROR: bad --set argument '{kv}' (expected KEY=VALUE)")
        text = set_override(text, param, val)
        log(f"  set {param} = {val}   (from --set)")

    ov_path.write_text(text)


def set_input_filename(rundir, mode):
    """Rewrite input_filename = '<mode>' in rundir/input.nml (mode: 'n' or 'r')."""
    nml = Path(rundir) / 'input.nml'
    text = nml.read_text()
    pat = re.compile(r"(input_filename\s*=\s*)'[nrNRF]'")
    if not pat.search(text):
        sys.exit(f"ERROR: could not find input_filename line in {nml}")
    nml.write_text(pat.sub(rf"\g<1>'{mode}'", text))
    log(f"  input.nml: input_filename = '{mode}'")


def maybe_generate_bed(rundir, row, bed_filename):
    seed_str = next((v for k, v in row.items() if k.lower() == 'bed_seed'), '')
    if seed_str == '':
        log("  (no BED_SEED -> keeping reference bed geometry)")
        return
    seed = int(seed_str)

    sys.path.append('/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/ensemble_test')
    from ENSEMBLE_CONFIG import geom_setup
    from bed_geometry import generate_random_bed

    out_nc = Path(rundir) / 'INPUT' / bed_filename
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    sampled, depth = generate_random_bed(str(out_nc), seed, geom_setup)
    (Path(rundir) / 'bed_params.json').write_text(json.dumps(sampled, indent=2))
    log(f"  generated bed geometry (seed={seed}) -> {out_nc}")

    # force every bed-referencing parameter at the generated file
    ov_path = Path(rundir) / 'MOM_override'
    text = ov_path.read_text() if ov_path.exists() else ''
    for param in BED_FILE_PARAMS:
        text = set_override(text, param, f'"{bed_filename}"')
        log(f"  set {param} = \"{bed_filename}\"   (bed redirection)")
    ov_path.write_text(text)


def maybe_generate_sponge(rundir, row, stage):
    """If SPONGE_SEED is present+non-empty, build this member's sponge/IC files.

    Stage 2 only: the ice-only run has no ocean, so no sponge.
    """
    seed_str = next((v for k, v in row.items() if k.lower() == 'sponge_seed'), '')
    if seed_str == '':
        log("  (no SPONGE_SEED -> keeping the reference sponge/IC configuration)")
        return
    if stage != 2:
        log("  (SPONGE_SEED ignored in stage 1: ice-only run has no ocean)")
        return
    seed = int(seed_str)

    # Loud warning: these CSV columns stop doing anything once TS_CONFIG="file"
    live = [k for k in row
            if k.split(':')[-1].strip().upper() in ISOMIP_TS_PARAMS
            and row[k] != '']
    if live:
        log(f"  WARNING: {', '.join(live)} set in the CSV but SPONGE_SEED is "
            f"also present. With TS_CONFIG/SPONGE_CONFIG = \"file\", MOM6 does "
            f"NOT read the ISOMIP analytic T/S values -- the sponge profile is "
            f"the ocean forcing. Remove these columns for sponge members.")

    sys.path.append('/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/full_ensemble')
    from ENSEMBLE_CONFIG import geom_setup
    from sponge_profiles import generate_random_sponge

    inp = Path(rundir) / 'INPUT'
    inp.mkdir(parents=True, exist_ok=True)
    meta = generate_random_sponge(str(inp / SPONGE_STATE_NAME),
                                  str(inp / SPONGE_DAMPING_NAME),
                                  seed, geom_setup)
    (Path(rundir) / 'sponge_params.json').write_text(json.dumps(meta, indent=2))
    log(f"  generated sponge profiles (seed={seed}) -> {inp/SPONGE_STATE_NAME}")
    log(f"    T range {meta['T_range'][0]:.3f}..{meta['T_range'][1]:.3f} degC, "
        f"S range {meta['S_range'][0]:.3f}..{meta['S_range'][1]:.3f} ppt")

    ov_path = Path(rundir) / 'MOM_override'
    text = ov_path.read_text() if ov_path.exists() else ''
    for param, val in SPONGE_PARAMS:
        text = set_override(text, param, val)
        log(f"  set {param} = {val}   (sponge redirection)")
    ov_path.write_text(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--task-id', type=int, required=True)
    p.add_argument('--rundir', required=True,
                   help='run directory for THIS stage (contains MOM_override, '
                        'input.nml, INPUT/)')
    p.add_argument('--stage', type=int, choices=(1, 2), required=True,
                   help='1 = ice-only spin-up, 2 = coupled ice-ocean')
    p.add_argument('--set', dest='extra_sets', action='append', default=[],
                   metavar='KEY=VALUE',
                   help='extra MOM_override settings (repeatable), e.g. '
                        '--set DAYMAX=127750')
    p.add_argument('--input-filename', choices=('n', 'r'), default=None,
                   help="rewrite input_filename in input.nml ('n' new, 'r' restart)")
    p.add_argument('--bed-filename', default='MISOMIP_IS_random_bed.nc')
    args = p.parse_args()

    row = read_member_row(args.csv, args.task_id)

    log(f"task {args.task_id}, stage {args.stage}, rundir {args.rundir}:")
    apply_overrides(args.rundir, row, args.stage, args.extra_sets)
    if args.input_filename:
        set_input_filename(args.rundir, args.input_filename)
    maybe_generate_bed(args.rundir, row, args.bed_filename)
    maybe_generate_sponge(args.rundir, row, args.stage)

    member = next((v for k, v in row.items() if k.lower() == 'member'), '')
    print(member if member != '' else args.task_id)   # ONLY stdout output


if __name__ == '__main__':
    main()