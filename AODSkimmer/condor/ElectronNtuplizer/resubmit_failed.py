#!/usr/bin/env python3
"""
Check output ntuples on EOS for a failed/missing tree and resubmit those jobs.

Usage:
    python3 resubmit_failed.py <key> [<key> ...] [--dry-run] [-j N] [--no-cache]       # background
    python3 resubmit_failed.py --signal [<key> ...] [--dry-run] [-j N] [--no-cache]    # signal

    <key> is a top-level directory to check (EOS_BASE/<key>/<subsample>/*.root):
      background: a group, e.g. Multiboson (required)
      signal (--signal): a mass point, e.g. M1-0p5_dM-0p05_mZD-1p5 (subsamples are ctau-N);
                         with no key, the whole signal grid is checked

Must be run from the ElectronNtuplizer condor directory (where ElectronNtuplizer_config.jdl lives).

Files are checked in parallel (-j workers). Files that pass are recorded in a cache file
(ok_cache/<category>_<VERS>_<YEAR>.txt) and skipped on later runs; use --no-cache to recheck
everything (e.g. after regenerating outputs under the same VERS).
"""

import os
import sys
import subprocess
import argparse
from functools import partial
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

try:
    import uproot
except ImportError:
    sys.exit("uproot not found — run inside a CMSSW environment or pip install uproot")

VERS     = 'Nov2026noIDdR'
YEAR     = '2024'
NTHREADS = 4
IS_DATA  = 'False'
CMSSW    = os.environ['CMSSW_VERSION']
ENV_TAR  = f'ntuplizer_{CMSSW}_acrobert.tar.gz'

XRD      = 'root://cmseos.fnal.gov/'
EOS_NTUPLES   = '/store/group/lpcmetx/iDMe/Samples/Ntuples'
TREE          = 'ntuples/outT'
REQUIRED_BRANCH = 'PFJet_pt'
REQUIRED_SLIM_BRANCH = 'PFJetPtLeading'   # slim tree (background only) has no PFJet_pt collection
SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'split_fileLists')
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ok_cache')
NWORKERS_DEFAULT = 8

def xrdfs_ls(path):
    r = subprocess.run(['xrdfs', 'root://cmseos.fnal.gov/', 'ls', path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return []
    return [l.strip() for l in r.stdout.strip().splitlines() if l.strip()]


def tree_entries(xrd_url, required_branch, allow_empty=False):
    """Number of entries in TREE, or None if the file is unreadable, the tree is missing,
    it lacks required_branch, or it is empty (unless allow_empty, then 0 is returned)."""
    try:
        with uproot.open(xrd_url) as f:
            if TREE not in f:
                return None
            t = f[TREE]
            if required_branch not in t.keys():
                return None
            if t.num_entries == 0 and not allow_empty:
                return None
            return t.num_entries
    except Exception:
        return None


def slim_path(fpath, eos_base, eos_base_slim):
    """EOS path of the slim file paired with main output fpath (mirrors exec_ElectronNtuplizer.sh)."""
    rel_dir = os.path.relpath(os.path.dirname(fpath), eos_base)          # <group>/<subsample>
    slim_name = os.path.basename(fpath).removesuffix('.root') + '_slim.root'
    return f'{eos_base_slim}/{rel_dir}/{slim_name}'


def eos_bases(is_sig):
    """Return (EOS_BASE, EOS_BASE_SLIM). Signal jobs write no slim file, so its slim base is None
    (mirrors submit_ElectronNtuplizer_condor.sh)."""
    category = 'signal' if is_sig else 'background'
    base = f'{EOS_NTUPLES}/{category}_{VERS}/{YEAR}'
    base_slim = None if is_sig else f'{EOS_NTUPLES}/{category}_{VERS}_slim/{YEAR}'
    return base, base_slim


def collect_output_files(eos_base, key, pool):
    """Return list of full EOS paths for every .root file under <eos_base>/<key>
    (subsample directories are listed in parallel)."""
    subsample_dirs = xrdfs_ls(f'{eos_base}/{key}')
    listings = pool.map(xrdfs_ls, subsample_dirs)
    return [f for lst in listings for f in lst if f.endswith('.root')]


def check_file(fpath, eos_base, eos_base_slim):
    """Return a list of failure reasons for output file fpath (empty if it is good)."""
    # background: the main tree only holds events passing the ElectronSkimmer preselection
    # (MET/HLT + MET filters), so it can legitimately be empty (e.g. low-HT QCD); signal is
    # exempt from the preselection and must never be empty
    n_main = tree_entries(XRD + fpath, REQUIRED_BRANCH, allow_empty=eos_base_slim is not None)
    reasons = []
    if n_main is None:
        reasons.append('main')
    if eos_base_slim is not None:
        # background: the slim tree is filled for every event (superset of the main
        # tree), so it must exist, be readable, and have at least as many entries
        n_slim = tree_entries(XRD + slim_path(fpath, eos_base, eos_base_slim),
                              REQUIRED_SLIM_BRANCH)
        if n_slim is None:
            reasons.append('slim')
        elif n_main is not None and n_slim < n_main:
            reasons.append(f'slim<main ({n_slim}<{n_main})')
    return reasons


def cache_file(is_sig):
    category = 'signal' if is_sig else 'background'
    return os.path.join(CACHE_DIR, f'{category}_{VERS}_{YEAR}.txt')


def load_cache(path):
    """Set of EOS paths previously found good."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {l.strip() for l in f if l.strip()}


def resubmit(sublist_name, is_sig, out_path, out_path_slim, dry_run):
    split_file = os.path.join(SPLIT_DIR, sublist_name + '.txt')
    if not os.path.exists(split_file):
        print(f"  [SKIP] split file list not found: {split_file}")
        return

    split_full = os.path.realpath(split_file)
    cmd = (
        f'condor_submit ElectronNtuplizer_config.jdl '
        f'-append "Arguments = {sublist_name} {YEAR} {NTHREADS} {IS_DATA} {is_sig} {out_path} {CMSSW} {ENV_TAR} {out_path_slim}" '
        f'-append "transfer_input_files = {split_full}" '
        f'-append "request_cpus = {NTHREADS}"'
    )
    if dry_run:
        print(f"  [DRY RUN] {cmd}")
    else:
        print(f"  Submitting {sublist_name}")
        os.system(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('keys', nargs='*',
                        help='Top-level key(s) to check: background group (e.g. Multiboson) or, '
                             'with --signal, mass point (e.g. M1-0p5_dM-0p05_mZD-1p5). '
                             'Required for background; with --signal, omit to check the whole grid')
    parser.add_argument('--signal', action='store_true',
                        help='Check signal ntuples (signal_<VERS>) instead of background')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print what would be submitted without actually submitting')
    parser.add_argument('-j', '--workers', type=int, default=NWORKERS_DEFAULT,
                        help=f'Number of parallel checks (default {NWORKERS_DEFAULT})')
    parser.add_argument('--no-cache', action='store_true',
                        help='Ignore the cache of known-good files and recheck everything '
                             '(good files are still written to the cache)')
    args = parser.parse_args()

    if not args.keys and not args.signal:
        parser.error('give at least one background key (only --signal defaults to the full grid)')

    is_sig = 'True' if args.signal else 'False'
    eos_base, eos_base_slim = eos_bases(args.signal)

    # must run from the directory containing the JDL
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    # xrdfs listings are subprocesses, so threads parallelize them fine; uproot opens over
    # xrootd serialize across threads (measured: 16 threads ~ 16x serial), so file checks
    # need separate processes
    pool = ThreadPoolExecutor(max(1, args.workers))
    proc_pool = ProcessPoolExecutor(max(1, args.workers))

    if args.keys:
        keys = args.keys
    else:
        keys = sorted(os.path.basename(p) for p in xrdfs_ls(eos_base))
        if not keys:
            sys.exit(f"No signal points found under {eos_base}")
        print(f"Checking full signal grid: {len(keys)} points under {eos_base}")

    cache_path = cache_file(args.signal)
    cached = load_cache(cache_path)                      # what's already in the cache file
    known_good = set() if args.no_cache else cached      # what we skip this run
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_out = open(cache_path, 'a')

    all_files = []
    failed = []
    summary = []   # (key, n_files, n_failed)
    for key in keys:
        print(f"\nScanning {eos_base}/{key} ...")
        key_files = collect_output_files(eos_base, key, pool)
        to_check = [f for f in key_files if f not in known_good]
        n_cached = len(key_files) - len(to_check)
        print(f"Found {len(key_files)} output files"
              + (f" ({n_cached} already known good, skipped)" if n_cached else ''))

        key_failed = []
        # map() yields in input order, so output streams as results arrive, in file order
        results = proc_pool.map(partial(check_file, eos_base=eos_base, eos_base_slim=eos_base_slim),
                                to_check)
        for fpath, reasons in zip(to_check, results):
            status = 'OK  ' if not reasons else 'FAIL'
            detail = f"  ({', '.join(reasons)})" if reasons else ''
            print(f"  [{status}] {os.path.basename(fpath)}{detail}")
            if reasons:
                key_failed.append(fpath)
            elif fpath not in cached:
                cache_out.write(fpath + '\n')
                cache_out.flush()        # per file, so an interrupted run keeps its progress
                cached.add(fpath)

        all_files += key_files
        failed += key_failed
        summary.append((key, len(key_files), len(key_failed)))

    cache_out.close()
    pool.shutdown()
    proc_pool.shutdown()

    if len(keys) > 1:
        width = max(len(k) for k in keys)
        print("\nSummary:")
        for key, n_files, n_failed in summary:
            note = '  (no output files)' if n_files == 0 else ''
            print(f"  {key:<{width}}  {n_failed:>4} / {n_files:<4} failed{note}")

    print(f"\n{len(failed)} / {len(all_files)} files failed")

    if not failed:
        print("Nothing to resubmit.")
        return

    print("\nResubmitting failed jobs:")
    for fpath in failed:
        fname = os.path.basename(fpath)                   # ntuples_..._flist_NN.root
        sublist_name = fname.removeprefix('ntuples_').removesuffix('.root')  # ..._flist_NN
        out_dir = os.path.dirname(fpath)                  # /store/.../<group>/<subsample>
        out_path = out_dir + '/'
        if eos_base_slim is None:
            out_path_slim = ''                            # signal: no slim output
        else:
            out_path_slim = os.path.dirname(slim_path(fpath, eos_base, eos_base_slim)) + '/'
        resubmit(sublist_name, is_sig, out_path, out_path_slim, args.dry_run)


if __name__ == '__main__':
    main()
