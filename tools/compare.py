#!/usr/bin/env python3
"""
Compare the CPU and GPU debug dumps written by dump::Write (shared/include/rcwa_dump.hpp).

File layout: int64 rows, int64 cols, then rows*cols complex<double>, column-major.
Files are paired by wavelength and name: cpu_w{i}_{name}.bin <-> gpu_w{i}_{name}.bin.
The CPU file is the reference.
Error metric (normwise): max|gpu - cpu| / max|cpu|, with the (m, n) of the worst entry.
A file present on one side only counts as a failure.
Eigenpairs and what inherits their basis (lambda2_l*, lambda_l*, W_l*, V_l*) are skipped: their order and scaling differ between
the builds, so tools/check_eig.py checks them instead.

Usage: python3 tools/compare.py [dump_dir] [--tol 1e-10]
Exit code 0 if every pair passes, 1 otherwise. Needs numpy.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

FILE_RE = re.compile(r"^(cpu|gpu)_w(\d+)_(.+)\.bin$")
SKIP_RE = re.compile(r"^(lambda2|lambda|W|V)_l\d+$")  # basis-dependent: checked by tools/check_eig.py


def read_dump(path):
    """Return the dump as a (rows, cols) complex128 array: a[m, n] is C(m, n)."""
    with open(path, "rb") as f:
        header = np.fromfile(f, dtype="<i8", count=2)  # two int64, little-endian (x86 on both sides)
        if header.size != 2:
            raise ValueError(f"{path}: truncated header")
        rows, cols = int(header[0]), int(header[1])
        data = np.fromfile(f, dtype="<c16", count=rows * cols)  # complex<double> = two little-endian doubles
        if data.size != rows * cols:
            raise ValueError(f"{path}: expected {rows * cols} values, found {data.size}")
        if f.read(1):
            raise ValueError(f"{path}: extra bytes after the data")
    return data.reshape((rows, cols), order="F")  # the file is column-major


def compare(cpu, gpu):
    """Return (err, max_ref, (m, n)) for two arrays of the same shape."""
    diff = np.abs(gpu - cpu)
    max_ref = float(np.abs(cpu).max())
    max_diff = float(diff.max())
    m, n = np.unravel_index(diff.argmax(), diff.shape)  # first worst entry, as (row, column)
    err = max_diff / max_ref if max_ref > 0.0 else max_diff  # all-zero reference: absolute error
    return err, max_ref, (int(m), int(n))


def natural_key(text):
    """Sort key that compares digit runs as integers, e.g. erc_l2 comes before erc_l10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def main():
    parser = argparse.ArgumentParser(description="Compare CPU and GPU debug dumps.")
    parser.add_argument("dump_dir", nargs="?", default="dump", help="folder with cpu_* and gpu_* files (default: dump)")
    parser.add_argument("--tol", type=float, default=1e-10, help="pass threshold on the normwise error (default: 1e-10)")
    args = parser.parse_args()

    # (wavelength, name) -> {"cpu": path, "gpu": path}
    pairs = {}
    for path in Path(args.dump_dir).glob("*.bin"):
        match = FILE_RE.match(path.name)
        if match:
            tag, w, name = match.group(1), int(match.group(2)), match.group(3)
            pairs.setdefault((w, name), {})[tag] = path
    if not pairs:
        print(f"no cpu_*/gpu_* dumps in {args.dump_dir}")
        return 1

    num_pass = 0
    num_fail = 0
    num_skip = 0
    current_w = None
    for (w, name) in sorted(pairs, key=lambda key: (key[0], natural_key(key[1]))):
        if w != current_w:
            current_w = w
            print(f"\nwavelength {w}")
            print(f"  {'name':<10} {'shape':>11} {'max|cpu|':>10} {'error':>10}  {'worst (m,n)':<12} result")
        if SKIP_RE.match(name):
            print(f"  {name:<10} {'':>11} {'':>10} {'':>10}  {'':<12} SKIP (basis-dependent: tools/check_eig.py)")
            num_skip += 1
            continue
        files = pairs[(w, name)]
        if len(files) != 2:
            missing = "gpu" if "gpu" not in files else "cpu"
            print(f"  {name:<10} {'':>11} {'':>10} {'':>10}  {'':<12} MISSING {missing}")
            num_fail += 1
            continue
        cpu = read_dump(files["cpu"])
        gpu = read_dump(files["gpu"])
        shape = f"{cpu.shape[0]}x{cpu.shape[1]}"
        if cpu.shape != gpu.shape:
            print(f"  {name:<10} {shape:>11} {'':>10} {'':>10}  {'':<12} FAIL shape (gpu {gpu.shape[0]}x{gpu.shape[1]})")
            num_fail += 1
            continue
        err, max_ref, (m, n) = compare(cpu, gpu)
        ok = err <= args.tol
        print(f"  {name:<10} {shape:>11} {max_ref:>10.3e} {err:>10.3e}  {f'({m},{n})':<12} {'PASS' if ok else 'FAIL'}")
        if ok:
            num_pass += 1
        else:
            num_fail += 1

    skipped = f", {num_skip} skipped" if num_skip else ""
    print(f"\n{num_pass} passed, {num_fail} failed{skipped} (tol {args.tol:g})")
    return 0 if num_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
