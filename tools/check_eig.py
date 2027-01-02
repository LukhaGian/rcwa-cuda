#!/usr/bin/env python3
"""
Check the layer eigensolves (zgeev on the CPU, cusolverDnXgeev on the GPU) and the quantities built from them.

Eigenpairs cannot be compared entry by entry between the builds: the eigenvalue order is not fixed,
each eigenvector is defined only up to a complex factor, and a repeated eigenvalue (both polarizations
of a uniform layer) has no unique eigenvector basis. lambda and V_i inherit this. So every check is basis-free:

Per build, from that build's own dumps:
1. residual:   max_j ||Omega2 w_j - lambda2_j w_j|| / (||Omega2||_F ||w_j||), with Omega2_l dumped before the
               eigensolve overwrites it (needs Omega2_l, lambda2_l, W_l).
2. lambda:     max_j |lambda_j^2 - lambda2_j| / max|lambda2|, and every lambda_j on the principal branch
               (Re > 0, or Re = 0 and Im >= 0), as unsigned_sqrt gives (needs lambda_l, lambda2_l).
3. V residual: max_j ||v_j lambda_j - Q w_j|| / (||Q||_F ||w_j||), i.e. V_i = Q_i W_i / lambda
               (needs V_l, Q_l, W_l, lambda_l).
Checks 2 and 3 run only when lambda_l or V_l was dumped.

GPU against CPU:
4. eigenvalues: each GPU lambda2 is paired with a distinct CPU lambda2, closest pairs first;
                error = max |gpu - cpu| / max |cpu| over the pairs.
lambda itself is not compared between the builds: for a propagating mode of a lossless layer, lambda2 lies on
the negative real axis up to rounding, and the sign of that rounding picks +i or -i for lambda. The two builds
can pick differently for the same mode; the layer S-matrix does not depend on that sign.

Usage: python3 tools/check_eig.py [dump_dir] [--tol 1e-10]
Exit code 0 if every check passes, 1 otherwise. Needs numpy; reads the files with compare.py's read_dump.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

from compare import FILE_RE, read_dump

LAYER_RE = re.compile(r"^(Omega2|lambda2|lambda|W|V|Q)_l(\d+)$")


def residual(omega2, lambda2, vecs):
    """Return the largest relative residual over the eigenpairs (lambda2_j, column j of vecs)."""
    r = omega2 @ vecs - vecs * lambda2  # vecs * lambda2 scales column j by lambda2[j]
    col = np.linalg.norm(r, axis=0) / (np.linalg.norm(omega2) * np.linalg.norm(vecs, axis=0))
    return float(col.max())


def v_residual(v, q, w, lam):
    """Return the largest relative residual of V_i = Q_i W_i / lambda over the columns."""
    r = v * lam - q @ w
    col = np.linalg.norm(r, axis=0) / (np.linalg.norm(q) * np.linalg.norm(w, axis=0))
    return float(col.max())


def lambda_check(lam, lambda2):
    """Return (max |lambda^2 - lambda2| / max|lambda2|, number of lambda off the principal branch)."""
    max_ref = float(np.abs(lambda2).max())
    err = float(np.abs(lam * lam - lambda2).max())
    off_branch = int(np.count_nonzero((lam.real < 0.0) | ((lam.real == 0.0) & (lam.imag < 0.0))))
    return (err / max_ref if max_ref > 0.0 else err), off_branch


def match_eigenvalues(cpu, gpu):
    """Pair every gpu eigenvalue with a distinct cpu one, closest pairs first; return (err, max|cpu|)."""
    n = cpu.size
    dist = np.abs(gpu[:, None] - cpu[None, :])  # dist[g, c]
    used_gpu = np.zeros(n, dtype=bool)
    used_cpu = np.zeros(n, dtype=bool)
    worst = 0.0
    paired = 0
    for k in np.argsort(dist, axis=None):  # every (g, c) pair, closest first
        g, c = divmod(int(k), n)
        if used_gpu[g] or used_cpu[c]:
            continue
        used_gpu[g] = used_cpu[c] = True
        worst = max(worst, float(dist[g, c]))
        paired += 1
        if paired == n:
            break
    max_ref = float(np.abs(cpu).max())
    return (worst / max_ref if max_ref > 0.0 else worst), max_ref


class Report:
    """Prints one row per check and counts the results."""

    def __init__(self, tol):
        self.tol = tol
        self.num_pass = 0
        self.num_fail = 0

    def row(self, layer, check, err, max_ref=None, note=""):
        """Print a checked value; it passes if err <= tol and there is no failure note."""
        ok = err <= self.tol and not note
        ref = f"{max_ref:>10.3e}" if max_ref is not None else f"{'':>10}"
        result = ("PASS" if ok else "FAIL") + (f" {note}" if note else "")
        print(f"  {layer:<6} {check:<18} {ref} {err:>10.3e}  {result}")
        self.num_pass += ok
        self.num_fail += not ok

    def fail(self, layer, check, reason):
        """Print a check that could not run."""
        print(f"  {layer:<6} {check:<18} {'':>10} {'':>10}  {reason}")
        self.num_fail += 1


def need(files, kinds):
    """Return the kinds missing from files."""
    return [kind for kind in kinds if kind not in files]


def check_build(report, layer, tag, files):
    """Run the per-build checks of one layer; return its lambda2 (for the cross-build check) or None."""
    lambda2 = None
    check = f"{tag} residual"
    missing = need(files, ("Omega2", "lambda2", "W"))
    if missing:
        report.fail(layer, check, f"MISSING {', '.join(missing)}")
    else:
        omega2, lambda2_col, w = (read_dump(files[kind]) for kind in ("Omega2", "lambda2", "W"))
        n = omega2.shape[0]
        if omega2.shape != (n, n) or lambda2_col.shape != (n, 1) or w.shape != (n, n):
            report.fail(layer, check, f"FAIL shape (Omega2 {omega2.shape}, lambda2 {lambda2_col.shape}, W {w.shape})")
        else:
            lambda2 = lambda2_col[:, 0]
            report.row(layer, check, residual(omega2, lambda2, w))

    if "lambda" in files or "V" in files:
        check = f"{tag} lambda"
        missing = need(files, ("lambda", "lambda2"))
        if missing:
            report.fail(layer, check, f"MISSING {', '.join(missing)}")
        else:
            lam = read_dump(files["lambda"])[:, 0]
            ref = read_dump(files["lambda2"])[:, 0]
            if lam.shape != ref.shape:
                report.fail(layer, check, f"FAIL size (lambda {lam.size}, lambda2 {ref.size})")
            else:
                err, off_branch = lambda_check(lam, ref)
                report.row(layer, check, err, note=f"({off_branch} off the principal branch)" if off_branch else "")

    if "V" in files:
        check = f"{tag} V residual"
        missing = need(files, ("V", "Q", "W", "lambda"))
        if missing:
            report.fail(layer, check, f"MISSING {', '.join(missing)}")
        else:
            v, q, w = (read_dump(files[kind]) for kind in ("V", "Q", "W"))
            lam = read_dump(files["lambda"])[:, 0]
            n = v.shape[0]
            if v.shape != (n, n) or q.shape != (n, n) or w.shape != (n, n) or lam.shape != (n,):
                report.fail(layer, check, f"FAIL shape (V {v.shape}, Q {q.shape}, W {w.shape}, lambda {lam.shape})")
            else:
                report.row(layer, check, v_residual(v, q, w, lam))
    return lambda2


def main():
    parser = argparse.ArgumentParser(description="Check the layer eigensolves in the debug dumps.")
    parser.add_argument("dump_dir", nargs="?", default="dump", help="folder with cpu_* and gpu_* files (default: dump)")
    parser.add_argument("--tol", type=float, default=1e-10, help="pass threshold for every check (default: 1e-10)")
    args = parser.parse_args()

    # (wavelength, layer) -> {tag: {kind: path}}
    layers = {}
    for path in Path(args.dump_dir).glob("*.bin"):
        match = FILE_RE.match(path.name)
        if not match:
            continue
        tag, w, name = match.group(1), int(match.group(2)), match.group(3)
        layer_match = LAYER_RE.match(name)
        if layer_match:
            kind, l = layer_match.group(1), int(layer_match.group(2))
            layers.setdefault((w, l), {}).setdefault(tag, {})[kind] = path
    # Q_l alone (dumped since step e) is not an eigensolve: keep layers with at least one eigen dump
    layers = {key: sides for key, sides in layers.items()
              if any(kind in files for files in sides.values() for kind in ("lambda2", "W", "lambda", "V"))}
    if not layers:
        print(f"no lambda2_l*/W_l* dumps in {args.dump_dir}")
        return 1

    report = Report(args.tol)
    current_w = None
    for (w, l) in sorted(layers):
        if w != current_w:
            current_w = w
            print(f"\nwavelength {w}")
            print(f"  {'layer':<6} {'check':<18} {'max|cpu|':>10} {'error':>10}  result")
        layer = f"l{l}"
        eigenvalues = {}
        for tag in ("cpu", "gpu"):
            lambda2 = check_build(report, layer, tag, layers[(w, l)].get(tag, {}))
            if lambda2 is not None:
                eigenvalues[tag] = lambda2

        if len(eigenvalues) == 2:
            cpu, gpu = eigenvalues["cpu"], eigenvalues["gpu"]
            if cpu.size != gpu.size:
                report.fail(layer, "eigenvalues", f"FAIL size (cpu {cpu.size}, gpu {gpu.size})")
            else:
                err, max_ref = match_eigenvalues(cpu, gpu)
                report.row(layer, "eigenvalues", err, max_ref)

    print(f"\n{report.num_pass} passed, {report.num_fail} failed (tol {args.tol:g})")
    return 0 if report.num_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
