#!/usr/bin/env python3
"""
Check the layer eigensolves (zgeev on the CPU, cusolverDnXgeev on the GPU) from the debug dumps.

Eigenpairs cannot be compared entry by entry between the builds: the eigenvalue order is not fixed,
each eigenvector is defined only up to a complex factor, and a repeated eigenvalue (both polarizations
of a uniform layer) has no unique eigenvector basis. So both checks are basis-free:

1. residual, per build: max_j ||Omega2 w_j - lambda2_j w_j|| / (||Omega2||_F ||w_j||), from that build's
   own Omega2_l (dumped before the eigensolve overwrites it), lambda2_l and W_l.
2. eigenvalues, GPU against CPU: each GPU eigenvalue is paired with a distinct CPU eigenvalue, closest
   pairs first; error = max |gpu - cpu| / max |cpu| over the pairs.

Usage: python3 tools/check_eig.py [dump_dir] [--tol 1e-10]
Exit code 0 if every check passes, 1 otherwise. Needs numpy; reads the files with compare.py's read_dump.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

from compare import FILE_RE, read_dump

LAYER_RE = re.compile(r"^(Omega2|lambda2|W)_l(\d+)$")
KINDS = ("Omega2", "lambda2", "W")


def residual(omega2, lambda2, vecs):
    """Return the largest relative residual over the eigenpairs (lambda2_j, column j of vecs)."""
    r = omega2 @ vecs - vecs * lambda2  # vecs * lambda2 scales column j by lambda2[j]
    col = np.linalg.norm(r, axis=0) / (np.linalg.norm(omega2) * np.linalg.norm(vecs, axis=0))
    return float(col.max())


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
    if not layers:
        print(f"no Omega2_l*/lambda2_l*/W_l* dumps in {args.dump_dir}")
        return 1

    num_pass = 0
    num_fail = 0
    current_w = None
    for (w, l) in sorted(layers):
        if w != current_w:
            current_w = w
            print(f"\nwavelength {w}")
            print(f"  {'layer':<6} {'check':<18} {'max|cpu|':>10} {'error':>10}  result")
        layer = f"l{l}"
        eigenvalues = {}
        for tag in ("cpu", "gpu"):
            check = f"{tag} residual"
            files = layers[(w, l)].get(tag, {})
            missing = [kind for kind in KINDS if kind not in files]
            if missing:
                print(f"  {layer:<6} {check:<18} {'':>10} {'':>10}  MISSING {', '.join(missing)}")
                num_fail += 1
                continue
            omega2, lambda2, vecs = (read_dump(files[kind]) for kind in KINDS)
            n = omega2.shape[0]
            if omega2.shape != (n, n) or lambda2.shape != (n, 1) or vecs.shape != (n, n):
                print(f"  {layer:<6} {check:<18} {'':>10} {'':>10}  FAIL shape (Omega2 {omega2.shape}, "
                      f"lambda2 {lambda2.shape}, W {vecs.shape})")
                num_fail += 1
                continue
            res = residual(omega2, lambda2[:, 0], vecs)
            ok = res <= args.tol
            print(f"  {layer:<6} {check:<18} {'':>10} {res:>10.3e}  {'PASS' if ok else 'FAIL'}")
            num_pass += ok
            num_fail += not ok
            eigenvalues[tag] = lambda2[:, 0]

        if len(eigenvalues) == 2:
            check = "eigenvalues"
            cpu, gpu = eigenvalues["cpu"], eigenvalues["gpu"]
            if cpu.size != gpu.size:
                print(f"  {layer:<6} {check:<18} {'':>10} {'':>10}  FAIL size (cpu {cpu.size}, gpu {gpu.size})")
                num_fail += 1
                continue
            err, max_ref = match_eigenvalues(cpu, gpu)
            ok = err <= args.tol
            print(f"  {layer:<6} {check:<18} {max_ref:>10.3e} {err:>10.3e}  {'PASS' if ok else 'FAIL'}")
            num_pass += ok
            num_fail += not ok

    print(f"\n{num_pass} passed, {num_fail} failed (tol {args.tol:g})")
    return 0 if num_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
