# rcwa-cuda

GPU-accelerated Rigorous Coupled-Wave Analysis (RCWA) for semiconductor metrology simulation.

RCWA computes how light reflects from and transmits through a stack of periodic layers. This solver uses the scattering-matrix formulation and sweeps over wavelengths, returning the reflection and transmission of every diffraction order. The project has two parts: a complete CPU reference solver and a CUDA port in progress. The goal is a fair comparison between the two, stage by stage.

## Status

| Part | Directory | Status |
|---|---|---|
| CPU reference solver | `rcwa3d/` | Complete. |
| CUDA port | `rcwa3d_cuda/` | In progress. Layer generation, convolution matrices, wave vectors and gap medium are done and match the CPU to about 1e-16. Next: layer S-matrices (eigensolve with `cusolverDnXgeev`), Redheffer products, fields and diffraction efficiencies. |

## How it works

For each wavelength, the CPU solver:

1. builds each layer's permittivity and permeability grid from a shape descriptor and a per-wavelength value table, so materials can depend on wavelength,
2. computes the convolution matrices with FFTW,
3. solves the eigenproblem of each layer with LAPACKE `zgeev` and builds its scattering matrix,
4. combines the layers, the reflection region and the transmission region with Redheffer star products,
5. computes the reflected and transmitted fields and the diffraction efficiencies.

The sweep runs one wavelength per OpenMP thread.

The CUDA port runs one worker per GPU (for now). A worker is a host thread with its own CUDA stream, cuFFT plan, cuBLAS/cuSOLVER handles and device buffers. Workers take wavelengths from a shared counter. The layer grids are generated on the GPU from the shape descriptors, so a problem uploads only a few KBs.

Both solvers time each stage of the pipeline (CUDA events on the GPU, `steady_clock` on the CPU) and print the mean time per wavelength for each stage.

## Repository layout

```
rcwa3d/          CPU solver: src/main.cpp, src/rcwa.cpp, include/
  tests/         eigen_bench.cpp: CPU eigensolver benchmark
rcwa3d_cuda/     CUDA port: src/main.cu, src/worker.cu, src/rcwa_cuda.cu, include/
  tests/         geev_bench.cu: cusolverDnXgeev benchmark
shared/include/  layer shape helpers and the debug dump format, used by both builds
tools/           compare.py: compares CPU and GPU dumps
```

The two directories are separate CMake projects. There is no top-level build.

## Requirements

**CPU solver:** CMake 3.20 or later, a C++17 compiler, Eigen3, BLAS, LAPACK and LAPACKE (tested with OpenBLAS), FFTW3 in double precision and OpenMP. On Ubuntu or Debian:

```bash
sudo apt install cmake libeigen3-dev libopenblas-dev liblapacke-dev libfftw3-dev
```

**CUDA port:** the CUDA toolkit (`nvcc`, cuFFT, cuBLAS, cuSOLVER) and an NVIDIA GPU. The build targets `sm_75`, `sm_80` and `sm_90` (e.g., Turing (T4), Ampere (A100), Hopper (H100)).

## Build and run

CPU solver, from the repository root:

```bash
cmake -S rcwa3d -B rcwa3d/build -DCMAKE_BUILD_TYPE=Release
cmake --build rcwa3d/build --parallel
OMP_NUM_THREADS=<physical cores> OPENBLAS_NUM_THREADS=1 ./rcwa3d/build/rcwa_main
```

Always set `OPENBLAS_NUM_THREADS`. If it is unset, OpenBLAS starts its own threads on top of the OpenMP ones, which oversubscribes the CPU. Keep `OMP_NUM_THREADS × OPENBLAS_NUM_THREADS` at or below the number of physical cores.

CUDA based solver:

```bash
cmake -S rcwa3d_cuda -B rcwa3d_cuda/build -DCMAKE_BUILD_TYPE=Release
cmake --build rcwa3d_cuda/build --parallel
./rcwa3d_cuda/build/rcwa_cu_main
```

There is no input file: the device, materials, harmonics, grid and wavelengths are set in `rcwa3d/src/main.cpp` and `rcwa3d_cuda/src/main.cu`. Two limits apply to the grid:

- `Nx` and `Ny` must be even.
- To keep every Fourier term, use `Nx >= 4 * Nx_harmonics + 2`, and likewise for `Ny`. Coarser grids silently drop terms.

The CPU solver prints `R + T` for each wavelength (the example device is lossless, so it should be 1), then the stage timings. The CUDA port prints the stage timings for each worker: it doesn't compute `R` and `T` yet.

## Validation

- **Physics:** a lossless device gives `R + T = 1` at every wavelength.
- **CUDA against CPU:** set `debug = true` and the same `debug_target` wavelength in both `main` files. Each solver then writes that wavelength's intermediate arrays to `dump/` in its working directory (`cpu_w{i}_{name}.bin` and `gpu_w{i}_{name}.bin`). Put both sets of files in one folder and run:

  ```bash
  python3 tools/compare.py dump --tol 1e-10
  ```

  The script needs numpy. It uses the CPU as the reference, prints the normwise error `max|gpu - cpu| / max|cpu|` for each array and exits with code 1 if any array fails.

## Eigensolver benchmarks

The eigensolve is the step that is hardest to accelerate, so it has its own benchmarks. Both generate the same random complex matrices (same generator and seed), print CSV with a residual check and treat run 0 of each size as a warm-up.

```bash
./rcwa3d_cuda/build/geev_bench 500 1000 2000 3362
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./rcwa3d/build/eigen_bench zgeev 500 1000 2000 3362
```

`eigen_bench` also accepts `eigen` instead of `zgeev`, to use Eigen's `ComplexEigenSolver`. The size 3362 is `2PQ` at 20 harmonics per dimension, the main target size.

## License

MIT, see [LICENSE](LICENSE).
