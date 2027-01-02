#include "rcwa_cuda.hpp"

using cplx = cuda::std::complex<Real>;



void BuildLayers_cu(const ShapeDesc* d_er_desc, const ShapeDesc* d_ur_desc, const cuda_Complex_d* d_values,
                    cuda_Complex_d* d_er, cuda_Complex_d* d_ur, int Nx, int Ny, int num_layers, Real Lx, Real Ly, cudaStream_t stream)
{
    /*
    Function that builds a device in device memory (GPU).
    */
    const int threads = 256;
    const dim3 grid((Nx * Ny + threads - 1) / threads, num_layers); // x: pixels in a layer, y: layer
    BuildLayers<<<grid, threads, 0, stream>>>(d_er_desc, d_ur_desc, d_values, d_er, d_ur, Nx, Ny, Lx, Ly);
    CHECK(cudaGetLastError());
}

__global__ void BuildLayers(const ShapeDesc* er_desc, const ShapeDesc* ur_desc, const cuda_Complex_d* values,
                            cuda_Complex_d* er, cuda_Complex_d* ur, int Nx, int Ny, Real Lx, Real Ly)
{
    /*
    Kernel that builds all the layers of a device directly into the GPU's memory.
    */
    
    const int layer = blockIdx.y; // one grid row per layer: no 64-bit index needed
    const int pix = blockIdx.x * blockDim.x + threadIdx.x; // pixel within the layer
    if (pix >= Nx * Ny) 
        return;
    const int ix = pix % Nx;
    const int iy = pix / Nx; // row-major, as now
    const size_t offset = static_cast<size_t>(layer) * Nx * Ny + pix; // offset in er and ur
    const ShapeDesc e = er_desc[layer];
    const ShapeDesc u = ur_desc[layer];
    er[offset] = values[InsideShape(e, ix, iy, Nx, Ny, Lx, Ly) ? e.value_in : e.value_out];
    ur[offset] = values[InsideShape(u, ix, iy, Nx, Ny, Lx, Ly) ? u.value_in : u.value_out];
}



void convMat_cu(cufftHandle& plan, cuda_Complex_d* d_er_ptr, cuda_Complex_d* d_ur_ptr, cuda_Complex_d* d_erc_ptr, cuda_Complex_d* d_urc_ptr, int Nx, int Ny, int num_layers, int Nx_harmonics, int Ny_harmonics, int Q, int PQ, cudaStream_t stream)
{
    /*
    Function that computes the convolution matrices erc and urc (pointers d_erc_ptr and d_urc_ptr) 
    applying a forward FFT, normalization and quandrant shift to er and ur (pointers d_er_ptr and d_ur_ptr)
    and then computing the convolution matrices (Toeplitz).
    Note: The plan must already be bound to stream (cufftSetStream in InitWorker).
    */


    const int threads = 256;
    const dim3 shift_grid(((Nx / 2) * (Ny / 2) + threads - 1) / threads, num_layers); // x : one quadrant, y : layer
    const dim3 conv_grid((PQ * PQ + threads -1) / threads, num_layers); // x : one matrix, y : layer

    CHECK(cufftExecZ2Z(plan, d_er_ptr, d_er_ptr, CUFFT_FORWARD));
    NormalizeQuadShiftFFT<<<shift_grid, threads, 0, stream>>>(d_er_ptr, Nx, Ny);
    CHECK(cudaGetLastError());
    convMatAssembly<<<conv_grid, threads, 0, stream>>>(d_er_ptr, d_erc_ptr, Nx, Ny, Nx_harmonics, Ny_harmonics, Q, PQ);
    CHECK(cudaGetLastError());
    CHECK(cufftExecZ2Z(plan, d_ur_ptr, d_ur_ptr, CUFFT_FORWARD));
    NormalizeQuadShiftFFT<<<shift_grid, threads, 0, stream>>>(d_ur_ptr, Nx, Ny);
    CHECK(cudaGetLastError());
    convMatAssembly<<<conv_grid, threads, 0, stream>>>(d_ur_ptr, d_urc_ptr, Nx, Ny, Nx_harmonics, Ny_harmonics, Q, PQ);
    CHECK(cudaGetLastError());
}


__global__ void NormalizeQuadShiftFFT(cuda_Complex_d* data, int Nx, int Ny)
{
    /*
    Kernel that defines the normalization for the FFT data and swaps opposite FFT quadrants for each layer.
    NOTE: kernel logic follows row major layout, as cuFFT's standard.
    Memory coalescing should be acheived by keeping warps within rows (if Nx/2 is a multiple of warp size)
    grid.y = layer, idx is the position within one quadrant of that layer.
    */

    const int idx = blockIdx.x * blockDim.x + threadIdx.x; // within one quadrant: < half_Nx * half_Ny
    const int layer = blockIdx.y; // one grid row per layer
    const int half_Nx = Nx / 2;
    const int half_Ny = Ny / 2;
    cuda_Real_d scale = 1.0 / (static_cast<cuda_Real_d>(Nx) * Ny); // Normalization factor for FFT

    if (idx < half_Nx * half_Ny)
    {
        // Mapping (row-major): idx = half_Nx * y + x
        const int x = idx % half_Nx;
        const int y = idx / half_Nx;
        const size_t layer_offset = static_cast<size_t>(layer) * Nx * Ny; // 64-bit jump to the layer

        const size_t q1 = static_cast<size_t>(y * Nx + x); // first quadrant location in row major layout
        const size_t q2 = static_cast<size_t>(q1 + half_Nx); // second quadrant location in row major layout
        const size_t q3 = static_cast<size_t>((y + half_Ny) * Nx + x); // third quadrant location in row major layout
        const size_t q4 = static_cast<size_t>(q3 + half_Nx); // fourth quadrant location in row major layout

        // swap the quadrants and adjust scaling
        cuda_Complex_d a = data[q1 + layer_offset];
        cuda_Complex_d b = data[q4 + layer_offset];
        data[q1 + layer_offset] = make_cuDoubleComplex(b.x * scale, b.y * scale);
        data[q4 + layer_offset] = make_cuDoubleComplex(a.x * scale, a.y * scale);
        a = data[q2 + layer_offset];
        b = data[q3 + layer_offset];
        data[q2 + layer_offset] = make_cuDoubleComplex(b.x * scale, b.y * scale);
        data[q3 + layer_offset] = make_cuDoubleComplex(a.x * scale, a.y * scale);
    }
}

__global__ void convMatAssembly(const cuda_Complex_d* fft_data, cuda_Complex_d* conv_data, int Nx, int Ny, int Nx_harmonics, int Ny_harmonics, int Q, int PQ)
{

    /*
    Kernel that assembles the convolution matrix from the fft data.
    grid.y = layer, out_idx is the position within one PQ x PQ matrix.
    */
    const int out_idx = blockIdx.x * blockDim.x + threadIdx.x; // within one layer: < PQ * PQ
    const int layer = blockIdx.y;

    if (out_idx < PQ * PQ) 
    {
        // conv_data is column-major: m varies fastest --> cast to column-major indexing for cuBLAS/cuSOLVER calls
        const int n = out_idx / PQ;
        const int m = out_idx % PQ;

        const int px_m = m / Q - Nx_harmonics;
        const int py_m = m % Q - Ny_harmonics;
        const int px_n = n / Q - Nx_harmonics;
        const int py_n = n % Q - Ny_harmonics;

        const int kx = (Nx / 2) + px_m - px_n;
        const int ky = (Ny / 2) + py_m - py_n;

        const size_t in_offset = static_cast<size_t>(layer) * Nx * Ny; // layer start in the fft data
        const size_t out_offset = static_cast<size_t>(layer) * PQ * PQ; // layer start in erc/urc

        if (kx >= 0 && kx < Nx && ky >= 0 && ky < Ny) 
            conv_data[out_idx + out_offset] = fft_data[in_offset + ky * Nx + kx];
        else
            conv_data[out_idx + out_offset] = make_cuDoubleComplex(0.0, 0.0);
    }
}

void WaveVector_cu(cuda_Complex_d* d_K_x, cuda_Complex_d* d_K_y, cuda_Complex_d* d_K_z, cuda_Complex_d* d_K_z_ref,
                   cuda_Complex_d* d_K_z_trn, Complex k_x_inc, Complex k_y_inc, Real c_x, Real c_y, Complex ur_er_ref, Complex ur_er_trn,
                   int Nx_harmonics, int Ny_harmonics, int Q, int PQ, cudaStream_t stream)
{
    /*
    Function that computes the Wave Vector expansions for Kx, Ky, Kz, Kz_ref and Kz_trn.
    */
    const int blocks = (PQ + 255) / 256;
    WaveVectorComp<<<blocks, 256, 0, stream>>>(d_K_x, d_K_y, d_K_z, d_K_z_ref, d_K_z_trn, 
                                               ToCuda(k_x_inc), ToCuda(k_y_inc), c_x, c_y,
                                               ToCuda(ur_er_ref), ToCuda(ur_er_trn), Nx_harmonics, Ny_harmonics, Q, PQ);
    CHECK(cudaGetLastError());
} 

void GapMedium_cu(cuda_Complex_d* d_V0_cb, cuda_Complex_d* d_V0_lb, cuda_Complex_d* d_V0_ub,
                  const cuda_Complex_d* d_K_x, const cuda_Complex_d* d_K_y, const cuda_Complex_d* d_K_z, int PQ, cudaStream_t stream)
{
    /*
    Function that computes the eigenmodes of the Gap Medium. 
    */
    const int GM_blocks = (PQ + 255) / 256;
    GapMedium<<<GM_blocks, 256, 0, stream>>>(d_V0_cb, d_V0_lb, d_V0_ub, d_K_x, d_K_y, d_K_z, PQ);
    CHECK(cudaGetLastError());
}

static __device__ inline cplx ToCplx(cuda_Complex_d z) 
{
    return cplx(z.x, z.y);
}

static __device__ inline cuda_Complex_d ToCu(cplx z) 
{
    return make_cuDoubleComplex(z.real(), z.imag());
}

static __device__ inline cuda_Complex_d cuSquare(cuda_Complex_d z)
{
    /*
    Inline function that computes the square of a complex value.
    */
    return make_cuDoubleComplex(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y);
}

static __device__ inline cuda_Complex_d cuUnsignedSqrt(cuda_Complex_d z)
{
    /*
    Inline function that computes an unsigned sqrt, it avoids branch cut issues from IEEE 754 signed zero.
    Purely real inputs are handled exactly: sqrt(a) for a >= 0, i*sqrt(-a) for a < 0.
    */
    if (z.y == 0.0)
        return (z.x >= 0.0) ? make_cuDoubleComplex(sqrt(z.x), 0.0) : make_cuDoubleComplex(0.0, sqrt(-z.x)); //sqrt for double works
    cplx z_v = ToCplx(z);
    z_v = cuda::std::sqrt(z_v); // sqrt for complex
    return ToCu(z_v);
}

__global__ void WaveVectorComp(cuda_Complex_d* d_K_x, cuda_Complex_d* d_K_y, cuda_Complex_d* d_K_z, cuda_Complex_d* d_K_z_ref,
                   cuda_Complex_d* d_K_z_trn, cuda_Complex_d k_x_inc, cuda_Complex_d k_y_inc, cuda_Real_d c_x, cuda_Real_d c_y, cuda_Complex_d ur_er_ref, cuda_Complex_d ur_er_trn,
                   int Nx_harmonics, int Ny_harmonics, int Q, int PQ)
{
    /*
    Kernel that computes the Wave Vector expansions for Kx, Ky, Kz, Kz_ref and Kz_trn.
    */
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < PQ)
    {
        // get row and column to determine the entry for the flattened meshgrid
        // layout is by rows --> idx = Q * c + r
        int r = idx % Q;
        int c = idx / Q; 
        cuda_Complex_d k_x = make_cuDoubleComplex(k_x_inc.x - c_x * (static_cast<cuda_Real_d>(-Nx_harmonics + c)), k_x_inc.y);
        cuda_Complex_d k_y = make_cuDoubleComplex(k_y_inc.x - c_y * (static_cast<cuda_Real_d>(-Ny_harmonics + r)), k_y_inc.y);
        d_K_x[idx] = k_x;
        d_K_y[idx] = k_y;
        cuda_Complex_d k_x_sqr = cuSquare(k_x);
        cuda_Complex_d k_y_sqr = cuSquare(k_y);
        cuda_Complex_d k_z_ent = make_cuDoubleComplex(1.0 - k_x_sqr.x - k_y_sqr.x, - k_x_sqr.y - k_y_sqr.y);
        d_K_z[idx] = cuConj(cuUnsignedSqrt(k_z_ent));
        cuda_Complex_d k_z_ref_ent = make_cuDoubleComplex(ur_er_ref.x - k_x_sqr.x - k_y_sqr.x, ur_er_ref.y - k_x_sqr.y - k_y_sqr.y);
        cuda_Complex_d trn_val = cuConj(cuUnsignedSqrt(k_z_ref_ent));
        d_K_z_ref[idx] = make_cuDoubleComplex(- trn_val.x, - trn_val.y);
        cuda_Complex_d k_z_trn_ent = make_cuDoubleComplex(ur_er_trn.x - k_x_sqr.x - k_y_sqr.x, ur_er_trn.y - k_x_sqr.y - k_y_sqr.y);
        d_K_z_trn[idx] = cuConj(cuUnsignedSqrt(k_z_trn_ent));
    }

}

__global__ void GapMedium(cuda_Complex_d* d_V0_cb, cuda_Complex_d* d_V0_lb, cuda_Complex_d* d_V0_ub, 
                          const cuda_Complex_d* d_K_x, const cuda_Complex_d* d_K_y, const cuda_Complex_d* d_K_z, int PQ)
{
    /*
    Kernel that computes the eigenmodes of the gap medium. Since this is an homogeneous layer,
    no convolution matrices are involkved and no eigenvalue problem is set.
    Matrix V0 is treated as a banded matrix, ("cb" = central band, "lb" = lower band, "up" = upper band).
    */
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < PQ)
    {
        cuda_Complex_d K_x_ent = d_K_x[idx];
        cuda_Complex_d K_y_ent = d_K_y[idx];
        cuda_Complex_d K_z_ent = d_K_z[idx];
        cuda_Complex_d i_K_z = make_cuDoubleComplex(- K_z_ent.y, K_z_ent.x); // i * (a + ib) = -b + ia
        cuda_Real_d sqr_mod = i_K_z.x * i_K_z.x + i_K_z.y * i_K_z.y;
        cuda_Complex_d inv_i_K_z = make_cuDoubleComplex(i_K_z.x / sqr_mod, - i_K_z.y / sqr_mod); // 1/(c + id) = (c - id)/(c^2 + d^2)
        cuda_Complex_d cb_val = cuCmul(cuCmul(K_x_ent, K_y_ent), inv_i_K_z);
        d_V0_cb[idx] = cb_val;
        d_V0_cb[idx+PQ] = make_cuDoubleComplex(- cb_val.x, - cb_val.y);
        d_V0_lb[idx] = cuCmul(cuCsub(cuSquare(K_y_ent), make_cuDoubleComplex(1.0, 0.0)), inv_i_K_z);
        d_V0_ub[idx] = cuCmul(cuCsub(make_cuDoubleComplex(1.0, 0.0), cuSquare(K_x_ent)), inv_i_K_z);
    }
}

// 2x2 complex matrix [[a, b], [c, d]]: the block of one harmonic in a 2x2-block-diagonal matrix
struct Mat2
{
    cplx a, b, c, d;
};

static __device__ inline Mat2 operator+(const Mat2& L, const Mat2& R) 
{
    return Mat2{L.a + R.a, L.b + R.b, L.c + R.c, L.d + R.d};
}

static __device__ inline Mat2 operator-(const Mat2& L, const Mat2& R) 
{
    return Mat2{L.a - R.a, L.b - R.b, L.c - R.c, L.d - R.d};
}

static __device__ inline Mat2 operator*(Real s, const Mat2& M) 
{
    return Mat2{s * M.a, s * M.b, s * M.c, s * M.d};
}

static __device__ inline Mat2 operator*(const Mat2& L, const Mat2& R)
{
    return Mat2{L.a * R.a + L.b * R.c, L.a * R.b + L.b * R.d,
                L.c * R.a + L.d * R.c, L.c * R.b + L.d * R.d};
}

static __device__ inline Mat2 Inverse(const Mat2& M)
{
    /*
    Inline function that inverts a 2x2 matrix in closed form.
    */
    const cplx inv_det = 1.0 / (M.a * M.d - M.b * M.c);
    return Mat2{M.d * inv_det, -M.b * inv_det, -M.c * inv_det, M.a * inv_det};
}

static __device__ inline void StoreBlock(cuda_Complex_d* S, const Mat2& M, int m, int PQ)
{
    /*
    Inline function that writes the 2x2 block of harmonic m into a column-major 2PQ x 2PQ matrix:
    entry (r, c) is at c * 2PQ + r. The largest index is (2PQ)^2 - 1, so int is enough up to about 75 harmonics per dimension.
    */
    const int ld = 2 * PQ;
    S[m * ld + m] = ToCu(M.a); // (m, m)
    S[(m + PQ) * ld + m] = ToCu(M.b); // (m, m+PQ)
    S[m * ld + (m + PQ)] = ToCu(M.c); // (m+PQ, m)
    S[(m + PQ) * ld + (m + PQ)] = ToCu(M.d); // (m+PQ, m+PQ)
}

void SMatrixTransmission_cu(cuda_Complex_d* d_S11, cuda_Complex_d* d_S21,
                            const cuda_Complex_d* d_V0_cb, const cuda_Complex_d* d_V0_lb, const cuda_Complex_d* d_V0_ub,
                            const cuda_Complex_d* d_K_x, const cuda_Complex_d* d_K_y, const cuda_Complex_d* d_K_z_trn,
                            Complex ur_trn, Complex er_trn, int PQ, cudaStream_t stream)
{
    /*
    Function that writes S11 and S21 of the transmission-side S-matrix into dense column-major 2PQ x 2PQ blocks:
    the start of the bottom-up accumulation.
    */
    const size_t block_bytes = sizeof(cuda_Complex_d) * static_cast<size_t>(2 * PQ) * (2 * PQ);
    CHECK(cudaMemsetAsync(d_S11, 0, block_bytes, stream)); // all-zero bits are 0.0 + 0.0i
    CHECK(cudaMemsetAsync(d_S21, 0, block_bytes, stream));
    const int blocks = (PQ + 255) / 256;
    SMatrixTrn<<<blocks, 256, 0, stream>>>(d_S11, d_S21, d_V0_cb, d_V0_lb, d_V0_ub, d_K_x, d_K_y, d_K_z_trn,
                                           ToCuda(ur_trn), ToCuda(er_trn), PQ);
    CHECK(cudaGetLastError());
}

__global__ void SMatrixTrn(cuda_Complex_d* d_S11, cuda_Complex_d* d_S21,
                           const cuda_Complex_d* d_V0_cb, const cuda_Complex_d* d_V0_lb, const cuda_Complex_d* d_V0_ub,
                           const cuda_Complex_d* d_K_x, const cuda_Complex_d* d_K_y, const cuda_Complex_d* d_K_z_trn,
                           cuda_Complex_d ur_trn, cuda_Complex_d er_trn, int PQ)
{
    /*
    Kernel that computes S11 and S21 of the transmission-side S-matrix, one harmonic per thread.
    W0 = W_trn = I, and V0, V_trn are 2x2 blocks of diagonals, so the formulas split into PQ independent 2x2 problems, since
    given V PQ-banded matrix, we have that V = P D P^T, with P otrhogonal (P^T = P^-1) permutation matrix and D block diagonal (2x2 blocks) matrix (one block for each harmonic).
    Then V^-1 = (P D P^T)^-1 = (P^T)^-1 D^-1 P^-1 = P D^-1 P^T, where the inverse D^-1 can be computed per block in a closed form.
    The caller zeroes d_S11 and d_S21: only 4 entries per harmonic are non-zero.
    */
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= PQ)
        return;

    const cplx kx = ToCplx(d_K_x[m]);
    const cplx ky = ToCplx(d_K_y[m]);
    const cplx kz = ToCplx(d_K_z_trn[m]);
    const cplx ur = ToCplx(ur_trn);
    const cplx urer = ur * ToCplx(er_trn); // as on the CPU: not conjugated, unlike K_z_trn

    // V0 of harmonic m, from its three bands
    const Mat2 V0{ToCplx(d_V0_cb[m]), ToCplx(d_V0_ub[m]), ToCplx(d_V0_lb[m]), ToCplx(d_V0_cb[m + PQ])};
    // V_trn = Q_trn / (ur_trn * j kz_trn): both columns of harmonic m share the eigenvalue j kz_trn
    const cplx inv_lambda = 1.0 / (ur * cplx(0.0, 1.0) * kz);
    const Mat2 V_trn{kx * ky * inv_lambda, (urer - kx * kx) * inv_lambda,
                     (ky * ky - urer) * inv_lambda, -kx * ky * inv_lambda};

    const Mat2 I{cplx(1.0), cplx(0.0), cplx(0.0), cplx(1.0)};
    const Mat2 X = Inverse(V0) * V_trn; // V0^-1 V_trn (W0^-1 W_trn = I)
    const Mat2 A = I + X;
    const Mat2 B = I - X;
    const Mat2 A_inv = Inverse(A);

    StoreBlock(d_S11, B * A_inv, m, PQ); // CPU: (A^T \ B^T)^T
    StoreBlock(d_S21, 2.0 * A_inv, m, PQ); // CPU: A \ 2I
}

__global__ void SetIdentity(cuda_Complex_d* d_A, int n)
{
    /*
    Kernel that writes and identity matrix of size n x n into d_A.
    Column-major layout.
    */
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n)
    {
        const int col = idx / n;
        const int row = idx % n;
        d_A[idx] = make_cuDoubleComplex(row == col ? 1.0 : 0.0, 0.0);
    }
}

void InvertConv_cu(cusolverDnHandle_t solver, cusolverDnParams_t params, void* d_work, size_t d_work_bytes, void* h_work, size_t h_work_bytes,
                   const cuda_Complex_d* d_conv, cuda_Complex_d* d_conv_lu, cuda_Complex_d* d_conv_inv, int64_t* d_ipiv,
                   int* d_info_getrf, int* d_info_getrs, int PQ, cudaStream_t stream)
{
    /*
    Function that computes the inverse of one layer's convolution matrix (PQ x PQ, column-major) into d_conv_inv.
    d_conv is copied into d_conv_lu, and then it is applied getrf in place to get its LU factorization: then
    getrs solves the system with I as rhs.
    Note: the solver handle must already be bound to the stream (done in InitWorker).
    The infos stays in device memory: they will be checked after the stream sync (so d_info will contain all steps * layers info).
    */
    const int64_t n = PQ;
    const size_t conv_bytes = sizeof(cuda_Complex_d) * static_cast<size_t>(PQ) * PQ; // for MemCpyAsync d_conv --> d_conv_lu
    CHECK(cudaMemcpyAsync(d_conv_lu, d_conv, conv_bytes, cudaMemcpyDeviceToDevice, stream)); // async copy
    // LU factorization
    CHECK(cusolverDnXgetrf(solver, params, n, n, CUDA_C_64F, d_conv_lu, n, d_ipiv, CUDA_C_64F,
                           d_work, d_work_bytes, h_work, h_work_bytes, d_info_getrf));
    // Identity matrix
    const int threads = 256;
    SetIdentity<<<(PQ * PQ + threads -1) / threads, threads, 0, stream>>>(d_conv_inv, PQ);
    CHECK(cudaGetLastError());
    // Compute the inverse in d_conv_inv
    CHECK(cusolverDnXgetrs(solver, params, CUBLAS_OP_N, n, n, CUDA_C_64F, d_conv_lu, n, d_ipiv, 
                             CUDA_C_64F, d_conv_inv, n, d_info_getrs));
}

void AssemblePQ_cu(cuda_Complex_d* d_M, const cuda_Complex_d* d_inv, const cuda_Complex_d* d_conv, const cuda_Complex_d* d_K_x, const cuda_Complex_d* d_K_y, int PQ, cudaStream_t stream)
{
    /*
    Function that assembles P_i or Q_i of one layer into d_M (2PQ x 2PQ).
    */
    const int threads = 256;
    AssemblePQ<<<(PQ * PQ + threads - 1) / threads, threads, 0, stream>>>(d_M, d_inv, d_conv, d_K_x, d_K_y, PQ);
    CHECK(cudaGetLastError());
}

__global__ void AssemblePQ(cuda_Complex_d* d_M, const cuda_Complex_d* d_inv, const cuda_Complex_d* d_conv, const cuda_Complex_d* d_K_x, const cuda_Complex_d* d_K_y, int PQ)
{
    /*
    Kernel that assembles P_i or Q_i of one layer into d_M (2PQ x 2PQ).
    P_i and Q_i shares the same block matrix structure:
    [Kx E Ky    ,  C - Kx E Kx]
    [Ky E Ky - C,  - Ky E Kx  ],
    where for P_i, E = d_inv = [erc]^-1, C = d_conv = [urc]
    and Q_i, E = d_inv = [urc]^-1, C = d_conv = [erc].
    One thread per entry (r, c) of the PQ x PQ inputs, writing the 4 matching elements in the block matrix (one element per block).
    */
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= PQ * PQ)
        return;
    const int c = idx / PQ;
    const int r = idx % PQ;
    const int ldm = 2 * PQ; // leading dimension of matrix M = P_i or M = Q_i
    // D M, with D diagonal is row-scaling for M
    // M D, with D diagonal is column-scaling for M
    const cplx E = ToCplx(d_inv[idx]);
    const cplx C = ToCplx(d_conv[idx]);
    const cplx kx_r = ToCplx(d_K_x[r]);
    const cplx ky_r = ToCplx(d_K_y[r]);
    const cplx kx_c = ToCplx(d_K_x[c]);
    const cplx ky_c = ToCplx(d_K_y[c]);

    d_M[c * ldm + r] = ToCu(kx_r * E * ky_c); // (r, c) entry, block 11
    d_M[(c + PQ) * ldm + r] = ToCu(C - kx_r * E * kx_c); // (r, c + PQ) entry, block 12
    d_M[c * ldm + (r + PQ)] = ToCu(ky_r * E * ky_c - C); // (r + PQ, c) entry, block 21
    d_M[(c + PQ) * ldm + (r + PQ)] = ToCu(-ky_r * E * kx_c); // (r + PQ, c + PQ) entry, block 22
}

void Omega2(cublasHandle_t blas, const cuda_Complex_d* d_P, const cuda_Complex_d* d_Q, cuda_Complex_d* d_Omega2, int PQ)
{
    /*
    Function that computes the matrix Omega2 = P_i Q_i (2PQ x 2PQ) with one ZGEMM call.
    The cuBLAS handle must already be bound to the worker's stream (cublasSetStream in InitWorker).
    */
    const int n = 2 * PQ;
    const cuda_Complex_d alpha = make_cuDoubleComplex(1.0, 0.0);
    const cuda_Complex_d beta = make_cuDoubleComplex(0.0, 0.0);
    CHECK(cublasZgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_P, n, d_Q, n, &beta, d_Omega2, n));
}

void LayerEig_cu(cusolverDnHandle_t solver, cusolverDnParams_t params, cuda_Complex_d* d_Omega2, cuda_Complex_d* d_lambda2, cuda_Complex_d* d_W, 
                 void* d_work, size_t d_work_bytes, void* h_work, size_t h_work_bytes, int* d_info, int PQ)
{
    /*
    Function that solves the eigenvalue problem Omega2 W = W diag(lambda2) via cusolverDnXgeev, right eigenvectors only.
    d_Omega2 is overwritten. Xgeev is a hybrid CPU-GPU algorithm: it blocks the calling thread until it is done.
    The solver handle must already be bound to the worker's stream.
    */
    const int64_t n = 2 * static_cast<int64_t>(PQ);
    CHECK(cusolverDnXgeev(solver, params, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_VECTOR, n, CUDA_C_64F, d_Omega2, n,
                          CUDA_C_64F, d_lambda2, CUDA_C_64F, nullptr, n, CUDA_C_64F, d_W, n, CUDA_C_64F, 
                          d_work, d_work_bytes, h_work, h_work_bytes, d_info));
}

__global__ void LayerLambda(cuda_Complex_d* d_lambda, cuda_Complex_d* d_inv_lambda, int n)
{
    /*
    Kernel that computes lambda = sqrt(lambda2) and its inverse. 
    */
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;
    const cuda_Complex_d lambda = cuUnsignedSqrt(d_lambda[idx]);
    d_lambda[idx] = lambda;
    d_inv_lambda[idx] = ToCu(1.0 / ToCplx(lambda));
}

void LayerV_cu(cublasHandle_t blas, cuda_Complex_d* d_lambda, cuda_Complex_d* d_inv_lambda, const cuda_Complex_d* d_Q, 
               const cuda_Complex_d* d_W, cuda_Complex_d* d_tmp, cuda_Complex_d* d_V, int PQ, cudaStream_t stream)
{
    /*
    Function that computes first the sqrt and the inverse of lambda2, calling LayerLambda<<<>>>().
    Then the function computes V_i = Q_i W_i (1/lambda): Zdgmm scales the columns of W_i into d_tmp and then Zgemm multiplies by Q_i into d_V.
    cuBLAS handle must already be bound to the stream.
    */
    const int n = 2 * PQ;
    const int threads = 256;
    // sqrt and inverse of lambda2
    LayerLambda<<<(n + threads - 1) / threads, threads, 0, stream>>>(d_lambda, d_inv_lambda, n);
    CHECK(cudaGetLastError());
    // d_tmp = W_i diag(1/lambda)
    CHECK(cublasZdgmm(blas, CUBLAS_SIDE_RIGHT, n, n, d_W, n, d_inv_lambda, 1, d_tmp, n));
    // d_V = Q_i d_tmp
    const cuda_Complex_d alpha = make_cuDoubleComplex(1.0, 0.0);
    const cuda_Complex_d beta = make_cuDoubleComplex(0.0, 0.0);
    CHECK(cublasZgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_Q, n, d_tmp, n, &beta, d_V, n));
}

__global__ void SetV0Dense(cuda_Complex_d* d_M, const cuda_Complex_d* d_V0_cb, const cuda_Complex_d* d_V0_lb, const cuda_Complex_d* d_V0_ub, int PQ)
{
    /*
    Kernel that sets and expands the three bands of V0 (cb, lb, ub) into a dense 2PQ x 2PQ matrix M.
    One entry per thread, one thread for each matrix entry.
    */
    const int n = 2 * PQ;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n)
        return;
    const int c = idx / n;
    const int r = idx % n;
    cuda_Complex_d val = make_cuDoubleComplex(0.0, 0.0);
    if (r == c) // main diagonal
        val = d_V0_cb[r];
    else if (r == c + PQ) // lower band
        val = d_V0_lb[c];
    else if (c == r + PQ) // upper band
        val = d_V0_ub[r];
    d_M[idx] = val;
}