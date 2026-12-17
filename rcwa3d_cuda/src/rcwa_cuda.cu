#include "rcwa_cuda.hpp"


__global__ void BuildLayers(const ShapeDesc* er_desc, const ShapeDesc* ur_desc, const cuda_Complex_d* values,
                            cuda_Complex_d* er, cuda_Complex_d* ur, int Nx, int Ny, Real Lx, Real Ly)
{
    /*
    Function that build all the layers of a device directly into the GPU's memory.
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


    int thread_per_block = 256;
    int shift_blocks = ((Nx / 2) * (Ny / 2) * num_layers + thread_per_block - 1) / thread_per_block;
    int conv_blocks = (num_layers * PQ * PQ + thread_per_block - 1) / thread_per_block; // check what can be more optimal

    CHECK(cufftExecZ2Z(plan, d_er_ptr, d_er_ptr, CUFFT_FORWARD));
    NormalizeQuadShiftFFT<<<shift_blocks, thread_per_block, 0, stream>>>(d_er_ptr, Nx, Ny, num_layers); // 256 threads, 32 threads per warp --> 8 warps per block
    CHECK(cudaGetLastError());
    convMatAssembly<<<conv_blocks, thread_per_block, 0, stream>>>(d_er_ptr, d_erc_ptr, Nx, Ny, num_layers, Nx_harmonics, Ny_harmonics, Q, PQ);
    CHECK(cudaGetLastError());
    CHECK(cufftExecZ2Z(plan, d_ur_ptr, d_ur_ptr, CUFFT_FORWARD));
    NormalizeQuadShiftFFT<<<shift_blocks, thread_per_block, 0, stream>>>(d_ur_ptr, Nx, Ny, num_layers);
    CHECK(cudaGetLastError());
    convMatAssembly<<<conv_blocks, thread_per_block, 0, stream>>>(d_ur_ptr, d_urc_ptr, Nx, Ny, num_layers, Nx_harmonics, Ny_harmonics, Q, PQ);
    CHECK(cudaGetLastError());

}


__global__ void NormalizeQuadShiftFFT(cuda_Complex_d* data, int Nx, int Ny, int num_layers)
{
    /*
    Kernel that defines the normalization for the FFT data and swaps opposite FFT quadrants for each layer.
    NOTE: kernel logic follows row major layout, as cuFFT's standard.
    Memory coalescing should be acheived by keeping warps within rows (if Nx/2 is a multiple of warp size)
    */

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_Nx = Nx / 2;
    int half_Ny = Ny / 2;
    int elements_per_layer = half_Nx * half_Ny;
    int total_elements = elements_per_layer * num_layers;
    cuda_Real_d scale = 1.0 / static_cast<cuda_Real_d>(Nx * Ny); // Normalization factor for FFT

    if (idx < total_elements)
    {
        // Mapping (row-major): idx = layer * (half_Nx * half_Ny) + half_Nx * y + x
        int x = idx % half_Nx;
        int y = (idx / half_Nx) % half_Ny;
        int layer = idx / elements_per_layer;
        int layer_offset = layer * Nx * Ny;

        int q1 = layer_offset + y * Nx + x; // first quadrant location in row major layout
        int q2 = layer_offset + y * Nx + x + half_Nx; // second quadrant location in row major layout
        int q3 = layer_offset + (y + half_Ny) * Nx + x; // third quadrant location in row major layout
        int q4 = layer_offset + (y + half_Ny) * Nx + x + half_Nx; // fourth quadrant location in row major layout

        // swap the quadrants and adjust scaling
        cuda_Complex_d a = data[q1];
        cuda_Complex_d b = data[q4];
        data[q1] = make_cuDoubleComplex(b.x * scale, b.y * scale);
        data[q4] = make_cuDoubleComplex(a.x * scale, a.y * scale);
        a = data[q2];
        b = data[q3];
        data[q2] = make_cuDoubleComplex(b.x * scale, b.y * scale);
        data[q3] = make_cuDoubleComplex(a.x * scale, a.y * scale);
    }
}

__global__ void convMatAssembly(cuda_Complex_d* fft_data, cuda_Complex_d* conv_data, int Nx, int Ny, int num_layers, int Nx_harmonics, int Ny_harmonics, int Q, int PQ)
{

    /*
    Kernel that assembles the convolution matrix from the fft data.
    */
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = PQ * PQ * num_layers;

    if (out_idx < total) 
    {
        int layer = out_idx / (PQ * PQ);
        int within_layer = out_idx % (PQ * PQ);

        // conv_data is column-major: m varies fastest --> cast to column-major indexing for cuBLAS/cuSOLVER calls
        int n = within_layer / PQ;
        int m = within_layer % PQ;

        int px_m = m / Q - Nx_harmonics;
        int py_m = m % Q - Ny_harmonics;
        int px_n = n / Q - Nx_harmonics;
        int py_n = n % Q - Ny_harmonics;

        int kx = (Nx / 2) + px_m - px_n;
        int ky = (Ny / 2) + py_m - py_n;

        if (kx >= 0 && kx < Nx && ky >= 0 && ky < Ny) 
            conv_data[out_idx] = fft_data[layer * Nx * Ny + ky * Nx + kx];
        else
            conv_data[out_idx] = make_cuDoubleComplex(0.0, 0.0);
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
                  cuda_Complex_d* d_K_x, cuda_Complex_d* d_K_y, cuda_Complex_d* d_K_z, int PQ, cudaStream_t stream)
{
    /*
    Function that computes the eigenmodes of the Gap Medium. 
    */
    const int GM_blocks = (PQ + 255) / 256;
    GapMedium<<<GM_blocks, 256, 0, stream>>>(d_V0_cb, d_V0_lb, d_V0_ub, d_K_x, d_K_y, d_K_z, PQ);
    CHECK(cudaGetLastError());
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
    cuda::std::complex<Real> z_v(z.x, z.y);
    z_v = cuda::std::sqrt(z_v); // sqrt for complex
    return make_cuDoubleComplex(z_v.real(), z_v.imag());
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
                          cuda_Complex_d* d_K_x, cuda_Complex_d* d_K_y, cuda_Complex_d* d_K_z, int PQ)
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