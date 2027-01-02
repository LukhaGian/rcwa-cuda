#pragma once

#include "rcwa_cuda.hpp"
#include "stage_timer.hpp"
#include <atomic> // thread-safe atomic operations

// struct that defines what a worker is bound to: dimensions and capacities, no geometry or materials
struct WorkerSizes
{
    int Nx{};
    int Ny{};
    int num_layers{};
    int Nx_harmonics{};
    int Ny_harmonics{};
    int max_values{}; // value maximum table capacity: columns -> max allocation
    int max_wavelengths{}; // value maximum table capacity: rows -> max allocation

    WorkerSizes()
    {
    }
    WorkerSizes(int Nx_, int Ny_, int num_layers_, int Nx_harmonics_, 
            int Ny_harmonics_, int max_values_, int max_wavelengths_)
            : Nx(Nx_), Ny(Ny_), num_layers(num_layers_), Nx_harmonics(Nx_harmonics_),
                Ny_harmonics(Ny_harmonics_), max_values(max_values_), max_wavelengths(max_wavelengths_)
    {
    }
};

// cuSolver info slots of one layer, in call order: slot of a call = layer * INFO_PER_LAYER + its entry
enum InfoSlot : int
{
    INFO_GETRF_ER,
    INFO_GETRS_ER,
    INFO_GETRF_UR,
    INFO_GETRS_UR,
    INFO_GEEV,
    INFO_GETRF_W,
    INFO_GETRS_W,
    INFO_GETRF_V,
    INFO_GETRS_V,
    INFO_PER_LAYER // keep last
};

inline constexpr const char* info_names[INFO_PER_LAYER] = {"getrf(erc)", "getrs(erc)", "getrf(urc)", "getrs(urc)", 
                                                           "geev", "getrf(W)", "getrs(W)", "getrf(V)", "getrs(V)"};

// struct that defines one worker: a host thread drives one stream with its own handles and buffers on one GPU
struct StreamWorker
{
    WorkerSizes sizes{}; // set in InitWorker, fixed for the worker's lifetime
    int gpu{}; // worker's assigned GPU
    int num_solved{0}; // no. of wavelengths solved by the worker
    bool debug{false}; // debug flag. true: RunWorker turns the dumps on for debug_target
    cudaStream_t stream{};
    cufftHandle plan{}; // bound to stream in InitWorker
    cublasHandle_t blas{}; // bound to stream in InitWorker
    cusolverDnHandle_t solver{}; // bound to stream in InitWorker
    cusolverDnParams_t solver_params{}; // needed by the cusolverDnX API, created in InitWorker
    StageTimer timer{};
    // byte sizes
    size_t fft_bytes{}; // Nx * Ny * num_layers cuda_Complex_d values
    size_t convMat_bytes{}; // PQ * PQ * num_layers cuda_Complex_d values
    size_t wave_vector_bytes{}; // PQ cuda_Complex_d values
    size_t S_block_bytes{}; // 2PQ * 2PQ cuda_Complex_d values (one S-matrix block)
    size_t conv_layer_bytes{}; // PQ * PQ cuda_Complex_d values (one layer's conv matrix)
    size_t ipiv_bytes{}; // PQ int64_t values (LU pivots) 
    size_t lambda2_bytes{}; // 2PQ cuda_Complex_d values
    size_t d_solver_work_bytes{}; // max over all cuSolver calls (getrf first, geev later)
    size_t h_solver_work_bytes{};
    /*
    device work buffers
    */
    cuda_Complex_d* d_er{}; // device layers
    cuda_Complex_d* d_ur{};
    cuda_Complex_d* d_erc{}; // convolution matrices
    cuda_Complex_d* d_urc{};
    cuda_Complex_d* d_K_x{}; // wave vectors
    cuda_Complex_d* d_K_y{};
    cuda_Complex_d* d_K_z{};
    cuda_Complex_d* d_K_z_ref{};
    cuda_Complex_d* d_K_z_trn{};
    cuda_Complex_d* d_V0_cb{}; // main bandwidth diagonal of banded V0 matrix (central)
    cuda_Complex_d* d_V0_lb{}; // lower bandwidth diagonal of banded V0 matrix (lower)
    cuda_Complex_d* d_V0_ub{}; // upper bandwidth diagonal of banded V0 matrix (upper)
    cuda_Complex_d* d_S11_acc{}; // S11 accumulated S-matrix
    cuda_Complex_d* d_S21_acc{}; // S21 accumulated S-matrix
    cuda_Complex_d* d_S11_layer{}; // S11 S-matrix per layer
    cuda_Complex_d* d_S12_layer{}; // S12 S-matrix per layer
    // layer eigenproblem
    cuda_Complex_d* d_conv_lu{}; // copy of one layer's erc or urc and overwritten in place by its LU factorization (via getrf)
    cuda_Complex_d* d_conv_inv{}; // inverse of erc (then urc) of the working layer (via getrs, using I as the rhs)
    int64_t* d_ipiv{}; // LU pivots for d_conv_lu (PQ values) and d_W_i and d_V_i (2PQ values), 2PQ values allocated (64-bit cuSolverDnX API)
    cuda_Complex_d* d_P_i{}; // 2PQ x 2PQ (S_block_bytes)
    cuda_Complex_d* d_Q_i{}; // 2PQ x 2PQ (S_block_bytes)
    cuda_Complex_d* d_Omega2{}; // P_i Q_i, 2PQ x 2PQ (overwritten by geev)
    cuda_Complex_d* d_lambda2{}; // 2PQ eigenvalues of Omega2
    cuda_Complex_d* d_W_i{}; // 2PQ x 2PQ eigenvectors of Omega2
    // cuSolver: one workspace shared by every cuSolver calls of a worker (running in order in one stream --> they can share the workspace, no clash)
    void* d_solver_work{}; // work buffer for device
    void* h_solver_work{}; // work buffer for host (pinned, cudaMallocHost) --> to avoid sync we copy to host at the end of a complete simulation
    int num_info{}; // INFO_PER_LAYER * num_layers slots in d_info and in h_info
    int* d_info{}; // one slot per solver call of a wavelength
    int* h_info{}; // pinned copy, checked after the per-wavelength sync
    // eigenmodes of layer
    cuda_Complex_d* d_inv_lambda{}; // 2PQ 1/lambda, with lambda = sqrt(lambda2)
    // shape descriptors in device, allocated by capacity in InitWorker, filled by RunWorker
    ShapeDesc* d_er_desc{};
    ShapeDesc* d_ur_desc{};
    // source values in source, allocated by capacity in InitWorker, filled by RunWorker
    cuda_Complex_d* d_values{}; // whole value table, row i = wavelength i
    // loaded table
    int num_values{}; // no. columns of the loaded table (current when calling RunWorker, <= sizes.max_values), row stride of d_val
    int num_wavelengths{}; // no. rows of the loaded table (current when calling RunWorker, <= sizes.max_wavelengths))
};

// Sizes of a problem, to initialize workers that can solve it
WorkerSizes MakeSizes(const Device& device, const RCWAParams& params, const ValueTable& table);

// Initialize the worker -> it depends only on the sizes
void InitWorker(StreamWorker& w, int gpu, const WorkerSizes& sizes, bool debug);

// Run the worker: load the problem into the worker, then solve wavelengths from the shared counter
void RunWorker(StreamWorker& w, const Device& device, const ValueTable& table, const Source& source, const RCWAParams& params, std::atomic<int>& next_wavelength, int debug_target);

// Destroy the worker
void DestroyWorker(StreamWorker& w);