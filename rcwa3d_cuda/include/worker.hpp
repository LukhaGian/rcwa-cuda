#pragma once

#include "rcwa_cuda.hpp"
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

// struct that defines one worker: a host thread drives one stream with its own handles and buffers on one GPU
struct StreamWorker
{
    WorkerSizes sizes{}; // set in InitWorker, fixed for the worker's lifetime
    int gpu{}; // worker's assigned GPU
    int num_solved{0}; // no. of wavelengths solved by the worker
    bool debug{false}; // debug flag. true: InitWorker allocates the h_* debug buffers and RunWorker may fill them
    cudaStream_t stream{};
    cufftHandle plan{}; // bound to stream in InitWorker
    cublasHandle_t blas{}; // bound to stream in InitWorker
    cusolverDnHandle_t solver{}; // bound to stream in InitWorker
    // byte sizes
    size_t fft_bytes{}; // Nx * Ny * num_layers cuda_Complex_d values
    size_t convMat_bytes{}; // PQ * PQ * num_layers cuda_Complex_d values
    size_t wave_vector_bytes{}; // PQ cuda_Complex_d values
    size_t S_block_bytes{}; // 2PQ * 2PQ cuda_Complex_d values (one S-matrix block)
    // pinned host buffers
    cuda_Complex_d* h_erc{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_urc{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_K_x{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_K_y{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_K_z{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_K_z_ref{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_K_z_trn{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_V0_cb{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_V0_lb{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_V0_ub{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_S11_acc{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_S21_acc{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_S11_layer{}; // testing only: nullptr unless debug flag
    cuda_Complex_d* h_S12_layer{}; // testing only: nullptr unless debug flag
    int debug_wavelength{-1}; // index of the wavelength stored in the h_* debug buffers
    // device work buffers
    cuda_Complex_d* d_er{};
    cuda_Complex_d* d_ur{};
    cuda_Complex_d* d_erc{};
    cuda_Complex_d* d_urc{};
    cuda_Complex_d* d_K_x{}; // wave vectors
    cuda_Complex_d* d_K_y{};
    cuda_Complex_d* d_K_z{};
    cuda_Complex_d* d_K_z_ref{};
    cuda_Complex_d* d_K_z_trn{};
    cuda_Complex_d* d_V0_cb{}; // main bandwidth diagonal of banded V0 matrix
    cuda_Complex_d* d_V0_lb{}; // lower bandwidth diagonal of banded V0 matrix
    cuda_Complex_d* d_V0_ub{}; // upper bandwidth diagonal of banded V0 matrix
    cuda_Complex_d* d_S11_acc{}; // S11 accumulated S-matrix
    cuda_Complex_d* d_S21_acc{}; // S21 accumulated S-matrix
    cuda_Complex_d* d_S11_layer{}; // S11 S-matrix per layer
    cuda_Complex_d* d_S12_layer{}; // S12 S-matrix per layer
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