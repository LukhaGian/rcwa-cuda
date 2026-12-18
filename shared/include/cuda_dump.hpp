#pragma once
#include "rcwa_dump.hpp"   // dump::enabled, dump::Write
#include "rcwa_cuda.hpp"   // cuda_Complex_d
#include "cuda_check.hpp"  // CHECK
#include <cuda_runtime.h>
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace dump
{
    inline void WriteDevice(const std::string& name, const cuda_Complex_d* d_data,
                            std::int64_t rows, std::int64_t cols, cudaStream_t stream)
    {
        /*
        Function that copies one column-major device array to the host and writes it with dump::Write.
        The copy is enqueued on the worker's stream, so it runs after every kernel already enqueued there.
        Does nothing (no copy, no sync) unless this thread's switch is on.
        */
        if (!enabled)
            return;
        const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        std::vector<std::complex<double>> h_data(count); // pageable is fine: debug only
        CHECK(cudaMemcpyAsync(h_data.data(), d_data, count * sizeof(cuda_Complex_d),
                              cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream)); // h_data must be complete before writing
        Write(name, h_data.data(), rows, cols);
    }
}