#pragma once

#include "cuda_check.hpp" // CHECK
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <array>

// Stages timed in SolveWavelength, in pipeline order.
enum Stage : int
{
    STAGE_BUILD_LAYERS,
    STAGE_CONV_MAT,
    STAGE_WAVE_VECTOR,
    STAGE_GAP_MEDIUM,
    STAGE_LAYER_EIG,
    STAGE_LAYER_SMATRIX,
    STAGE_REDHEFFER,
    STAGE_REF_TRN,
    STAGE_FIELDS,
    NUM_STAGES
};

inline constexpr const char* stage_names[NUM_STAGES] = {"build_layers", "conv_mat", "wave_vector", "gap_medium",
                                                        "layer_eig", "layer_smatrix", "redheffer", "ref_trn", "fields"};
inline constexpr int STAGE_END = -1; // closing mark: ends the previous stage, starts none

// Per-worker stage timer: one cudaEvent per mark, read back after the wavelength's sync
struct StageTimer
{
    std::vector<cudaEvent_t> events; // pool, created on the worker's GPU
    std::vector<int> stage_of; // stage started at each mark (STAGE_END for the closing one)
    int num_marks{0}; // marks recorded for the current wavelength
    std::array<double, NUM_STAGES> stage_ms{}; // GPU time per stage, summed over the timed wavelengths
    double wall_ms{0.0}; // host wall time, summed over the timed wavelengths
    int num_timed{0}; // no. of wavelengths in the sums
};

inline void CreateTimer(StageTimer& t, int max_marks)
{
    /*
    Function that creates the event pool. Events belong to the current device: call after cudaSetDevice.
    */
    t.events.resize(max_marks);
    t.stage_of.resize(max_marks);
    for (cudaEvent_t& e : t.events)
        CHECK(cudaEventCreate(&e));
}

inline void DestroyTimer(StageTimer& t)
{
    /*
    Function that destroys the event pool and resets the timer. The stream must be idle.
    */
    for (cudaEvent_t& e : t.events)
        CHECK(cudaEventDestroy(e));
    t = StageTimer{};
}

inline void Mark(StageTimer& t, int stage, cudaStream_t stream)
{
    /*
    Function that records the start of a stage on the stream (STAGE_END closes the last one).
    Asynchronous: the timestamp is taken when the stream reaches this point.
    */
    if (t.num_marks >= static_cast<int>(t.events.size()))
    {
        std::fprintf(stderr, "StageTimer: more than %zu marks, enlarge the pool in InitWorker\n", t.events.size());
        std::abort();
    }
    CHECK(cudaEventRecord(t.events[t.num_marks], stream));
    t.stage_of[t.num_marks] = stage;
    ++t.num_marks;
}

inline void Collect(StageTimer& t, double wall_ms, bool accumulate)
{
    /*
    Function that adds each interval between consecutive marks to the stage that started it, plus the wall time.
    Call after the stream is synchronized, for every wavelength: it also resets the marks.
    */
    if (accumulate)
    {
        for (int k = 1; k < t.num_marks; ++k)
        {
            const int stage = t.stage_of[k - 1];
            if (stage == STAGE_END)
                continue; // nothing is timed after a closing mark
            float ms = 0.0f;
            CHECK(cudaEventElapsedTime(&ms, t.events[k - 1], t.events[k]));
            t.stage_ms[stage] += ms;
        }
        t.wall_ms += wall_ms;
        ++t.num_timed;
    }
    t.num_marks = 0;
}