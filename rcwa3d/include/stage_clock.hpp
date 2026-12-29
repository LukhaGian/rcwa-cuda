#pragma once

#include <array>
#include <chrono>

// Stages timed in RCWASolveWavelength, in pipeline order. The GPU enum takes the same names as the port reaches them.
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
inline constexpr int STAGE_END = -1; // closing mark: ends the running stage, starts none

using StageTimes = std::array<double, NUM_STAGES>; // ms per stage

// Host counterpart of the GPU StageTimer: same Mark semantics, measured with steady_clock
struct StageClock
{
    StageTimes ms{}; // time per stage for the current wavelength
    int current{STAGE_END}; // stage started by the last mark
    std::chrono::steady_clock::time_point last{}; // time of the last mark
};

inline void Mark(StageClock& c, int stage)
{
    /*
    Function that ends the running stage, adding its time, and starts stage (STAGE_END starts none).
    */
    const auto now = std::chrono::steady_clock::now();
    if (c.current != STAGE_END)
        c.ms[c.current] += std::chrono::duration<double, std::milli>(now - c.last).count();
    c.current = stage;
    c.last = now;
}