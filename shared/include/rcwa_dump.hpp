#pragma once

#include <complex>
#include <cstdint> // fixed width integer types (indep on compiler --> for fixed file writing) for std::int64_t
#include <cstdio> // C standard io lib, also defines std::size_t
#include <cstdlib> // std::abort
#include <string>
#include <filesystem> // C++17

namespace dump
{
    // Build tag in file names, chosen at compile time (same pattern as RCWA_HD)
    #ifdef __CUDACC__
        inline constexpr const char* tag = "gpu";
    #else
        inline constexpr const char* tag = "cpu";
    #endif

    // Per-thread switch: on only while this thread solves the debug wavelength
    // inline, one variable across all files
    inline thread_local bool enabled = false; // thread_local is a cpp keyword that gives a variable copy for the thread, and it is destroyed when the tread ends
    inline thread_local int wavelength = -1;

    inline void Prepare()
    {
        /*
        Function that creates the dump folder. Called once in main, before any threads start.
        */
        std::filesystem::create_directories("dump");
    }

    inline void Begin(bool on, int i)
    {
        /*
        Function that turns dumping on or off for the wavelength this thread is about to solve.
        */
        enabled = on;
        wavelength = i;
    }

    inline void Write(const std::string& name, const std::complex<double>* data, std::int64_t rows, std::int64_t cols)
    {
        /*
        Function that writes one column-major array to dump/{tag}_w{i}_{name}.bin
        File layout: std::int64_t rows, std::int64_t cols, then rows*cols complex<double>.
        Does nothing unless this thread's switch is on.
        */
        if (!enabled)
            return;
        const std::string path = std::string("dump/") + tag + "_w" + std::to_string(wavelength) + "_" + name + ".bin";
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr)
        {
            std::fprintf(stderr, "dump: cannot open %s\n", path.c_str());
            std::abort();
        }
        const std::int64_t header[2] = {rows, cols};
        const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const bool ok = std::fwrite(header, sizeof(std::int64_t), 2, f) == 2 &&
                        std::fwrite(data, sizeof(std::complex<double>), count, f) == count;
        std::fclose(f);
        if (!ok)
        {
            std::fprintf(stderr, "dump: write failed for %s\n", path.c_str());
            std::abort();
        }
    }
}