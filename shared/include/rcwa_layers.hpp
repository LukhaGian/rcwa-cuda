#pragma once

#ifdef __CUDACC__ // macro defined by nvcc during compilation of cuda code
#define RCWA_HD __host__ __device__
#else // standard cpp compiler
#define RCWA_HD // empty
#endif

#include <cstdlib> // for std::abort()
#include <vector>
#include <complex>
#include <cmath>
#include <algorithm>

using Real = double;
using Complex = std::complex<Real>;

// Material values per wavelength, flat: values[i * num_values + v]
struct ValueTable
{
    int num_values{};      // values per wavelength
    int num_wavelengths{};
    std::vector<Complex> values{}; // full table of values
};

enum ShapeType : int {SHAPE_UNIFORM, SHAPE_X, SHAPE_Y, 
                      SHAPE_TRIANGLE, SHAPE_TRIANGLE_SHIFTED, SHAPE_SQUARE};

// Generalized struct that describes the shape
struct ShapeDesc
{
    int type{SHAPE_UNIFORM};
    Real p0{0.0}; // shape parameters, for example x_shift, y_shift
    Real p1{0.0};
    Real p2{0.0}; 
    Real dx{0.0}; // compute once Lx / Nx -> no need to recompute for each thread call
    Real dy{0.0}; // compute once Ly / Ny
    int value_in{0}; // index into the per-wavelength value table
    int value_out{0};
};

RCWA_HD inline bool InsideShape(const ShapeDesc& s, int idx, int idy, int Nx, int Ny, Real Lx, Real Ly)
{
    /*
    Keep idx and idy as int, for simplicity
    */
    switch(s.type)
    {
        case SHAPE_UNIFORM:
            return true;
        case SHAPE_X:
            return (std::abs((idx + 0.5) * s.dx - Lx/2.0) <= 0.25);
        case SHAPE_Y:
            return (std::abs((idy + 0.5) * s.dy - Ly/2.0) <= 0.25);
        case SHAPE_TRIANGLE:
        {
            // s.p0 = w
            Real x = (idx + 0.5) * s.dx; // physical x coordinate
            Real y = (idy + 0.5) * s.dy;  // physical y coordinate
            Real y_rel = y - (Ly/2.0 - s.p0/2.0);
            return ((y_rel >= 0) && (y_rel <= s.p0) && (std::abs(x - (Lx/2.0)) <= (y_rel/2.0)));
        }
        case SHAPE_TRIANGLE_SHIFTED:
        {
            // s.p0 = w
            // s.p1 = x_shift
            // s.p2 = y_shift
            Real x = (idx + s.p1) * s.dx; // physical x coordinate
            Real y = (idy + s.p2) * s.dy;  // physical y coordinate
            Real y_rel = y - (Ly/2.0 - s.p0/2.0);
            return ((y_rel >= 0) && (y_rel <= s.p0) && (std::abs(x - (Lx/2.0)) <= (y_rel/2.0)));
        }
        case SHAPE_SQUARE:
            // s.p0 = half_size = std::min(Nx, Ny) / 4.0;
            return ((idy >= ((Ny/2.0) - s.p0)) && (idy < ((Ny/2.0) + s.p0)) && (idx >= ((Nx/2.0) - s.p0)) && (idx < ((Nx/2.0) + s.p0)));
        default:
            #ifdef __CUDA_ARCH__
                __trap();
            #else
                std::abort();
            #endif
            return false;
    }
}


namespace layer
{
    inline void build(const ShapeDesc& s, int Nx, int Ny, Real Lx, Real Ly, const Complex* values, Complex* out)
    {
        /*
        Function that fills one layer, row-major out[iy*Nx + ix] from its shape descriptor s.
        values points to one row of the ValueTable (ie, the wavelength being solved).
        out must hold Nx*Ny values (caller-owned buffer, which is reused across layers).
        Same logic as the GPU BuildLayers kernel.
        */
        for (int iy = 0; iy < Ny; ++iy)
        {
            for (int ix = 0; ix < Nx; ++ix)
                {
                    bool inside = InsideShape(s, ix, iy, Nx, Ny, Lx, Ly);
                    out[static_cast<size_t>(iy) * Nx + ix] = inside ? values[s.value_in] : values[s.value_out];
                }
        } 
    }
}