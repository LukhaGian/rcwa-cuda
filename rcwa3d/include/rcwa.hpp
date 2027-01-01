#pragma once

#include "rcwa_layers.hpp"
#include "rcwa_dump.hpp" // dump::enabled, dump::Write, dump::Begin, dump::Prepare
#include "stage_clock.hpp"
#include <fftw3.h>
#include <iostream>
#include <cstdlib>
#include <vector>
#include <complex>
#include <Eigen/Dense>
#define _USE_MATH_DEFINES
#include <cmath>
#include <algorithm>
#include <memory>

using namespace std::complex_literals; // Enables the '1i' literal

using Matrix = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic>; // it is a complex matrix with dynamic size (by default column-major)
using Vector = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;
using Real_Matrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>; // real matrix
using Real_Vector = Eigen::Matrix<Real, Eigen::Dynamic, 1>; // real vector
using Vec_3d = Eigen::Matrix<Complex, 3, 1>; // 3d complex vector

// Buffer allocated with fftw_alloc_complex (SIMD-aligned) and freed with fftw_free when it goes out of scope
struct FftwFree { void operator()(Complex* p) const { fftw_free(p); } }; // functor that defines how to release a pointer to the buffer
using FftwBuffer = std::unique_ptr<Complex[], FftwFree>; // to release of the data the smart pointer is pointing at, call FftwFree
inline FftwBuffer MakeFftwBuffer(size_t n)
{
    /*
    Function that allocates n SIMD-aligned complex values with FFTW; freed automatically by FftwFree.
    The memory is uninitialized.
    */
    Complex* p = reinterpret_cast<Complex*>(fftw_alloc_complex(n)); // allocates n complex values, 16 bytes each, aligned for SIMD

    if (p == nullptr)
    {
        std::cerr << "MakeFftwBuffer: fftw_alloc_complex failed for " << n << " values" << '\n';
        std::abort();
    }
    return FftwBuffer(p);
}

namespace dump
{
    template <typename Derived>
    void WriteEigen(const std::string& name, const Eigen::MatrixBase<Derived>& m)
    {
        /*
        Function that writes any Eigen expression (matrix, vector, diagonal) with dump::Write.
        The expression is first copied into a column-major Matrix, because views such as
        V0.diagonal(PQ) are strided and have no contiguous data() to write.
        Does nothing (no copy) unless this thread's switch is on.
        */
        if (!enabled)
            return;
        const Matrix tmp = m; // contiguous column-major copy, a vector becomes rows x 1
        Write(name, tmp.data(), tmp.rows(), tmp.cols());
    }
}

// struct that defines the Device properties
struct Device 
{
    // grid resolution per layer
    int Nx{}; // spatial grid points along X axis (columns)
    int Ny{}; // spatial grid points along Y axis (rows)
    int num_layers{}; // number of layers M
    Real Lx{}; // unit cell dimension along X axis
    Real Ly{}; // unit cell dimension along Y axis
    // Geometry only
    std::vector<ShapeDesc> er_desc{};  // one descriptor per layer
    std::vector<ShapeDesc> ur_desc{};  
    std::vector<Real> t{};   // thickness per layer, size num_layers

    Device(int Nx_, int Ny_, int num_layers_, Real Lx_, Real Ly_, const std::vector<ShapeDesc>& er_desc_, 
        const std::vector<ShapeDesc>& ur_desc_, const std::vector<Real>& t_) 
        : Nx(Nx_), Ny(Ny_), num_layers(num_layers_), Lx(Lx_), Ly(Ly_), er_desc(er_desc_), ur_desc(ur_desc_), t(t_)
    {
    }
};

// struct that defines the Source properties
struct Source
{
    Real lambda0{}; // wavelength in vacuum
    Real k0{}; // wave number in vacuum = 2pi/lambda0
    Real theta{}; // polar angle of incidence
    Real phi{}; // azimuthal angle of incidence
    Real pte{}; // TE polarisation amplitude
    Real ptm{}; // TM polarisation amplitude

    Source(Real lambda0_, Real theta_, Real phi_, Real pte_, Real ptm_) 
    : lambda0(lambda0_), k0(2 * M_PI / lambda0_), theta(theta_), phi(phi_), pte(pte_), ptm(ptm_)
    {
    }
};

// struct that defines the RCWA simulation parameters
struct RCWAParams
{
    int Nx_harmonics{}; // number of harmonics along X axis
    int Ny_harmonics{}; // number of harmonics along Y axis
    Complex er_ref{}; // permittivity of reflection region (superstrate)
    Complex ur_ref{}; // permeability of reflection region
    Complex er_trn{}; // permittivity of transmission region (substrate)
    Complex ur_trn{}; // permeability of transmission region

    RCWAParams(int Nx_harmonics_, int Ny_harmonics_, Complex er_ref_, Complex ur_ref_, Complex er_trn_, Complex ur_trn_)
    : Nx_harmonics(Nx_harmonics_), Ny_harmonics(Ny_harmonics_), er_ref(er_ref_), ur_ref(ur_ref_), er_trn(er_trn_), ur_trn(ur_trn_)
    {
    }
};


// struct that defines the RCWA results, i.e. reflection and transmission
struct Results
{
    Real_Matrix R{}; // reflection coefficients for each diffraction order
    Real_Matrix T{}; // transmission coefficients for each diffraction order
    Real R_tot{}; // total reflection
    Real T_tot{}; // total transmission
    // Note: for energy conservation, R_tot + T_tot = 1

    Results(Real_Matrix R_, Real_Matrix T_, Real R_tot_, Real T_tot_)
    : R(R_), T(T_), R_tot(R_tot_), T_tot(T_tot_)
    {
    }
};


// struct that contains a Scattering Matrix
struct ScatteringMatrix
{
    // S-matrix blocks for each layer
    Matrix S11{}; // reflection from the left
    Matrix S12{}; // transmission from left to right
    Matrix S21{}; // transmission from right to left
    Matrix S22{}; // reflection from the right
    
    ScatteringMatrix(Matrix S11_, Matrix S12_, Matrix S21_, Matrix S22_)
    : S11(S11_), S12(S12_), S21(S21_), S22(S22_)
    {
    }
};


//Compute the Convolution matrices for each layer and each field (er, ur)
Matrix ConvMat(const Complex* grid, Complex* spec, fftw_plan plan, int Nx, int Ny, int Nx_harmonics, int Ny_harmonics);

// Compute Wave Vector Expansion, ie update k_inc, Kx, Ky, Kz_ref, Kz_trn
void ComputeWaveVectors(const Device& device, const Source& source, const RCWAParams& params, std::vector<Complex>& k_inc, Vector& Kx, Vector& Ky, Vector& Kz_ref, Vector& Kz_trn);

// Compute eigenmodes of Gap medium, ie compute W0 and V0 for the gap medium
void GapMedium(const Vector& Kx, const Vector& Ky, Matrix& W0, Matrix& V0);

// Initialize the Device Scattering Matrix, ie return the initial Scattering Matrix S_device
ScatteringMatrix SMatrixInit(int Nx_harmonics, int Ny_harmonics);

// Iteration per layer (build eigen value problem per layer), compute the S-matrix for each layer, and combine them using Redheffer product wrt S_device
ScatteringMatrix SMatrixLayer(const Matrix& erc, const Matrix& urc, Real thickness, const Source& source, const RCWAParams& params,
                              const Vector& Kx, const Vector& Ky, const Matrix& W0, const Matrix& V0, StageClock& clock, int layer);
// Compute Reflection Side Connection SMatrix, ie S_ref
ScatteringMatrix SMatrixReflection(const RCWAParams& params, const Vector& Kx, const Vector& Ky, Vector& Kz_ref, const Matrix& W0, const Matrix& V0, Matrix& W_ref);

// Compute Transmission Side Connection SMatrix, ie S_trn
ScatteringMatrix SMatrixTransmission(const RCWAParams& params, const Vector& Kx, const Vector& Ky, Vector& Kz_trn, const Matrix& W0, const Matrix& V0, Matrix& W_trn);

// Compute Mode coefficients of the Source
void ComputeSourceModeCoeff(const Source& source, const RCWAParams& params, const std::vector<Complex>& k_inc, const Matrix& W_ref, Vector& csrc);

// Compute Reflected and Transmitted Fields
void ComputeReflectedField(const RCWAParams& params, const ScatteringMatrix& S_global, const Vector& csrc, const Vector& Kx, const Vector& Ky, const Vector& Kz_ref, const Matrix& W_ref, Vector& r); // reflected field r
void ComputeTransmittedField(const RCWAParams& params, const ScatteringMatrix& S_global, const Vector& csrc, const Vector& Kx, const Vector& Ky, const Vector& Kz_trn, const Matrix& W_trn, Vector& t); // transmitted field t

// Compute Diffraction Efficiencies
Results ComputeDiffractionEfficiencies(const RCWAParams& params, const Vector& r, const Vector& t, const std::vector<Complex>& k_inc, const Vector& Kz_ref, const Vector& Kz_trn);

// Main RCWA Solver function
Results RCWASolveWavelength(const Device& device, const ValueTable& table, int i, const Source& source, const RCWAParams& params, fftw_plan plan, StageClock& clock);

// Utility functions
// ======================================================================================

// Redheffer Product A x B
ScatteringMatrix RedhefferProduct(const ScatteringMatrix& A, const ScatteringMatrix& B); 


inline Complex unsigned_sqrt(Complex z)
{
    /*
    Safe complex square root, it sanitises -0 imaginary part before sqrt
    to avoid branch cut issues from IEEE 754 signed zero
    */
    if (z.imag() == 0.0) z = Complex(z.real(), 0.0);
    return std::sqrt(z);
    
}


template<typename Derived>
inline auto unsigned_sqrt(const Eigen::EigenBase<Derived>& expr)
{
    /*
    Eigen expression version: it accepts Matrix, Vector, Array and lazy expressions.
    It returns an expression that computes the unsigned square root of each element in the input expression.
    */
    return expr.derived().unaryExpr([](Complex z) -> Complex {
        if (z.imag() == 0.0) z = Complex(z.real(), 0.0);
        return std::sqrt(z);
    });
}


// MeshGrid function, template
template <typename Scalar>
void MeshGrid(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& x, const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& y,
              Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& X, Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& Y)
{
    // Create meshgrid matrices X and Y from vectors x and y
    X = x.transpose().replicate(y.size(), 1);
    Y = y.replicate(1, x.size());
}

