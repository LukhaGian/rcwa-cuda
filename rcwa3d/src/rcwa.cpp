#include "rcwa.hpp"
#include <fftw3.h>
#include <iostream>
#include <cstdlib>

Matrix ConvMat(const Complex* grid, Complex* spec, fftw_plan plan, int Nx, int Ny, int Nx_harmonics, int Ny_harmonics)
{                 
    /*
    Function that returns the PQ x PQ convolution matrix of one layer.
    field is row-major (Ny rows, Nx columns): grid[iy*Nx + ix].
    One 2D FFT (FFTW) runs directly on the row-major data. The Toeplitz assembly
    then reads the unshifted spectrum with wrap-around indices, so there is no fftshift and no
    full-grid normalization: only the PQ x PQ entries actually used are scaled.
    */

    // 2D forward FFT with FFTW, row-major in and out: n0 = Ny rows (slow), n1 = Nx columns (fast)
    // grid: one layer, row-major Ny x Nx. spec: caller's workspace for the spectrum, same size.
    // plan was created once in main; fftw_execute_dft runs it on these arrays and is thread-safe.
    fftw_execute_dft(plan, reinterpret_cast<fftw_complex*>(const_cast<Complex*>(grid)),
                     reinterpret_cast<fftw_complex*>(spec));

    const Real scale = 1.0 / (static_cast<Real>(Nx) * Ny); // FFT normalization, applied per used entry
    const int half_Nx = Nx / 2; // Nx and Ny must be even
    const int half_Ny = Ny / 2;

    // Toeplitz matrix assembly of size PQ x PQ
    const int P = 2 * Nx_harmonics + 1;
    const int Q = 2 * Ny_harmonics + 1;
    const int PQ = P * Q;
    Matrix C = Matrix::Zero(PQ, PQ);

    for (int n = 0; n < PQ; ++n) // C is column-major: n outer, m inner
    {
        const int px_n = n / Q - Nx_harmonics; // x is SLOW index
        const int py_n = n % Q - Ny_harmonics; // y is FAST index
        for (int m = 0; m < PQ; ++m)
        {
            const int dx = (m / Q - Nx_harmonics) - px_n; // harmonic difference along x
            const int dy = (m % Q - Ny_harmonics) - py_n; // harmonic difference along y
            if (dx >= -half_Nx && dx < half_Nx && dy >= -half_Ny && dy < half_Ny) // same truncation as before
            {
                const int kx = (dx < 0) ? dx + Nx : dx; // unshifted index of frequency dx
                const int ky = (dy < 0) ? dy + Ny : dy;
                C(m, n) = spec[static_cast<size_t>(ky) * Nx + kx] * scale;
            }
        }
    }
    return C;
}


void ComputeWaveVectors(const Device& device, const Source& source, const RCWAParams& params, std::vector<Complex>& k_inc, Vector& Kx, Vector& Ky, Vector& Kz_ref, Vector& Kz_trn)
{
    /*
    Function that computes the Wave Vector Expansion.
    */
    // incidence vector calculation
    Complex n_inc = std::sqrt(params.er_ref * params.ur_ref); // refractive index, support for non lossless materials
    Real sin_theta = std::sin(source.theta);
    Real cos_theta = std::cos(source.theta);
    Real sin_phi = std::sin(source.phi);
    Real cos_phi = std::cos(source.phi);
    k_inc[0] = n_inc * sin_theta * cos_phi;
    k_inc[1] = n_inc * sin_theta * sin_phi;
    k_inc[2] = n_inc * cos_theta;

    // Wave vector components
    Vector k_x_tilde = Vector::LinSpaced(2*params.Nx_harmonics + 1, -params.Nx_harmonics, params.Nx_harmonics);
    Vector k_y_tilde = Vector::LinSpaced(2*params.Ny_harmonics + 1, -params.Ny_harmonics, params.Ny_harmonics);
    k_x_tilde *= -(source.lambda0 / device.Lx);
    k_x_tilde.array() += k_inc[0];
    k_y_tilde *= -(source.lambda0 / device.Ly);
    k_y_tilde.array() += k_inc[1];

    Matrix Kx_tilde = Matrix::Zero(k_y_tilde.size(), k_x_tilde.size());
    Matrix Ky_tilde = Matrix::Zero(k_y_tilde.size(), k_x_tilde.size());
    MeshGrid(k_x_tilde, k_y_tilde, Kx_tilde, Ky_tilde);

    /*
    Longitudinal vector components in the reflection and transmission region.
    Sign convention: e^{-jkz} for forward propagating waves
    --> k_z_ref: Re < 0 for propagating, Im > 0 for evanescent
    custom correct branch of sqrt enforced via unsigned_sqrt
    */
    Matrix k_z_ref = -(unsigned_sqrt(std::conj(params.ur_ref) * std::conj(params.er_ref) - Kx_tilde.array().square() - Ky_tilde.array().square()).conjugate());
    Matrix k_z_trn = unsigned_sqrt(std::conj(params.ur_trn) * std::conj(params.er_trn) - Kx_tilde.array().square() - Ky_tilde.array().square()).conjugate();

    Kx = Kx_tilde.reshaped();
    Ky = Ky_tilde.reshaped();
    Kz_ref = k_z_ref.reshaped();
    Kz_trn = k_z_trn.reshaped();
    // NOTE: REMEMBER TO USE THE VECTORS Kx, Ky, Kz_ref AND Kz_trn WITH THE CALL .asDiagonal() (used as diagonal matrices)
}


void GapMedium(const Vector& Kx, const Vector& Ky, Matrix& W0, Matrix& V0)
{
    /*
    Compute Eigenmodes of the Gap medium.
    */
    Vector Kz = unsigned_sqrt(1.0 - Kx.array().square() - Ky.array().square()).conjugate();
    int block_size = Kz.size();
    Vector Kx_Ky = Kx.array() * Ky.array();

    Vector top_right = 1.0 - Kx.array().square();
    Vector bottom_left = Ky.array().square() - 1.0;

    Matrix Q = Matrix::Zero(2*block_size, 2*block_size);
    Q.block(0, 0, block_size, block_size) = Kx_Ky.asDiagonal();
    Q.block(0, block_size, block_size, block_size) = top_right.asDiagonal();
    Q.block(block_size, 0, block_size, block_size) = bottom_left.asDiagonal();
    Q.block(block_size, block_size, block_size, block_size) = (- Kx_Ky).asDiagonal();

    W0 = Matrix::Identity(2*block_size, 2*block_size);

    Vector lambda(2*block_size);
    lambda << 1i*Kz, 1i*Kz;

    // check if it's the best way to do this
    for (int j = 0; j < Q.cols(); ++j)
    {
        V0.col(j) = Q.col(j) / lambda(j); // potential division by 0...
    }
}


ScatteringMatrix SMatrixInit(int Nx_harmonics, int Ny_harmonics)
{
    /*
    Function that initialize the device Scattering matrix. The various components are interpreted as:
    S11 = 0 --> reflection at the first interface (init as zeros)
    S12 = I --> transmission in the forward direction
    S21 = I --> transmission in the backward direction
    S22 = 0 --> reflection at the last interface
    */
    int P = 2 * Nx_harmonics + 1;
    int Q = 2 * Ny_harmonics + 1;
    int PQ = P * Q;

    return ScatteringMatrix(Matrix::Zero(2*PQ, 2*PQ), Matrix::Identity(2*PQ, 2*PQ), Matrix::Identity(2*PQ, 2*PQ), Matrix::Zero(2*PQ, 2*PQ));
}



ScatteringMatrix SMatrixLayer(const Matrix& erc, const Matrix& urc, Real thickness, const Source& source, const RCWAParams& params,
                              const Vector& Kx, const Vector& Ky, const Matrix& W0, const Matrix& V0, StageClock& clock, int layer)
{
    /*
    Function that computes the layer scattering matrix for the given ith layer.
    */
    int P = 2 * params.Nx_harmonics + 1;
    int Q = 2 * params.Ny_harmonics + 1;
    int PQ = P * Q;
    // Build eigenvalue problem
    // P_i
    Matrix P_i = Matrix::Zero(2*PQ, 2*PQ);
    //                             TO BE SUBSTITUTED WITH NO BOUND CHECK [], faster
    //                                                  view of Kx creates a temporary full dense matrix ==> to be checked if it is the best way to do it
    auto erc_partialPivLu = erc.partialPivLu(); // do lu factorization only once
    Matrix erc_inv_Kx = erc_partialPivLu.solve(Kx.asDiagonal().toDenseMatrix()); // do lu factorization only once
    //std::cout << "erc_inv_Kx " << double((erc_inv_Kx.array() != 0.0).count()) / erc_inv_Kx.size() << '\n';
    Matrix erc_inv_Ky = erc_partialPivLu.solve(Ky.asDiagonal().toDenseMatrix());
    //std::cout << "erc_inv_Ky " << double((erc_inv_Ky.array() != 0.0).count()) / erc_inv_Ky.size() << '\n';
    // P_i
    P_i.block(0, 0, PQ, PQ) = Kx.asDiagonal() * erc_inv_Ky; // top left
    P_i.block(0, PQ, PQ, PQ) = urc - Kx.asDiagonal() * erc_inv_Kx; // top right
    P_i.block(PQ, 0, PQ, PQ) = Ky.asDiagonal() * erc_inv_Ky - urc; // bottom left
    P_i.block(PQ, PQ, PQ, PQ) = (-Ky).asDiagonal() * erc_inv_Kx; // bottom right
    //std::cout << "P_i " << double((P_i.array() != 0.0).count()) / P_i.size() << '\n';
    // Q_i
    Matrix Q_i = Matrix::Zero(2*PQ, 2*PQ);
    auto urc_partialPivLu = urc.partialPivLu(); // do lu factorization only once
    Matrix urc_inv_Kx = urc_partialPivLu.solve(Kx.asDiagonal().toDenseMatrix());
    Matrix urc_inv_Ky = urc_partialPivLu.solve(Ky.asDiagonal().toDenseMatrix());
    Q_i.block(0, 0, PQ, PQ) = Kx.asDiagonal() * urc_inv_Ky;
    Q_i.block(0, PQ, PQ, PQ) = erc - Kx.asDiagonal() * urc_inv_Kx;
    Q_i.block(PQ, 0, PQ, PQ) = Ky.asDiagonal() * urc_inv_Ky - erc;
    Q_i.block(PQ, PQ, PQ, PQ) = (-Ky).asDiagonal() * urc_inv_Kx;
    dump::WriteEigen("P_l" + std::to_string(layer), P_i);
    dump::WriteEigen("Q_l" + std::to_string(layer), Q_i);

    Matrix Omega2 = P_i * Q_i;
    dump::WriteEigen("Omega2_l" + std::to_string(layer), Omega2);

    // solve eigenvalue problem Omega2 * x = lambda * x
    
    Mark(clock, STAGE_LAYER_EIG); // mark the time for eigenvalue solve
    // LAPACK zgeev (right eigenvectors only)
    const lapack_int n = 2 * PQ;
    Vector lambda2(n);
    Matrix W_i(n, n);
    Matrix VL(1, 1); // not referenced with jobvl = 'N'
    const lapack_int info = LAPACKE_zgeev(LAPACK_COL_MAJOR, 'N', 'V', n,
                                          reinterpret_cast<lapack_complex_double*>(Omega2.data()), n, // Omega2 is overwritten
                                          reinterpret_cast<lapack_complex_double*>(lambda2.data()),
                                          reinterpret_cast<lapack_complex_double*>(VL.data()), 1,
                                          reinterpret_cast<lapack_complex_double*>(W_i.data()), n);
    if (info != 0) abort();
    dump::WriteEigen("lambda2_l" + std::to_string(layer), lambda2);
    dump::WriteEigen("W_l" + std::to_string(layer), W_i);
    Mark(clock, STAGE_LAYER_SMATRIX); // subsequent operations are part of SMatrix, not Eigen solve
    
    auto lambda = unsigned_sqrt(lambda2.array()); // custom correct branch of sqrt enforced via unsigned_sqrt

    Matrix V_i = Q_i * W_i;
    for (int j = 0; j < V_i.cols(); ++j)
    {
        V_i.col(j) /= lambda(j); // potential division by 0...
    }
    dump::WriteEigen("lambda_l" + std::to_string(layer), lambda.matrix()); // lambda is an Array expression: .matrix() for WriteEigen
    dump::WriteEigen("V_l" + std::to_string(layer), V_i);

    Matrix W_i_inv_W0 = W_i.partialPivLu().solve(W0);
    Matrix V_i_inv_V0 = V_i.partialPivLu().solve(V0);
    Matrix A_i0 = W_i_inv_W0  + V_i_inv_V0;
    Matrix B_i0 = W_i_inv_W0 - V_i_inv_V0;
    Matrix X_i = (-source.k0 * thickness * lambda).exp().matrix().asDiagonal(); // Matrix Exponential, THIS IS A FULL MATRIX --> INEFFICIENT

    // Assemble S matrix
    // Potentially inefficient, check if there is a better way to do this
    auto A_i0_lu = A_i0.partialPivLu();
    Matrix A_i0_X_i = A_i0_lu.solve(X_i);
    Matrix mid_Mat = A_i0 - X_i * B_i0 * A_i0_X_i * B_i0;
    auto partial_prod_lu = mid_Mat.partialPivLu();
    Matrix S11 = partial_prod_lu.solve(X_i * B_i0 * A_i0_X_i * A_i0 - B_i0);
    Matrix S12 = partial_prod_lu.solve(X_i) * (A_i0 - B_i0 * A_i0_lu.solve(B_i0));

    return ScatteringMatrix(S11, S12, S12, S11);
}

ScatteringMatrix SMatrixReflection(const RCWAParams& params, const Vector& Kx, const Vector& Ky, Vector& Kz_ref, const Matrix& W0, const Matrix& V0, Matrix& W_ref)
{
    /*
    Function that computes the Reflection side Connection S-Matrix
    */
    int block_size = Kz_ref.size();
    Vector Kx_Ky = Kx.array() * Ky.array(); // since Kx and Ky are both diagonal matrices, Kx * Ky = Ky * Kx
    Vector top_right = params.ur_ref * params.er_ref - Kx.array().square();
    Vector bottom_left = Ky.array().square() - params.ur_ref * params.er_ref;

    Matrix Q_ref(2*block_size, 2*block_size);
    Q_ref.block(0, 0, block_size, block_size) = Kx_Ky.asDiagonal();
    Q_ref.block(0, block_size, block_size, block_size) = top_right.asDiagonal();
    Q_ref.block(block_size, 0, block_size, block_size) = bottom_left.asDiagonal();
    Q_ref.block(block_size, block_size, block_size, block_size) = (- Kx_Ky).asDiagonal(); // see comment above
    Q_ref /= params.ur_ref;
    //std::cout << "Q_ref " << double((Q_ref.array() != 0.0).count()) / Q_ref.size() << '\n';

    W_ref = Matrix::Identity(2*block_size, 2*block_size);

    Vector lambda_ref(2*block_size);
    lambda_ref << -1i * Kz_ref, -1i * Kz_ref;

    Matrix V_ref(2*block_size, 2*block_size);
   
    for (int j = 0; j < Q_ref.cols(); ++j)
    {
        V_ref.col(j) = Q_ref.col(j) / lambda_ref(j); // potential division by 0...
    }

    Matrix W0_inv_W_ref = W0.partialPivLu().solve(W_ref);
    Matrix V0_inv_V_ref = V0.partialPivLu().solve(V_ref);
    Matrix A_i1 = W0_inv_W_ref + V0_inv_V_ref;
    Matrix B_i1 = W0_inv_W_ref - V0_inv_V_ref;

    Matrix A_i1_inv_B_i1 = A_i1.partialPivLu().solve(B_i1);

    Matrix S11 = - A_i1_inv_B_i1;
    Matrix S12 = A_i1.partialPivLu().solve(2 * Matrix::Identity(A_i1.rows(), A_i1.cols()));
    Matrix S21 = 0.5 * (A_i1 - B_i1 * A_i1_inv_B_i1);
    Matrix S22 = (A_i1.transpose().partialPivLu().solve(B_i1.transpose())).transpose();

    return ScatteringMatrix(S11, S12, S21, S22);
}


ScatteringMatrix SMatrixTransmission(const RCWAParams& params, const Vector& Kx, const Vector& Ky, Vector& Kz_trn, const Matrix& W0, const Matrix& V0, Matrix& W_trn)
{
    /*
    Function that computes the Transmission side Connection S-Matrix.
    */
    int block_size = Kz_trn.size();
    Vector Kx_Ky = Kx.array() * Ky.array(); // since Kx and Ky are both diagonal, Kx * Ky = Ky * Kx
    Vector top_right = params.ur_trn * params.er_trn - Kx.array().square();
    Vector bottom_left = Ky.array().square() - params.ur_trn * params.er_trn;

    Matrix Q_trn(2*block_size, 2*block_size);
    Q_trn.block(0, 0, block_size, block_size) = Kx_Ky.asDiagonal();
    Q_trn.block(0, block_size, block_size, block_size) = top_right.asDiagonal();
    Q_trn.block(block_size, 0, block_size, block_size) = bottom_left.asDiagonal();
    Q_trn.block(block_size, block_size, block_size, block_size) = (- Kx_Ky).asDiagonal(); // see comment above
    Q_trn /= params.ur_trn;
    //std::cout << "Q_trn " << double((Q_trn.array() != 0.0).count()) / Q_trn.size() << '\n';
    
    W_trn = Matrix::Identity(2*block_size, 2*block_size);

    Vector lambda_trn(2*block_size);
    lambda_trn << 1i * Kz_trn, 1i * Kz_trn;

    Matrix V_trn(2*block_size, 2*block_size);
   
    for (int j = 0; j < Q_trn.cols(); ++j)
    {
        V_trn.col(j) = Q_trn.col(j) / lambda_trn(j); // potential division by 0...
    }

    Matrix W0_inv_W_trn = W0.partialPivLu().solve(W_trn);
    Matrix V0_inv_V_trn = V0.partialPivLu().solve(V_trn);
    Matrix A_i2 = W0_inv_W_trn + V0_inv_V_trn;
    Matrix B_i2 = W0_inv_W_trn - V0_inv_V_trn;

    Matrix A_i2_inv_B_i2 = A_i2.partialPivLu().solve(B_i2);

    Matrix S11 = (A_i2.transpose().partialPivLu().solve(B_i2.transpose())).transpose();
    Matrix S12 = 0.5 * (A_i2 - B_i2 * A_i2_inv_B_i2);
    Matrix S21 = A_i2.partialPivLu().solve(2 * Matrix::Identity(A_i2.rows(), A_i2.cols()));
    Matrix S22 = - A_i2_inv_B_i2;

    return ScatteringMatrix(S11, S12, S21, S22);
}


void ComputeSourceModeCoeff(const Source& source, const RCWAParams& params, const std::vector<Complex>& k_inc, const Matrix& W_ref, Vector& csrc)
{
    /*
    Function that computes the Source parameters and the mode coefficents of the source, csrc
    */
    // Compute directions of TE and TM polarization
    // a_TE = (n x k_inc) / |n x k_inc|,
    // a_TM = (k_inc x a_TE) / |k_inc x a_TE|,
    // where n = a_z = (0, 0, 1).
    // In general, a x b = (a_1*b_2 - a_2*b_1, a_2*b0 - a_0*b_2, a_0*b_1 - a_1*b_0) , with z = (z_0, z_1, z_2).
    Vec_3d a_TE{}; // 0 initialization via brace initialization

    if (std::abs(source.theta) < 1e-6) // normal incidence
        a_TE << 0.0 + 0.0i, 1.0 + 0.0i, 0.0 + 0.0i;
    else
    {
        a_TE << -k_inc.at(1), k_inc.at(0), 0.0 + 0.0i;
        a_TE.normalize();
    }
    Vec_3d a_TM{};
    a_TM << k_inc.at(1) * a_TE(2) - k_inc.at(2) * a_TE(1), k_inc.at(2) * a_TE(0) - k_inc.at(0) * a_TE(2), k_inc.at(0) * a_TE(1) - k_inc.at(1) * a_TE(0);
    a_TM.normalize();

    // Compute Polarization Vector
    Vec_3d Pol = source.pte * a_TE + source.ptm * a_TM;
    Pol.normalize(); // Ensure normalization of the vector

    // Define # of harmonics in X and Y
    int P = 2 * params.Nx_harmonics + 1;
    int Q = 2 * params.Ny_harmonics + 1;
    int PQ = P * Q;

    // Build Source Field esrc
    Vector esrc = Vector::Zero(2*PQ);
    esrc(PQ/2) = Pol(0); // x component of electric field polarization vector
    esrc(PQ/2 + PQ) = Pol(1); // y component of electric field polarization vector
    // mode coefficients of the source
    csrc = W_ref.partialPivLu().solve(esrc);
}


void ComputeReflectedField(const RCWAParams& params, const ScatteringMatrix& S_global, const Vector& csrc, const Vector& Kx, const Vector& Ky, const Vector& Kz_ref, const Matrix& W_ref, Vector& r)
{
    /*
    Function that computes the reflected field r.
    */
    // Define # of harmonics in X and Y
    int P = 2 * params.Nx_harmonics + 1;
    int Q = 2 * params.Ny_harmonics + 1;
    int PQ = P * Q;

    r(Eigen::seqN(0, 2*PQ)) = W_ref * S_global.S11 * csrc;
    r(Eigen::seqN(2*PQ, PQ)) = -(Kx.array() * (r(Eigen::seqN(0, PQ))).array() + Ky.array() * (r(Eigen::seqN(PQ, PQ))).array()).array() / (Kz_ref.array());
}

void ComputeTransmittedField(const RCWAParams& params, const ScatteringMatrix& S_global, const Vector& csrc, const Vector& Kx, const Vector& Ky, const Vector& Kz_trn, const Matrix& W_trn, Vector& t)
{
    /*
    Function that computes the transmitted field t.
    */
    // Define # of harmonics in X and Y
    int P = 2 * params.Nx_harmonics + 1;
    int Q = 2 * params.Ny_harmonics + 1;
    int PQ = P * Q;

    t(Eigen::seqN(0, 2*PQ)) = W_trn * S_global.S21 * csrc;
    t(Eigen::seqN(2*PQ, PQ)) = -(Kx.array() * (t(Eigen::seqN(0, PQ))).array() + Ky.array() * (t(Eigen::seqN(PQ, PQ))).array()).array() / (Kz_trn.array()); //////////////////////
}


Results ComputeDiffractionEfficiencies(const RCWAParams& params, const Vector& r, const Vector& t, const std::vector<Complex>& k_inc, const Vector& Kz_ref, const Vector& Kz_trn)
{
    /*
    Function that computes the diffraction efficiencies for reflected and transmitted fields.
    */
    // Define # of harmonics in X and Y
    int P = 2 * params.Nx_harmonics + 1;
    int Q = 2 * params.Ny_harmonics + 1;
    int PQ = P * Q;

    // Reflected power
    Real_Vector r_ref_modes = r(Eigen::seqN(0, PQ)).cwiseAbs2() + r(Eigen::seqN(PQ, PQ)).cwiseAbs2() + r(Eigen::seqN(2*PQ, PQ)).cwiseAbs2();
    Real_Matrix R = ((((- Kz_ref / params.ur_ref).real()) / (k_inc.at(2) / params.ur_ref).real()).array() * r_ref_modes.array()).reshaped(Q, P);
    Real R_tot = R.sum();

    // Transmitted power
    Real_Vector t_trn_modes = t(Eigen::seqN(0, PQ)).cwiseAbs2() + t(Eigen::seqN(PQ, PQ)).cwiseAbs2() + t(Eigen::seqN(2*PQ, PQ)).cwiseAbs2();
    Real_Matrix T = ((((Kz_trn / params.ur_trn).real()) / (k_inc.at(2) / params.ur_ref).real()).array() * t_trn_modes.array()).reshaped(Q, P);
    Real T_tot = T.sum();
    
    return Results(R, T, R_tot, T_tot);
}   


ScatteringMatrix RedhefferProduct(const ScatteringMatrix& A, const ScatteringMatrix& B)
{
    /*
    Function that computes the Redheffer star product of two scattering matrices A and B.
    The Redheffer star product is defined as follows:
    S = A x B = [S11, S12; S21, S22] where
    S11 = A11 + A12 * (I - B11 * A22)^(-1) * B11 * A21
    S12 = A12 * (I - B11 * A22)^(-1) * B12
    S21 = B21 * (I - A22 * B11)^(-1) * A21
    S22 = B22 + B21 * (I - A22 * B11)^(-1) * A22 * B12,
    where Xnm = X.Snm, and I is the identity matrix of appropriate size.
    */

    Matrix I_B11_A22 = Matrix::Identity(B.S11.rows(), A.S22.cols()) - B.S11 * A.S22;
    Matrix I_A22_B11 = Matrix::Identity(A.S22.rows(), B.S11.cols()) - A.S22 * B.S11;

    auto lu_I_B11_A22 = I_B11_A22.partialPivLu();
    auto lu_I_A22_B11 = I_A22_B11.partialPivLu();

    Matrix S11 = A.S11 + A.S12 * lu_I_B11_A22.solve(B.S11) * A.S21;
    Matrix S12 = A.S12 * lu_I_B11_A22.solve(B.S12);
    Matrix S21 = B.S21 * lu_I_A22_B11.solve(A.S21);
    Matrix S22 = B.S22 + B.S21 * lu_I_A22_B11.solve(A.S22) * B.S12;
    
    return ScatteringMatrix(S11, S12, S21, S22);
}


Results RCWASolveWavelength(const Device& device, const ValueTable& table, int i, const Source& source, const RCWAParams& params, fftw_plan plan, StageClock& clock)
{
    /*
    Function that solves the RCWA problem for a given wavelength and returns the diffraction efficiencies.
    */
    
    // Declare Matrices and Vectors
    int P = 2 * params.Nx_harmonics + 1;
    int Q = 2 * params.Ny_harmonics + 1;
    int PQ = P * Q;

    std::vector<Complex> k_inc(3, Complex(0.0, 0.0));
    Vector Kx = Vector::Zero(PQ);
    Vector Ky = Vector::Zero(PQ);
    Vector Kz_ref = Vector::Zero(PQ);
    Vector Kz_trn = Vector::Zero(PQ);
    Matrix W0 = Matrix::Zero(2*PQ, 2*PQ);
    Matrix V0 = Matrix::Zero(2*PQ, 2*PQ);
    Matrix W_ref = Matrix::Zero(2*PQ, 2*PQ);
    Matrix W_trn = Matrix::Zero(2*PQ, 2*PQ);

    Mark(clock, STAGE_WAVE_VECTOR);
    // Wave vector expansion
    ComputeWaveVectors(device, source, params, k_inc, Kx, Ky, Kz_ref, Kz_trn);
    Mark(clock, STAGE_GAP_MEDIUM);
    // Gap Medium
    GapMedium(Kx, Ky, W0, V0);
    Mark(clock, STAGE_END); // dumps and setup (SMatrixInit, buffers) are not stages
    // dumps for debugging
    dump::WriteEigen("K_x", Kx);
    dump::WriteEigen("K_y", Ky);
    dump::WriteEigen("K_z_ref", Kz_ref);
    dump::WriteEigen("K_z_trn", Kz_trn);
    dump::WriteEigen("V0_cb", V0.diagonal()); // V0(j, j), length 2PQ
    dump::WriteEigen("V0_lb", V0.diagonal(-PQ)); // V0(j+PQ, j), length PQ
    dump::WriteEigen("V0_ub", V0.diagonal(PQ)); // V0(j, j+PQ), length PQ

    // Initialize S-Matrix for the device
    ScatteringMatrix S_device = SMatrixInit(params.Nx_harmonics, params.Ny_harmonics); // Initialize S_device S-Matrix
    ScatteringMatrix S_layer = ScatteringMatrix(Matrix::Zero(2*PQ, 2*PQ), Matrix::Zero(2*PQ, 2*PQ), Matrix::Zero(2*PQ, 2*PQ), Matrix::Zero(2*PQ, 2*PQ));
    
    // Layers are built just in time: one grid and one spectrum buffer per call, reused for every layer, er and ur
    const Complex* values_i = table.values.data() + static_cast<size_t>(i) * table.num_values; // row i of the table
    const size_t layer_size = static_cast<size_t>(device.Nx) * device.Ny;
    FftwBuffer grid = MakeFftwBuffer(layer_size);
    FftwBuffer spec = MakeFftwBuffer(layer_size);

    for (int layer = 0; layer < device.num_layers; ++layer)
    {
        Mark(clock, STAGE_BUILD_LAYERS);
        layer::build(device.er_desc[layer], device.Nx, device.Ny, device.Lx, device.Ly, values_i, grid.get()); // std::unique_ptr::get() -> return a raw pointer to the data, without giving up ownership
        Mark(clock, STAGE_CONV_MAT);
        const Matrix erc = ConvMat(grid.get(), spec.get(), plan, device.Nx, device.Ny, params.Nx_harmonics, params.Ny_harmonics);
        dump::WriteEigen("erc_l" + std::to_string(layer), erc); // no-op except on debug_target, which is not timed
        if (dump::enabled) // the inverse is computed only for the dump wavelength, which is not timed
            dump::WriteEigen("erc_inv_l" + std::to_string(layer), Matrix(erc.partialPivLu().inverse()));
        Mark(clock, STAGE_BUILD_LAYERS);
        layer::build(device.ur_desc[layer], device.Nx, device.Ny, device.Lx, device.Ly, values_i, grid.get());
        Mark(clock, STAGE_CONV_MAT);
        const Matrix urc = ConvMat(grid.get(), spec.get(), plan, device.Nx, device.Ny, params.Nx_harmonics, params.Ny_harmonics);
        dump::WriteEigen("urc_l" + std::to_string(layer), urc); // no-op except on debug_target, which is not timed
        if (dump::enabled) // the inverse is computed only for the dump wavelength, which is not timed
            dump::WriteEigen("urc_inv_l" + std::to_string(layer), Matrix(urc.partialPivLu().inverse()));

        Mark(clock, STAGE_LAYER_SMATRIX);
        S_layer = SMatrixLayer(erc, urc, device.t[layer], source, params, Kx, Ky, W0, V0, clock, layer);
        Mark(clock, STAGE_REDHEFFER);
        S_device = RedhefferProduct(S_device, S_layer);
    }
    Mark(clock, STAGE_REF_TRN);
    // Reflection
    ScatteringMatrix S_ref = SMatrixReflection(params, Kx, Ky, Kz_ref, W0, V0, W_ref);
    // Transmission
    ScatteringMatrix S_trn = SMatrixTransmission(params, Kx, Ky, Kz_trn, W0, V0, W_trn);
    dump::WriteEigen("S11_trn", S_trn.S11);
    dump::WriteEigen("S21_trn", S_trn.S21);

    Mark(clock, STAGE_REDHEFFER);
    ScatteringMatrix S_global = RedhefferProduct(S_ref, S_device);
    S_global = RedhefferProduct(S_global, S_trn);

    Mark(clock, STAGE_FIELDS);
    Vector csrc(2*PQ);
    ComputeSourceModeCoeff(source, params, k_inc, W_ref, csrc);
    Vector r = Vector::Zero(3*PQ);
    ComputeReflectedField(params, S_global, csrc, Kx, Ky, Kz_ref, W_ref, r);
    Vector t = Vector::Zero(3*PQ);
    ComputeTransmittedField(params, S_global, csrc, Kx, Ky, Kz_trn, W_trn, t);

    Results results = ComputeDiffractionEfficiencies(params, r, t, k_inc, Kz_ref, Kz_trn);
    Mark(clock, STAGE_END);

    return results;
}