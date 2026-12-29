#include "rcwa.hpp"
#include <fftw3.h>
#include <iostream>
#include <chrono>
#include <iomanip>


int main()
{
    #if defined(EIGEN_USE_BLAS)
        std::cout << "Eigen is configured to use external BLAS.\n";
    #else
        std::cout << "Eigen is NOT using external BLAS.\n";
    #endif

    #if defined(EIGEN_USE_LAPACKE)
        std::cout << "Eigen is configured to use LAPACKE.\n";
    #else
        std::cout << "Eigen is NOT using LAPACKE.\n";
    #endif

    // Wavelength sweep parameters
    int num_wavelengths = 8;

    std::vector<Real> lambda0_v(num_wavelengths, -1.0);
    Real lambda_start = 1.0;
    Real lambda_end = 2.0;
    // If num_wavelength is 1, just set it to the lambda_start value to avoid division by zero
    if (num_wavelengths == 1)
        lambda0_v[0] = lambda_start;
    else 
    {
        Real step = (lambda_end - lambda_start) / (num_wavelengths - 1);
        for (int i = 0; i < num_wavelengths; ++i) 
            lambda0_v[i] = lambda_start + i * step;
    }

    // Remaining source parameters
    Real theta = M_PI / 6.0;
    Real phi = M_PI / 12.0;
    Real pte = 0.0; // TE pol
    Real ptm = 1.0; // TM pol

    int Nx = 2048; // make sure it's always even
    int Ny = 2048;

    int Nx_harmonics = 10;
    int Ny_harmonics = 10;


    Real Lx = 1.0; // unit cell dimension along X axis
    Real Ly = 1.0; // unit cell dimension along Y axis

    Real dx = Lx/Nx;
    Real dy = Ly/Ny;

    std::vector<Complex> values{Complex(1.0, 0.0), Complex(2.0, 0.0), Complex(5.0, 0.0), Complex(6.0, 0.0), Complex(8.0, 0.0)};
    // Pre-allocate total required capacity to avoid reallocations
    std::vector<Complex> table{};
    table.reserve(table.size() + values.size() * num_wavelengths);
    // Append values to the end of table num_wavelengths times
    for (int i = 0; i < num_wavelengths; ++i) 
        table.insert(table.end(), values.begin(), values.end()); // num_wavelengths x num_values
    
    ValueTable tab{static_cast<int>(values.size()), num_wavelengths, table};

    // Build the device layers' descriptors
    ShapeDesc er_0{SHAPE_TRIANGLE, 0.7, -1.0, -1.0, dx, dy, 1, 3};
    ShapeDesc er_1{SHAPE_X, -1.0, -1.0, -1.0, dx, dy, 1, 3};
    ShapeDesc er_2{SHAPE_UNIFORM, -1.0, -1.0, -1.0, dx, dy, 0, 0};
    ShapeDesc er_3{SHAPE_TRIANGLE, 0.7, -1.0, -1.0, dx, dy, 1, 3};
    std::vector<ShapeDesc> er_desc{er_0, er_1, er_2, er_3};

    ShapeDesc ur_0{SHAPE_TRIANGLE_SHIFTED, 0.7, 0.35, 0.35, dx, dy, 0, 2};
    ShapeDesc ur_1{SHAPE_UNIFORM, -1.0, -1.0, -1.0, dx, dy, 0, 0};
    ShapeDesc ur_2{SHAPE_UNIFORM, -1.0, -1.0, -1.0, dx, dy, 1, 1};
    ShapeDesc ur_3{SHAPE_SQUARE, std::min(Nx, Ny)/4.0, -1.0, -1.0, dx, dy, 1, 4};
    std::vector<ShapeDesc> ur_desc{ur_0, ur_1, ur_2, ur_3};

    std::vector<Real> thickness{1.5, 2.0, 1.0, 2.0};

    // Build the device
    Device device(Nx, Ny, thickness.size(), Lx, Ly, er_desc, ur_desc, thickness);

    // Build reflection and transmission regions
    Complex er_ref(2.0, 0.0);
    Complex ur_ref(1.0, 0.0);
    Complex er_trn(9.0, 0.0);
    Complex ur_trn(1.0, 0.0);
    RCWAParams params(Nx_harmonics, Ny_harmonics, er_ref, ur_ref, er_trn, ur_trn);

    const bool debug = true;
    const int debug_target = 0; // index of the wavelength to dump

    if (debug && (debug_target < 0 || debug_target >= num_wavelengths))
        std::cerr << "warning: debug_target outside the sweep, nothing will be dumped" << '\n';
    if (debug)
        dump::Prepare(); // create dump/ once, before the parallel region

    // One FFTW plan for every layer, wavelength and thread. FFTW_MEASURE overwrites its arrays while planning,
    // so it plans on scratch buffers; they can be freed afterwards because only fftw_execute_dft is used.
    fftw_plan plan = nullptr;
    {
        FftwBuffer plan_in  = MakeFftwBuffer(static_cast<size_t>(Nx) * Ny);
        FftwBuffer plan_out = MakeFftwBuffer(static_cast<size_t>(Nx) * Ny);
        const auto plan_start = std::chrono::steady_clock::now();
        plan = fftw_plan_dft_2d(Ny, Nx, reinterpret_cast<fftw_complex*>(plan_in.get()), // std::unique_ptr::get() -> return a raw pointer to the data, without giving up ownership
                                reinterpret_cast<fftw_complex*>(plan_out.get()), FFTW_FORWARD, FFTW_MEASURE);
        if (plan == nullptr)
        {
            std::cerr << "fftw_plan_dft_2d failed" << '\n';
            std::abort();
        }
        std::cout << "FFTW planning: " << std::chrono::duration<double>(std::chrono::steady_clock::now() - plan_start).count() << " s" << '\n';
    }


    // Results
    std::vector<Real> R_tot(num_wavelengths, -1.0);
    std::vector<Real> T_tot(num_wavelengths, -1.0);

    // Timing
    std::vector<StageTimes> stage_ms(num_wavelengths); // one entry per wavelength: each iteration writes only its own
    std::vector<double> wall_ms(num_wavelengths, 0.0);
    const auto wall_start = std::chrono::steady_clock::now();
    /*
    Parallelize the wavelength sweep using OpenMP:
    -) parallel: starts a team of threads: no. of threads = OMP_NUM_THREADS
    -) schedule(dynamic): each thread gets an iteration at a time and asks for another one
        when it finishes. dynamic scheduling is useful when the iterations have varying execution times,
        which is the case here since different wavelengths may take different amounts of time to compute 
        (small overhead compared to static scheduling).
    */
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < num_wavelengths; ++i)
    {
        // Build the source
        const Source source(lambda0_v[i], theta, phi, pte, ptm);
        dump::Begin(debug && i == debug_target, i);
        StageClock clock{};
        const auto t0 = std::chrono::steady_clock::now();
        const Results results = RCWASolveWavelength(device, tab, i, source, params, plan, clock);
        wall_ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stage_ms[i] = clock.ms;
        dump::Begin(false, -1); // switch the dump off: OpenMP threads, including the main one, outlive the loop
        R_tot[i] = results.R_tot;
        T_tot[i] = results.T_tot;
    }
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
    fftw_destroy_plan(plan);
    for (int i = 0; i < num_wavelengths; ++i)
        std::cout << "lambda = " << std::fixed << std::setprecision(8) << lambda0_v[i] << ": R + T = " << R_tot[i] << " + " << T_tot[i] << " = " << R_tot[i] + T_tot[i] << '\n';
    std::cout << "Wall time: " << wall_s << " s" << '\n';

    // Stage means over the timed wavelengths: all except debug_target
    StageTimes sum_ms{};
    double sum_wall_ms = 0.0;
    int num_timed = 0;
    for (int i = 0; i < num_wavelengths; ++i)
    {
        if (debug && i == debug_target)
            continue;
        for (int s = 0; s < NUM_STAGES; ++s)
            sum_ms[s] += stage_ms[i][s];
        sum_wall_ms += wall_ms[i];
        ++num_timed;
    }
    if (num_timed > 0)
    {
        double stages_ms = 0.0;
        for (int s = 0; s < NUM_STAGES; ++s)
            stages_ms += sum_ms[s];
        std::cout << num_timed << " timed wavelengths, mean ms per wavelength (one thread):" << '\n' << std::fixed;
        for (int s = 0; s < NUM_STAGES; ++s)
            std::cout << "  " << std::left << std::setw(14) << stage_names[s] << std::right
                      << std::setw(12) << std::setprecision(3) << sum_ms[s] / num_timed
                      << std::setw(8) << std::setprecision(1) << 100.0 * sum_ms[s] / stages_ms << " %" << '\n';
        std::cout << "  stages " << std::setprecision(3) << stages_ms / num_timed
                  << ", wall " << sum_wall_ms / num_timed
                  << ", gap " << (sum_wall_ms - stages_ms) / num_timed << '\n'; // latency measure
    }
    std::cout << "throughput: " << std::setprecision(3) << 1000.0 * wall_s / num_wavelengths << " ms per wavelength" << '\n'; // throughput measure

    return 0;
}


