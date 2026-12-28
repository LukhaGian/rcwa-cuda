#include "rcwa_cuda.hpp"
#include "worker.hpp"
#include "cuda_dump.hpp" // dump::Prepare
#include <cuda_runtime.h>
#include <iostream>
#include <thread> // for std::thread
#include <functional> // for std::ref and std::cref, avoid expensive copies 
#include <chrono> // timing
#include <iomanip>

int main()
{

    // Build all the sources that we will simulate
    int num_wavelengths = 100;  // # of sources to simulate

    std::vector<Real> lambda0_v(num_wavelengths);
    std::vector<Real> k0_v(num_wavelengths);
    Real lambda_start = 1.0;
    Real lambda_end = 2.0;
    // If num_wavelengths is 1, just set it to the lambda_start value to avoid division by zero
    if (num_wavelengths == 1)
    {
        lambda0_v[0] = lambda_start;
        k0_v[0] = 2 * M_PI / lambda0_v[0];
    }
    else 
    {
        Real step = (lambda_end - lambda_start) / (num_wavelengths - 1);
        for (int i = 0; i < num_wavelengths; ++i) 
        {
            lambda0_v[i] = lambda_start + i * step;
            k0_v[i] = 2 * M_PI / lambda0_v[i];
        }
    }

    Real theta = M_PI / 6.0;
    std::vector<Real> theta_v(num_wavelengths, theta); // All thetas are the same for now
    Real phi = M_PI / 12.0;
    std::vector<Real> phi_v(num_wavelengths, phi); // All phis are the same for now
    Real pte = 0.0; // TE pol
    std::vector<Real> pte_v(num_wavelengths, pte); // All ptes are the same for now
    Real ptm = 1.0; // TM pol
    std::vector<Real> ptm_v(num_wavelengths, ptm); // All ptms are the same for now
    Source source(lambda0_v, k0_v, theta_v, phi_v, pte_v, ptm_v);



    // spatial grid for the layers
    int Nx = 2048; // make sure it's always even
    int Ny = 2048;

    int Nx_harmonics = 10;
    int Ny_harmonics = 10;

    Real Lx = 1.0; // unit cell dimension along x axis
    Real Ly = 1.0; // unit cell dimension along y axis

    Real dx = Lx/Nx;
    Real dy = Ly/Ny;

    std::vector<Complex> values{Complex(1.0, 0.0), Complex(2.0, 0.0), Complex(5.0, 0.0), Complex(6.0, 0.0), Complex(8.0, 0.0)};
    ValueTable table{static_cast<int>(values.size()), num_wavelengths, {}};
    table.values.reserve(values.size() * num_wavelengths);
    for (int i = 0; i < num_wavelengths; ++i) // same row for every wavelength, for now
        table.values.insert(table.values.end(), values.begin(), values.end());  

    // Debugging for a specific wavelength
    bool debug = true;
    const int debug_target = 0; // index of dumped wavelength
    // Modify the table for that specific wavelength
    //table.values[table.num_values * debug_target + 1] = Complex(4.0, 0.0);

    if (debug && (debug_target < 0 || debug_target >= num_wavelengths))
        std::cerr << "warning: debug_target outside the sweep, nothing will be dumped" << '\n';

    // Define the device layers
    ShapeDesc er_0{SHAPE_TRIANGLE, 0.7, -1.0, -1.0, dx, dy, 1, 3};
    ShapeDesc er_1{SHAPE_X, -1.0, -1.0, -1.0, dx, dy, 1, 3};
    ShapeDesc er_2{SHAPE_UNIFORM, -1.0, -1.0, -1.0, dx, dy, 0, 0};
    ShapeDesc er_3{SHAPE_TRIANGLE, 0.7, -1.0, -1.0, dx, dy, 1, 3};
   
    ShapeDesc ur_0{SHAPE_TRIANGLE_SHIFTED, 0.7, 0.35, 0.35, dx, dy, 0, 2};
    ShapeDesc ur_1{SHAPE_UNIFORM, -1.0, -1.0, -1.0, dx, dy, 0, 0};
    ShapeDesc ur_2{SHAPE_UNIFORM, -1.0, -1.0, -1.0, dx, dy, 1, 1};
    ShapeDesc ur_3{SHAPE_SQUARE, std::min(Nx, Ny)/4.0, -1.0, -1.0, dx, dy, 1, 4};

    std::vector<Real> thickness{1.5, 2.0, 1.0, 2.0};

    // Build device descriptors
    std::vector<ShapeDesc> er_desc{er_0, er_1, er_2, er_3};
    std::vector<ShapeDesc> ur_desc{ur_0, ur_1, ur_2, ur_3};

    // Build the device
    Device device(Nx, Ny, thickness.size(), Lx, Ly, er_desc, ur_desc, thickness);



    // Build reflection and transmission regions --> for now the materials are non wavelength dependent, extension to wavelength dependent materials is possible
    Complex er_ref(2.0, 0.0);
    Complex ur_ref(1.0, 0.0);
    Complex er_trn(9.0, 0.0);
    Complex ur_trn(1.0, 0.0);
    RCWAParams params(Nx_harmonics, Ny_harmonics, er_ref, ur_ref, er_trn, ur_trn);

  


    // CUDA

    int num_gpus = 0; // init variable
    CHECK(cudaGetDeviceCount(&num_gpus)); // get the number of available gpus
    std::cout << "no. of gpus: " << num_gpus << '\n';
    for (int g = 0; g < num_gpus; ++g)
    {
        CHECK(cudaSetDevice(g));
        CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)); // waiting threads sleep instead of spinning
    }

    std::atomic<int> next_wavelength{0};


    const int num_workers = num_gpus; // later: workers_per_gpu * num_gpus
    // create a vector of workers
    std::vector<StreamWorker> workers(num_workers);
    // Initialize the workers
    const WorkerSizes sizes = MakeSizes(device, params, table);
    for (int i = 0; i < num_workers; ++i)
        InitWorker(workers[i], i % num_gpus, sizes, debug); 
    if(debug)
        dump::Prepare(); // create dump/ once, before any worker thread starts
    // timing
    const auto wall_start = std::chrono::steady_clock::now();
    // vector of threads
    std::vector<std::thread> threads;
    threads.reserve(num_workers); // reserve space for all workers
    // Run each worker
    for (int k = 0; k < num_workers; ++k)
        threads.emplace_back(RunWorker, std::ref(workers[k]), std::cref(device), std::cref(table), 
                             std::cref(source), std::cref(params), std::ref(next_wavelength), debug_target);
    for (auto& t : threads)
        t.join(); // it locks the calling thread until the worker thread finishes execution
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();

    // Print no. of wavelengths computed by each worker
    for (int i = 0; i < num_workers; ++i)
        std::cout << "worker no. " << i << ", num_solved: " << workers[i].num_solved << '\n';


    std::cout << "wall_s: " << wall_s << '\n';

    for (int k = 0; k < num_workers; ++k)
    {
        const StageTimer& t = workers[k].timer;
        if (t.num_timed == 0)
        {
            std::cout << "worker " << k << ": no timed wavelengths" << '\n';
            continue;
        }
        double sum_ms = 0.0;
        for (int s = 0; s < NUM_STAGES; ++s)
            sum_ms += t.stage_ms[s];
        std::cout << "worker " << k << " (GPU " << workers[k].gpu << "), " << t.num_timed
                << " timed wavelengths, mean ms per wavelength:" << '\n' << std::fixed;
        for (int s = 0; s < NUM_STAGES; ++s)
            std::cout << "  " << std::left << std::setw(14) << stage_names[s] << std::right
                    << std::setw(12) << std::setprecision(3) << t.stage_ms[s] / t.num_timed
                    << std::setw(8) << std::setprecision(1) << 100.0 * t.stage_ms[s] / sum_ms << " %" << '\n';
        std::cout << "  stages " << std::setprecision(3) << sum_ms / t.num_timed
                << ", wall " << t.wall_ms / t.num_timed
                << ", gap " << (t.wall_ms - sum_ms) / t.num_timed << '\n';
    }

    // Destroy workers
    for (auto& w : workers)
        DestroyWorker(w);

    return 0;
}