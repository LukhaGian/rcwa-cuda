# RCWA (Rigorous Coupled-Wave Analysis) 3D Solver
# Build config for numerical computing with OpenMP parallelization
cmake_minimum_required(VERSION 3.20)
project(RCWA VERSION 1.0 LANGUAGES CXX)

# C++ config
set(CMAKE_CXX_STANDARD 17) # Use C++17
set(CMAKE_CXX_STANDARD_REQUIRED ON) # Enforce C++17 requirement

# Dependency discovery
find_package(Eigen3 REQUIRED) # Linear algebra library
find_package(BLAS REQUIRED) # Basic Linear Algebra Subroutines (optimized kernels)
find_package(LAPACK REQUIRED) # Linear Algebra Package (advanced ops)
find_package(OpenMP REQUIRED) # Multi-threaded parallelization support
# FFTW3 (double precision) as Eigen's FFT backend
find_path(FFTW3_INCLUDE_DIR fftw3.h REQUIRED)
find_library(FFTW3_LIBRARY NAMES fftw3 REQUIRED)
find_library(FFTW3_THREADS_LIBRARY NAMES fftw3_threads REQUIRED) # fftw_make_planner_thread_safe

# Additional library search for LAPACKE (C interface to LAPACK)
find_library(LAPACKE_LIBRARY NAMES lapacke REQUIRED)

# RCWA Main Executable Target
add_executable(rcwa_main src/main.cpp)

# Add additional source files to the executable
target_sources(rcwa_main PRIVATE
    src/rcwa.cpp # Core RCWA algorithm implementation
)

# Specify include directories for compilation
target_include_directories(rcwa_main PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include # Project-specific headers
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared/include # Helpers shared with the other build
    ${EIGEN3_INCLUDE_DIR} # Eigen library headers
    ${FFTW3_INCLUDE_DIR} # FFTW
)

# Compiler optimization flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(rcwa_main PRIVATE
        -O3 # Max optimization
        -march=native # Enable CPU-specific SIMD instructions
        #-ffast-math # Allow aggressive floating-point optimizations, not convenient for scientific computing
    )
else()
    target_compile_options(rcwa_main PRIVATE -O2) # Fallback for non-GCC/Clang compilers
endif()

# Enable Eigen library integration with optimized BLAS and LAPACK backends:
# this allows Eigen to delegate large matrix operations to optimized libraries.
target_compile_definitions(rcwa_main PRIVATE
    EIGEN_USE_BLAS # Use external BLAS for matrix op
    EIGEN_USE_LAPACKE # Use LAPACKE for advanced linear algebra
    $<$<NOT:$<CONFIG:Debug>>:NDEBUG> # Disable Eigen's internal assertions, except in Debug builds
    EIGEN_FFTW_DEFAULT # Eigen::FFT uses FFTW instead of kissfft
)

# Link against performance-critical libraries
target_link_libraries(rcwa_main PRIVATE
    ${BLAS_LIBRARIES}  # BLAS
    ${LAPACK_LIBRARIES} # LAPACK
    ${LAPACKE_LIBRARY} # LAPACKE
    OpenMP::OpenMP_CXX # OpenMP runtime for parallel computation
    ${FFTW3_THREADS_LIBRARY} 
    ${FFTW3_LIBRARY}
)

# Test executable
#add_executable(test_eigen
#    Testing/test_eigen.cpp
#)

#target_include_directories(test_eigen PRIVATE
#    ${EIGEN3_INCLUDE_DIR}
#)

# CPU baseline for the cusolverDnXgeev benchmark, built with the same flags and backends as rcwa_main
add_executable(eigen_bench tests/eigen_bench.cpp)
target_include_directories(eigen_bench PRIVATE ${EIGEN3_INCLUDE_DIR})
target_compile_options(eigen_bench PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -march=native>)
target_compile_definitions(eigen_bench PRIVATE EIGEN_USE_BLAS EIGEN_USE_LAPACKE $<$<NOT:$<CONFIG:Debug>>:NDEBUG>)
target_link_libraries(eigen_bench PRIVATE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${LAPACKE_LIBRARY} OpenMP::OpenMP_CXX)
