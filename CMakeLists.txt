cmake_minimum_required(VERSION 3.15)

# Source de verite: fichier VERSION a la racine du repo.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" MIMIR_VERSION_RAW)
string(STRIP "${MIMIR_VERSION_RAW}" MIMIR_VERSION)
project(Mimir VERSION ${MIMIR_VERSION} LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(MIMIR_BUILD_FIRMWARE "Expose the standalone native Mimir firmware target" OFF)
set(MIMIR_FIRMWARE_ARCH "x86_64" CACHE STRING "Firmware CPU: x86_64, aarch64, riscv64")
set_property(CACHE MIMIR_FIRMWARE_ARCH PROPERTY STRINGS x86_64 aarch64 riscv64)
if(MIMIR_BUILD_FIRMWARE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(MIMIR_FIRMWARE_TOOLCHAIN_ROOT "" CACHE PATH "Optional extracted cross-toolchain SDK")
    set(MIMIR_FIRMWARE_SOURCES_DIR "${CMAKE_SOURCE_DIR}/build-firmware/sources" CACHE PATH "Pinned Lua/SQLite source cache")
    set(MIMIR_FIRMWARE_BOARD "" CACHE STRING "Optional firmware board profile")
    option(MIMIR_FIRMWARE_FETCH_DEPS "Download pinned firmware dependency sources" OFF)
    set(_mimir_firmware_args --arch "${MIMIR_FIRMWARE_ARCH}" --build-only
        --build-dir "${CMAKE_BINARY_DIR}/firmware" --sources-dir "${MIMIR_FIRMWARE_SOURCES_DIR}")
    if(MIMIR_FIRMWARE_TOOLCHAIN_ROOT)
        list(APPEND _mimir_firmware_args --toolchain-root "${MIMIR_FIRMWARE_TOOLCHAIN_ROOT}")
    endif()
    if(MIMIR_FIRMWARE_BOARD)
        list(APPEND _mimir_firmware_args --board "${MIMIR_FIRMWARE_BOARD}")
    endif()
    if(MIMIR_FIRMWARE_FETCH_DEPS)
        list(APPEND _mimir_firmware_args --fetch-deps)
    endif()
    add_custom_target(mimir_firmware ALL
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/firmware/build.py" ${_mimir_firmware_args}
        USES_TERMINAL VERBATIM)
    # Firmware is an isolated superbuild; its native payload configures this
    # project again with MIMIR_BUILD_FIRMWARE=OFF and the selected CPU toolchain.
    return()
endif()

# ============================================================================
# Configuration du projet
# ============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Options de compilation
option(BUILD_SHARED_LIBS "Build Mimir as a shared library instead of a static archive" OFF)
option(MIMIR_BUILD_CLI "Build the mimir command-line executable and CPU information tool" ON)
option(MIMIR_ARCADE_STATIC "Link Arcade as a fully static Linux executable" OFF)
option(MIMIR_ARCADE_HEADLESS "Build Arcade training and tests without SFML" OFF)
option(MIMIR_ARCADE_SOFTWARE_VIDEO "Use the Arcade software framebuffer backend" OFF)
if(MIMIR_ARCADE_STATIC)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "MIMIR_ARCADE_STATIC currently requires Linux")
    endif()
    if(NOT MIMIR_ARCADE_HEADLESS AND NOT MIMIR_ARCADE_SOFTWARE_VIDEO)
        set(SFML_STATIC_LIBRARIES ON)
    endif()
endif()
option(ENABLE_SIMD "Enable runtime CPU dispatch (SSE2, AVX/256, AVX2, AVX-512, FMA, F16C)" ON)
option(ENABLE_OPENMP "Enable OpenMP parallel processing" ON)
option(ENABLE_VULKAN "Enable Vulkan Compute acceleration" ON)
option(ENABLE_OPENCL "Enable OpenCL GPU compute" ON)
option(ENABLE_CUDA "Enable CUDA GPU compute (cuBLAS)" OFF)
option(ENABLE_ROCM "Enable ROCm GPU compute (rocBLAS/HIP)" OFF)
option(MIMIR_AUTO_DETECT_GPU_BACKENDS "Auto-detect and enable available CUDA/ROCm backends" OFF)
option(ENABLE_LZ4 "Enable LZ4 compression" ON)
option(ENABLE_FFMPEG "Enable FFmpeg-backed audio/video loading" ON)
option(ENABLE_SFML "Enable SFML visualization" ON)
set(MIMIR_VIZ_BACKEND "SFML" CACHE STRING
    "Viz interface selected at compile time: SFML, QT, GTK, WEB, or NONE")
set_property(CACHE MIMIR_VIZ_BACKEND PROPERTY STRINGS SFML QT GTK WEB NONE)
option(ENABLE_SCRIPTING_REST "Enable REST scripting bridge" OFF)
# Live external bridges use socketpair/posix_spawn, unavailable on Windows.
if(WIN32)
    set(MIMIR_SCRIPTING_JS_DEFAULT OFF)
    set(MIMIR_SCRIPTING_RUST_DEFAULT OFF)
    set(MIMIR_SCRIPTING_CSHARP_DEFAULT OFF)
else()
    set(MIMIR_SCRIPTING_JS_DEFAULT ON)
    set(MIMIR_SCRIPTING_RUST_DEFAULT ON)
    set(MIMIR_SCRIPTING_CSHARP_DEFAULT ON)
endif()
option(ENABLE_SCRIPTING_RUST "Enable Rust scripting bridge (POSIX)" ${MIMIR_SCRIPTING_RUST_DEFAULT})
if(WIN32 AND ENABLE_SCRIPTING_RUST)
    message(FATAL_ERROR "The Rust bridge requires POSIX. Configure Windows with ENABLE_SCRIPTING_RUST=OFF.")
endif()
option(ENABLE_SCRIPTING_JS "Enable JavaScript scripting bridge (POSIX)" ${MIMIR_SCRIPTING_JS_DEFAULT})
if(WIN32 AND ENABLE_SCRIPTING_JS)
    message(FATAL_ERROR "The JavaScript bridge requires POSIX. Configure Windows with ENABLE_SCRIPTING_JS=OFF.")
endif()
option(ENABLE_SCRIPTING_CSHARP "Enable C# scripting bridge (POSIX, .NET SDK)" ${MIMIR_SCRIPTING_CSHARP_DEFAULT})
if(WIN32 AND ENABLE_SCRIPTING_CSHARP)
    message(FATAL_ERROR "The C# bridge requires POSIX. Configure Windows with ENABLE_SCRIPTING_CSHARP=OFF.")
endif()
option(BUILD_EXAMPLES "Build example executables" OFF)
option(MIMIR_ENABLE_FACE_RECOGNITION_TOOL "Build OpenCV face detection/recognition tool" OFF)
option(MIMIR_PORTABLE_BUILD "Disable host-specific CPU optimizations for portable binaries" ON)
option(ENABLE_MPI "Enable MPI collectives for Distributed Data Parallel training" OFF)
option(ENABLE_AMP "Enable mixed-precision autocast support" ON)
if(ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
endif()

string(TOUPPER "${MIMIR_VIZ_BACKEND}" MIMIR_VIZ_BACKEND)
set(_MIMIR_VIZ_BACKENDS SFML QT GTK WEB NONE)
if(NOT MIMIR_VIZ_BACKEND IN_LIST _MIMIR_VIZ_BACKENDS)
    message(FATAL_ERROR
        "MIMIR_VIZ_BACKEND='${MIMIR_VIZ_BACKEND}' invalide. "
        "Valeurs possibles: SFML, QT, GTK, WEB, NONE.")
endif()

# Compatibilité historique : avec le backend par défaut SFML,
# ENABLE_SFML=OFF signifie encore NONE. Les autres backends sont indépendants.
if(NOT ENABLE_SFML)
    if(MIMIR_VIZ_BACKEND STREQUAL "SFML")
        set(MIMIR_VIZ_BACKEND "NONE")
    endif()
endif()
if(MIMIR_VIZ_BACKEND STREQUAL "NONE")
    set(ENABLE_SFML OFF)
elseif(MIMIR_VIZ_BACKEND STREQUAL "SFML")
    set(ENABLE_SFML ON)
else()
    set(ENABLE_SFML OFF)
endif()
message(STATUS "Viz interface: ${MIMIR_VIZ_BACKEND}")

if(ENABLE_SCRIPTING_REST)
    if(WIN32)
        message(FATAL_ERROR "The REST bridge requires POSIX. Configure Windows with ENABLE_SCRIPTING_REST=OFF.")
    endif()
endif()

# Build d'un binaire statique (sans dépendances dynamiques) : nécessite les variantes *.a
# des libs système (Lua, libstdc++, etc.). Sur certaines distros, un binaire 100% statique
# peut ne pas être possible sans musl.
option(BUILD_MIMIR_STATIC "Build fully static mimir_static binary (Linux only)" OFF)
option(MIMIR_STATIC_PIE "Use a static PIE startup for the standalone CLI" OFF)

# 🛡️ SÉCURITÉ MÉMOIRE: Legacy params structure (désactivé par défaut)
# ⚠️  Activer seulement pour debug/compatibilité - consomme énormément de RAM!
option(MIMIR_ENABLE_LEGACY_PARAMS "Enable legacy params structure (high RAM usage)" OFF)

# Type de build par défaut
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Le build principal alimente ./bin pour rester compatible avec run_mimir.sh.
# Les builds secondaires (notamment les builds CPU des tests du planner) gardent
# leurs exécutables dans leur propre arbre afin de ne jamais écraser le binaire
# de production avec une configuration matérielle différente.
if(CMAKE_BINARY_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/build")
    set(MIMIR_RUNTIME_OUTPUT_DIRECTORY_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/bin")
else()
    set(MIMIR_RUNTIME_OUTPUT_DIRECTORY_DEFAULT "${CMAKE_BINARY_DIR}/bin")
endif()
set(MIMIR_RUNTIME_OUTPUT_DIRECTORY
    "${MIMIR_RUNTIME_OUTPUT_DIRECTORY_DEFAULT}"
    CACHE PATH "Directory for Mimir runtime executables")

# ============================================================================
# Détection des capacités hardware
# ============================================================================

include(CheckCXXCompilerFlag)

# Keep the executable at the toolchain baseline. ISA-specific kernels are
# isolated in dispatcher functions using multiversioning and chosen
# after CPUID and OS extended-register checks. Global -mavx2/-mfma would let the
# compiler emit illegal instructions in dispatch/initialization code itself.
if(ENABLE_SIMD)
    add_compile_definitions(MIMIR_SIMD_ENABLED=1)
    message(STATUS "CPU SIMD: runtime dispatch (SSE2, AVX/256, AVX2, AVX-512, FMA, F16C)")
else()
    add_compile_definitions(MIMIR_SIMD_ENABLED=0)
endif()
check_cxx_compiler_flag("-ffp-contract=off" COMPILER_SUPPORTS_FP_CONTRACT_OFF)
if(COMPILER_SUPPORTS_FP_CONTRACT_OFF)
    # Explicit FMA intrinsics/std::fma remain fused; other operations retain
    # separate multiply/add rounding across scalar and vector implementations.
    set_source_files_properties(src/runtimes/cpu/SimdDispatch.cpp src/runtimes/cpu/AttentionBackward.cpp src/runtimes/ops_loss_and_grad.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# ============================================================================
# Options de compilation
# ============================================================================

# Flags communs
if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4100> # unreferenced formal parameter
        $<$<COMPILE_LANGUAGE:CXX>:/wd4101> # unreferenced local variable
        $<$<COMPILE_LANGUAGE:CXX>:/wd4996> # deprecated API warnings
    )
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-variable>
    )
endif()

# Flags de release
if(MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /O2 /DNDEBUG")
else()
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG")
    if(NOT MIMIR_PORTABLE_BUILD AND NOT ENABLE_SIMD)
        # Runtime-dispatched builds always keep their baseline ISA; -march=native
        # would defeat the scalar fallback even outside the specialized kernels.
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
    endif()
endif()

# Flags de debug
if(MSVC)
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} /Zi /Od /DDEBUG")
else()
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0 -DDEBUG")
endif()

# ============================================================================
# Recherche des dépendances
# ============================================================================

# OpenMP
if(ENABLE_OPENMP)
    find_package(OpenMP REQUIRED)
    if(OpenMP_CXX_FOUND)
        message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
    endif()
endif()

# Durable on-disk BPE index and transactional crash recovery.
find_package(SQLite3 3.24 REQUIRED)

# Lua 5.3+
find_package(Lua 5.3 REQUIRED)
if(LUA_FOUND)
    message(STATUS "Lua found: ${LUA_VERSION_STRING}")
    include_directories(${LUA_INCLUDE_DIR})
endif()

# Vulkan (optionnel)
if(ENABLE_VULKAN)
    find_package(Vulkan)
    if(Vulkan_FOUND)
        message(STATUS "Vulkan found: ${Vulkan_VERSION}")
        include_directories(${Vulkan_INCLUDE_DIRS})
    else()
        message(WARNING "Vulkan not found - Vulkan Compute disabled")
        set(ENABLE_VULKAN OFF)
    endif()
endif()

# Vulkan shaders (SPIR-V) - best-effort
if(ENABLE_VULKAN)
    option(MIMIR_FETCH_GLSLANG "Fetch and build glslangValidator locally if not found" ON)

    find_program(GLSLANG_VALIDATOR NAMES glslangValidator)
    set(_MIMIR_GLSLANG_VALIDATOR_CMD "")

    if(GLSLANG_VALIDATOR)
        message(STATUS "glslangValidator found: ${GLSLANG_VALIDATOR}")
        set(_MIMIR_GLSLANG_VALIDATOR_CMD "${GLSLANG_VALIDATOR}")
    elseif(MIMIR_FETCH_GLSLANG)
        message(STATUS "glslangValidator not found - fetching glslang to build it locally")
        include(FetchContent)
        # Keep glslang build lean; we only need the validator binary.
        set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)
        set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
        set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
        set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

        FetchContent_Declare(glslang
            GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
            # Known-good commit (can be updated later if needed)
            GIT_TAG 617ecc40dc1d2e64b2796198769ef035d73b9e16
        )
        FetchContent_MakeAvailable(glslang)

        # glslang builds the CLI as target `glslang-standalone` (OUTPUT_NAME: glslang)
        # and creates a post-build symlink `glslangValidator`. Use the target directly.
        if(TARGET glslang-standalone)
            set(_MIMIR_GLSLANG_VALIDATOR_CMD $<TARGET_FILE:glslang-standalone>)
        endif()
    endif()

    if(_MIMIR_GLSLANG_VALIDATOR_CMD)
        set(MIMIR_SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
        set(MIMIR_SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
        file(MAKE_DIRECTORY "${MIMIR_SHADER_OUT_DIR}")

        set(MIMIR_VULKAN_SHADER_NAMES
            elementwise
            linear_forward
            add_forward
            mul_forward
            relu_forward
            silu_forward
            gelu_forward
            sigmoid_forward
            tanh_forward
            conv2d_forward
            conv_transpose2d_forward
        )

        set(MIMIR_VULKAN_SHADER_SPV_OUTPUTS)
        foreach(_shader_name IN LISTS MIMIR_VULKAN_SHADER_NAMES)
            set(_shader_src "${MIMIR_SHADER_SRC_DIR}/${_shader_name}.comp")
            set(_shader_spv "${MIMIR_SHADER_OUT_DIR}/${_shader_name}.comp.spv")
            list(APPEND MIMIR_VULKAN_SHADER_SPV_OUTPUTS "${_shader_spv}")

            add_custom_command(
                OUTPUT "${_shader_spv}"
                COMMAND ${_MIMIR_GLSLANG_VALIDATOR_CMD} -V "${_shader_src}" -o "${_shader_spv}"
                DEPENDS "${_shader_src}"
                COMMENT "Compiling Vulkan shader ${_shader_name}.comp -> SPIR-V"
                VERBATIM
            )
        endforeach()

        add_custom_target(mimir_shaders ALL DEPENDS ${MIMIR_VULKAN_SHADER_SPV_OUTPUTS})
        if(TARGET glslang-standalone)
            add_dependencies(mimir_shaders glslang-standalone)
        endif()
    else()
        message(WARNING "No glslangValidator available - Vulkan shaders will not be compiled (runtime will fallback to CPU).")
    endif()
endif()

# LZ4 (compression)
if(ENABLE_LZ4)
    find_library(LZ4_LIBRARY NAMES lz4)
    if(LZ4_LIBRARY)
        message(STATUS "LZ4 found: ${LZ4_LIBRARY}")
    else()
        message(WARNING "LZ4 not found - compression disabled")
        set(ENABLE_LZ4 OFF)
    endif()
endif()

# FFmpeg (audio/video decoding)
if(ENABLE_FFMPEG)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(FFMPEG QUIET IMPORTED_TARGET
            libavformat
            libavcodec
            libavutil
            libswscale
            libswresample
        )
    endif()

    if(FFMPEG_FOUND)
        message(STATUS "FFmpeg found: ${FFMPEG_VERSION}")
    else()
        message(WARNING "FFmpeg not found - audio/video loading will fall back to raw bytes")
    endif()
endif()

# Threads
find_package(Threads REQUIRED)

# SFML is used only by the legacy SFML backend. Alternative backends use the
# independent CPU renderer below.
if(MIMIR_VIZ_BACKEND STREQUAL "SFML")
    find_package(SFML 3 REQUIRED COMPONENTS Graphics Window System)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_package(X11 QUIET)
    endif()
endif()
set(MIMIR_PACKAGE_WITH_VIZ_X11 OFF)
if(MIMIR_VIZ_BACKEND STREQUAL "SFML" AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND X11_FOUND)
    set(MIMIR_PACKAGE_WITH_VIZ_X11 ON)
    set_source_files_properties(src/viz/backends/SfmlVizWindow.cpp src/viz/LinuxDesktopIdentity.cpp
        PROPERTIES COMPILE_DEFINITIONS MIMIR_VIZ_X11_IDENTITY)
endif()
if(MIMIR_VIZ_BACKEND MATCHES "^(QT|GTK|WEB)$" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The QT/GTK/WEB Viz hosts currently require Linux")
endif()
if(MIMIR_VIZ_BACKEND STREQUAL "QT")
    find_package(Qt6 REQUIRED COMPONENTS Widgets)
elseif(MIMIR_VIZ_BACKEND STREQUAL "GTK")
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(VIZ_GTK REQUIRED IMPORTED_TARGET gtk+-3.0)
endif()
if(MIMIR_VIZ_BACKEND MATCHES "^(QT|GTK|WEB)$")
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(VIZ_CAIRO REQUIRED IMPORTED_TARGET cairo)
endif()

# OpenCL (calcul GPU)
if(ENABLE_OPENCL)
    find_library(OPENCL_LIBRARY NAMES OpenCL)
    if(OPENCL_LIBRARY)
        message(STATUS "OpenCL found: ${OPENCL_LIBRARY}")
    else()
        message(WARNING "OpenCL not found - GPU compute disabled")
        set(ENABLE_OPENCL OFF)
    endif()
endif()

# CUDA / ROCm roots (hints)
# Permet de configurer la détection quand les toolkits sont installés dans un chemin non standard.
set(MIMIR_CUDA_ROOT "" CACHE PATH "CUDA Toolkit root (e.g. /usr/local/cuda)")
set(MIMIR_ROCM_ROOT "" CACHE PATH "ROCm root (e.g. /opt/rocm)")

if(MIMIR_AUTO_DETECT_GPU_BACKENDS)
    message(STATUS "GPU backend auto-detection enabled (CUDA/ROCm)")
    set(ENABLE_CUDA ON)
    set(ENABLE_ROCM ON)
endif()

# CUDA (optionnel)
if(ENABLE_CUDA)
    # Aider find_package(CUDAToolkit) si CUDAToolkit_ROOT n'est pas fourni.
    if(NOT DEFINED CUDAToolkit_ROOT OR "${CUDAToolkit_ROOT}" STREQUAL "")
        if(NOT "${MIMIR_CUDA_ROOT}" STREQUAL "")
            set(CUDAToolkit_ROOT "${MIMIR_CUDA_ROOT}" CACHE PATH "" FORCE)
        elseif(DEFINED ENV{CUDA_HOME} AND NOT "$ENV{CUDA_HOME}" STREQUAL "")
            set(CUDAToolkit_ROOT "$ENV{CUDA_HOME}" CACHE PATH "" FORCE)
        elseif(DEFINED ENV{CUDA_PATH} AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
            set(CUDAToolkit_ROOT "$ENV{CUDA_PATH}" CACHE PATH "" FORCE)
        endif()
    endif()

    find_package(CUDAToolkit)
    if(CUDAToolkit_FOUND)
        # CudaRuntime contains __global__ kernels and kernel launch syntax.
        # Finding the libraries alone does not enable CUDA compilation.
        if(NOT CMAKE_CUDA_COMPILER AND CUDAToolkit_NVCC_EXECUTABLE)
            set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}"
                CACHE FILEPATH "CUDA compiler")
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set_source_files_properties(src/runtimes/cuda/CudaRuntime.cpp
            PROPERTIES LANGUAGE CUDA)
        # Explicitly select CUDA syntax for this .cpp file, including on CMake
        # versions predating CMP0119. NVIDIA nvcc accepts -x cu.
        set_property(SOURCE src/runtimes/cuda/CudaRuntime.cpp APPEND PROPERTY
            COMPILE_OPTIONS "$<$<CUDA_COMPILER_ID:NVIDIA>:-x;cu>")
        message(STATUS "CUDAToolkit found: ${CUDAToolkit_VERSION}")
    else()
        message(WARNING "CUDAToolkit not found - CUDA compute disabled")
        set(ENABLE_CUDA OFF)
    endif()
endif()

# ROCm/HIP (optionnel)
if(ENABLE_ROCM)
    set(MIMIR_HIP_PLATFORM "AMD" CACHE STRING "HIP platform (AMD or NVIDIA). Default: AMD")
    set_property(CACHE MIMIR_HIP_PLATFORM PROPERTY STRINGS AMD NVIDIA)

    set(_MIMIR_ROCM_HINTS "")
    if(NOT "${MIMIR_ROCM_ROOT}" STREQUAL "")
        list(APPEND _MIMIR_ROCM_HINTS "${MIMIR_ROCM_ROOT}")
    endif()
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        list(APPEND _MIMIR_ROCM_HINTS "$ENV{ROCM_PATH}")
    endif()
    if(DEFINED ENV{ROCM_HOME} AND NOT "$ENV{ROCM_HOME}" STREQUAL "")
        list(APPEND _MIMIR_ROCM_HINTS "$ENV{ROCM_HOME}")
    endif()
    if(DEFINED ENV{HIP_PATH} AND NOT "$ENV{HIP_PATH}" STREQUAL "")
        list(APPEND _MIMIR_ROCM_HINTS "$ENV{HIP_PATH}")
    endif()
    # Chemin standard sur Linux
    list(APPEND _MIMIR_ROCM_HINTS "/opt/rocm" "/usr/local/rocm")

    find_path(HIP_INCLUDE_DIR hip/hip_runtime.h
        HINTS ${_MIMIR_ROCM_HINTS}
        PATH_SUFFIXES include)
    find_library(HIP_LIBRARY NAMES amdhip64 hip
        HINTS ${_MIMIR_ROCM_HINTS}
        PATH_SUFFIXES lib lib64)
    find_path(ROCBLAS_INCLUDE_DIR rocblas/rocblas.h
        HINTS ${_MIMIR_ROCM_HINTS}
        PATH_SUFFIXES include)
    find_library(ROCBLAS_LIBRARY NAMES rocblas
        HINTS ${_MIMIR_ROCM_HINTS}
        PATH_SUFFIXES lib lib64)

    if(HIP_INCLUDE_DIR AND HIP_LIBRARY AND ROCBLAS_INCLUDE_DIR AND ROCBLAS_LIBRARY)
        message(STATUS "ROCm found: HIP=${HIP_LIBRARY} rocblas=${ROCBLAS_LIBRARY}")
        # Native kernels require a HIP compiler; ordinary C++ silently leaves
        # __HIPCC__ paths disabled even when the HIP libraries were found.
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.21")
            include(CheckLanguage)
            check_language(HIP)
            if(CMAKE_HIP_COMPILER)
                enable_language(HIP)
                set(CMAKE_HIP_STANDARD 17)
                set(CMAKE_HIP_STANDARD_REQUIRED ON)
                set_source_files_properties(src/runtimes/rocm/RocmRuntime.cpp PROPERTIES LANGUAGE HIP)

            else()
                message(WARNING "HIP compiler unavailable: native ROCm pointwise fusion disabled")
            endif()
        else()
            message(WARNING "CMake >= 3.21 is required to compile native ROCm kernels with the HIP language")
        endif()

    else()
        message(WARNING "ROCm/HIP not found - ROCm compute disabled")
        set(ENABLE_ROCM OFF)
    endif()
endif()

# ============================================================================
# Fichiers sources
# ============================================================================

set(MIMIR_VIZ_WINDOW_SOURCES)
if(MIMIR_VIZ_BACKEND STREQUAL "SFML")
    list(APPEND MIMIR_VIZ_WINDOW_SOURCES
        src/viz/backends/SfmlVizWindow.cpp)
    if(MIMIR_PACKAGE_WITH_VIZ_X11)
        list(APPEND MIMIR_VIZ_WINDOW_SOURCES src/viz/LinuxDesktopIdentity.cpp)
    endif()
elseif(MIMIR_VIZ_BACKEND STREQUAL "QT")
    list(APPEND MIMIR_VIZ_WINDOW_SOURCES
        src/viz/SoftwareVizWindow.cpp
        src/viz/backends/QtVizWindow.cpp)
elseif(MIMIR_VIZ_BACKEND STREQUAL "GTK")
    list(APPEND MIMIR_VIZ_WINDOW_SOURCES
        src/viz/SoftwareVizWindow.cpp
        src/viz/backends/GtkVizWindow.cpp)
elseif(MIMIR_VIZ_BACKEND STREQUAL "WEB")
    list(APPEND MIMIR_VIZ_WINDOW_SOURCES
        src/viz/SoftwareVizWindow.cpp
        src/viz/backends/WebVizWindow.cpp)
endif()

# Compile the canonical SVG once for both the GUI and terminal. A checked-in
# generated cache keeps minimal/headless builds free of new runtime dependencies.
find_program(MIMIR_VIZ_RSVG_CONVERT NAMES rsvg-convert)
find_program(MIMIR_VIZ_BRAND_PYTHON NAMES python3)
set(MIMIR_VIZ_BRAND_DATA "${CMAKE_CURRENT_SOURCE_DIR}/src/viz/MimirIconData.hpp")
if(MIMIR_VIZ_RSVG_CONVERT AND MIMIR_VIZ_BRAND_PYTHON)
    set(MIMIR_VIZ_BRAND_DATA "${CMAKE_CURRENT_BINARY_DIR}/generated/viz/MimirIconData.hpp")
    add_custom_command(OUTPUT "${MIMIR_VIZ_BRAND_DATA}"
        COMMAND "${MIMIR_VIZ_BRAND_PYTHON}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/python/tools/generate_viz_brand.py"
            --svg "${CMAKE_CURRENT_SOURCE_DIR}/assets/viz/mimir.svg"
            --output "${MIMIR_VIZ_BRAND_DATA}" --renderer "${MIMIR_VIZ_RSVG_CONVERT}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/assets/viz/mimir.svg"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/python/tools/generate_viz_brand.py"
        VERBATIM)
    add_custom_target(mimir_viz_brand_data DEPENDS "${MIMIR_VIZ_BRAND_DATA}")
else()
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/assets/viz/mimir.svg" _MIMIR_VIZ_SVG_HASH)
    file(STRINGS "${MIMIR_VIZ_BRAND_DATA}" _MIMIR_VIZ_CACHE_HASH REGEX "sourceHash =")
    if(NOT _MIMIR_VIZ_CACHE_HASH MATCHES "${_MIMIR_VIZ_SVG_HASH}")
        message(FATAL_ERROR "The Mimir SVG icon cache is stale. Regenerate src/viz/MimirIconData.hpp with scripts/python/tools/generate_viz_brand.py and rsvg-convert.")
    endif()
endif()
set_source_files_properties(src/viz/BrandAssets.cpp PROPERTIES
    OBJECT_DEPENDS "${MIMIR_VIZ_BRAND_DATA}"
    COMPILE_DEFINITIONS "MIMIR_VIZ_BRAND_DATA_HEADER=\"${MIMIR_VIZ_BRAND_DATA}\";MIMIR_VIZ_SOURCE_ASSET_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/assets/viz\"")

set(MIMIR_SOURCES
    src/FrameworkLog.cpp
    src/runtimes/optimizers/OptimizerHost.cpp
    src/runtimes/optimizers/OptimizerDispatch.cpp
    src/runtimes/losses/LossDispatch.cpp
    src/Model.cpp
    src/ModelAdapters.cpp
    src/Adapters/LowRankAdapter.cpp
    src/Adapters/AdapterIO.cpp
    src/ModelRuntimeConfig.cpp
    src/runtimes/DistributedRuntime.cpp
    src/Models/VAETraining.cpp
    src/Encoder.cpp
    src/Tokenizer.cpp
    src/Visualizer.cpp
    src/viz/BrandAssets.cpp
    ${MIMIR_VIZ_WINDOW_SOURCES}
    src/tensors.cpp
    src/runtimes/cpu/StreamedTensorStorage.cpp
    src/Sha256.cpp
    src/scriptings/Lua/luaScripting/LuaScripting.cpp
    src/scriptings/Lua/luaScripting/LuaScriptingAdapters.cpp
    src/scriptings/Lua/luaScripting/LuaScriptingModelAndRegistry.cpp
    src/scriptings/Lua/luaScripting/LuaScriptingGraph.cpp
    src/scriptings/Lua/luaScripting/LuaScriptingArchitectureExport.cpp
    src/scriptings/Lua/luaScripting/LuaScriptingTokenizerDataset.cpp
    src/scriptings/Lua/luaScripting/LuaScriptingRuntimeAndViz.cpp
    src/scriptings/ScriptingBridgeCommon.cpp
    src/ConfigOverrides.cpp
    src/Helpers.cpp
    src/DatasetPrefetcher.cpp
    src/TextTokenCache.cpp
    src/stb_image_impl.cpp
    src/runtimes/portable/PortableRuntime.cpp
    src/Planning/ExecutionPolicy.cpp
    src/Planning/ExecutionCalibration.cpp
    src/Planning/FusionCalibration.cpp
    src/runtimes/portable/PortableDevice.cpp
    src/runtimes/AbstractRuntime.cpp
    src/runtimes/Autograd.cpp
    src/runtimes/RuntimeRouter.cpp
    src/runtimes/tpu/TpuRuntime.cpp
    src/runtimes/fpga/FpgaRuntime.cpp
    src/runtimes/fpga/FpgaSession.cpp
    src/runtimes/fpga/FpgaIo.cpp
    src/runtimes/ops_loss_and_grad.cpp
    src/runtimes/cpu/CpuRuntime.cpp
    src/Models/Registry/ModelArchitectures.cpp
    src/Models/ScriptedGraphModel.cpp
    src/Models/External/ExternalSafeTensorsModel.cpp
    src/Models/MLP/BasicMLPModel.cpp
    src/Models/NLP/HFCLIPTextEncoder1Model.cpp
    src/Models/NLP/HFCLIPTextEncoder2Model.cpp
    src/Models/Vision/HFVaeDecoderModel.cpp
    src/Models/NLP/TransformerModel.cpp
    src/Models/NLP/T5Model.cpp
    src/Models/NLP/CausalLMModel.cpp
    src/Models/NLP/VAETextModel.cpp
    src/Models/Vision/ViTModel.cpp
    src/Models/Vision/VAEModel.cpp
    src/Models/Vision/VAEConvModel.cpp
    src/Models/Vision/GanStyleModel.cpp
    src/Models/Vision/GanLatentModel.cpp
    src/Models/Vision/CNN/ResNetModel.cpp
    src/Models/Vision/UNetModel.cpp
    src/Models/Vision/CNN/MobileNetModel.cpp
    src/Models/Vision/CNN/VGG16Model.cpp
    src/Models/Vision/CNN/VGG19Model.cpp
    src/Models/Vision/CNN/VGG16FeatModel.cpp
    src/Models/Vision/CNN/MedicalDetectorModel.cpp
    src/Models/Vision/PatchDiscriminatorModel.cpp
    src/Models/Diffusion/DiffusionModel.cpp
    src/Models/Diffusion/CondDiffusionModel.cpp
    src/Models/Diffusion/HFSDXLTransformerBlockModel.cpp
    src/Sampling/Registry.cpp
    src/Sampling/Diffusion.cpp
    src/Models/Diffusion/LumenLatentDiffusionModel.cpp
    src/Models/Diffusion/SD35Model.cpp
    src/Serialization/Onnx.cpp
    src/Serialization/Serialization.cpp
    src/Serialization/SafeTensorsWriter.cpp
    src/Serialization/SafeTensorsReader.cpp
    src/Serialization/RawCheckpointWriter.cpp
    src/Serialization/RawCheckpointReader.cpp
    src/Serialization/DebugJsonDump.cpp
)

set(MIMIR_HEADERS
    src/Model.hpp
    src/Adapters/LowRankAdapter.hpp
    src/Models/ScriptedGraphModel.hpp
    src/Models/VAETraining.hpp
    src/Encoder.hpp
    src/Tokenizer.hpp
    src/Visualizer.hpp
    src/tensors.hpp
    src/TypedTensor.hpp
    src/Sha256.hpp
    src/scriptings/ScriptingRuntime.hpp
    src/scriptings/ScriptingContext.hpp
    src/scriptings/NativeBridge.hpp
    src/scriptings/ScriptingBridgeCommon.hpp
    src/scriptings/Lua/luaScripting/LuaScripting.hpp
    src/Helpers.hpp
    src/DatasetPrefetcher.hpp
    src/DatasetTraversal.hpp
    src/Layers.hpp
    src/Autograd.hpp
    src/runtimes/cpu/SIMD_Ops.hpp
    src/runtimes/cpu/HardwareOpt.hpp
    src/runtimes/vulkan/VulkanCompute.hpp
    src/runtimes/opencl/OpenCLCompute.hpp
    src/runtimes/AbstractRuntime.hpp
    src/runtimes/RuntimeRouter.hpp
    src/runtimes/LayerOps.hpp
    src/runtimes/ops_loss_and_grad.hpp
    src/runtimes/cpu/CpuRuntime.hpp
    src/runtimes/cuda/CudaRuntime.hpp
    src/runtimes/rocm/RocmRuntime.hpp
    src/runtimes/vulkan/VulkanRuntime.hpp
    src/runtimes/opencl/OpenCLRuntime.hpp
    src/runtimes/cpu/DynamicTensorAllocator.hpp
    src/AdvancedRAMManager.hpp
    src/MemoryGuard.hpp
    src/AsyncMonitor.hpp
    src/HtopDisplay.hpp
    src/runtimes/cpu/RuntimeAllocator.hpp
    src/runtimes/cpu/TypedKernels.hpp
    src/runtimes/cpu/LayerOpsExt.hpp
    src/runtimes/cpu/RuntimeLayerDispatch.hpp
    src/Models/Registry/ModelArchitectures.hpp
    src/Models/External/ExternalSafeTensorsModel.hpp
    src/Models/MLP/BasicMLPModel.hpp
    src/Models/NLP/HFCLIPTextEncoder1Model.hpp
    src/Models/NLP/HFCLIPTextEncoder2Model.hpp
    src/Models/Vision/HFVaeDecoderModel.hpp
    src/Models/NLP/TransformerModel.hpp
    src/Models/NLP/CausalLMModel.hpp
    src/Models/NLP/CausalAttentionOps.hpp
    src/Models/NLP/VAETextModel.hpp
    src/Models/Vision/ViTModel.hpp
    src/Models/Vision/VAEModel.hpp
    src/Models/Vision/GanStyleModel.hpp
    src/Models/Vision/GanLatentModel.hpp
    src/Models/Vision/CNN/ResNetModel.hpp
    src/Models/Vision/UNetModel.hpp
    src/Models/Vision/CNN/MobileNetModel.hpp
    src/Models/Vision/CNN/VGG16Model.hpp
    src/Models/Vision/CNN/VGG19Model.hpp
    src/Models/Vision/CNN/VGG16FeatModel.hpp
    src/Models/Vision/CNN/MedicalDetectorModel.hpp
    src/Models/Vision/PatchDiscriminatorModel.hpp
    src/Models/Diffusion/DiffusionModel.hpp
    src/Models/Diffusion/CondDiffusionModel.hpp
    src/Models/Diffusion/HFSDXLTransformerBlockModel.hpp
    src/Models/Diffusion/LumenLatentDiffusionModel.hpp
    src/Models/Diffusion/SD35Model.hpp
    src/Serialization/Serialization.hpp
    src/Serialization/Onnx.hpp
    src/Serialization/ExternalArchitecture.hpp
    src/Serialization/SafeTensorsWriter.hpp
    src/Serialization/SafeTensorsReader.hpp
    src/Serialization/RawCheckpointWriter.hpp
    src/Serialization/RawCheckpointReader.hpp
    src/Serialization/DebugJsonDump.hpp
    src/stb_image.h
)

if(ENABLE_SCRIPTING_JS OR ENABLE_SCRIPTING_RUST OR ENABLE_SCRIPTING_CSHARP OR ENABLE_SCRIPTING_REST)
    list(APPEND MIMIR_SOURCES src/scriptings/NativeBridge.cpp src/scriptings/NativeBridgeSession.cpp)
endif()

if(ENABLE_SCRIPTING_RUST)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/ide/rust/src/lib.rs" MIMIR_RUST_CLIENT)
    string(REPLACE "include!(\"api.rs\");" "" MIMIR_RUST_CLIENT "${MIMIR_RUST_CLIENT}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/ide/rust/src/lib.rs")
    configure_file(src/scriptings/Rust/rustScripting/RustBootstrap.hpp.in
                   "${CMAKE_CURRENT_BINARY_DIR}/generated/RustBootstrap.hpp" @ONLY)

    list(APPEND MIMIR_SOURCES src/scriptings/Rust/rustScripting/RustScripting.cpp)
    list(APPEND MIMIR_HEADERS src/scriptings/Rust/rustScripting/RustScripting.hpp)
endif()

if(ENABLE_SCRIPTING_JS)
    list(APPEND MIMIR_SOURCES src/scriptings/JavaScript/jsScripting/JSScripting.cpp)
    list(APPEND MIMIR_HEADERS src/scriptings/JavaScript/jsScripting/JSScripting.hpp
        src/scriptings/JavaScript/jsScripting/NNBootstrap.hpp)
endif()

if(ENABLE_SCRIPTING_CSHARP)
    list(APPEND MIMIR_SOURCES src/scriptings/CSharp/csharpScripting/CSharpScripting.cpp)
    list(APPEND MIMIR_HEADERS src/scriptings/CSharp/csharpScripting/CSharpScripting.hpp)
endif()
if(ENABLE_SCRIPTING_REST)
    list(APPEND MIMIR_SOURCES src/scriptings/REST/RestScripting.cpp)
    list(APPEND MIMIR_HEADERS src/scriptings/REST/RestScripting.hpp)
endif()

if(ENABLE_CUDA AND CUDAToolkit_FOUND)
    list(APPEND MIMIR_SOURCES src/runtimes/cuda/CudaRuntime.cpp)
endif()

if(ENABLE_ROCM AND HIP_LIBRARY AND ROCBLAS_LIBRARY)
    list(APPEND MIMIR_SOURCES src/runtimes/rocm/RocmRuntime.cpp)
endif()

if(ENABLE_VULKAN AND Vulkan_FOUND)
    list(APPEND MIMIR_SOURCES src/runtimes/vulkan/VulkanRuntime.cpp)
endif()

if(ENABLE_OPENCL AND OPENCL_LIBRARY)
    list(APPEND MIMIR_SOURCES src/runtimes/opencl/OpenCLRuntime.cpp)
endif()

list(APPEND MIMIR_SOURCES src/runtimes/LayerOps.cpp src/runtimes/cpu/SimdDispatch.cpp
    src/runtimes/cpu/AttentionBackward.cpp src/runtimes/cpu/FiniteCheckDispatch.cpp
    src/runtimes/cpu/CpuHardware.cpp src/runtimes/cpu/CpuLowPrecision.cpp
    src/runtimes/cpu/CpuInt4.cpp)

# Variante de sources sans Viz (utile pour builds headless / statiques)
set(MIMIR_SOURCES_NO_SFML ${MIMIR_SOURCES})
list(REMOVE_ITEM MIMIR_SOURCES_NO_SFML src/Visualizer.cpp)
list(REMOVE_ITEM MIMIR_SOURCES_NO_SFML ${MIMIR_VIZ_WINDOW_SOURCES})

# Variante stricte pour build statique: sans runtimes GPU afin d'eviter des
# dependances dynamiques (Vulkan/OpenCL/CUDA/ROCm) lors du linkage statique.
set(MIMIR_SOURCES_STATIC ${MIMIR_SOURCES_NO_SFML})
list(REMOVE_ITEM MIMIR_SOURCES_STATIC
    src/runtimes/vulkan/VulkanRuntime.cpp
    src/runtimes/opencl/OpenCLRuntime.cpp
    src/runtimes/cuda/CudaRuntime.cpp
    src/runtimes/rocm/RocmRuntime.cpp
)

# ============================================================================
# Bibliothèque principale Mímir
# ============================================================================

if(NOT MIMIR_VIZ_BACKEND STREQUAL "NONE")
    add_library(mimir_core
        ${MIMIR_SOURCES}
        ${MIMIR_HEADERS}
    )
    target_compile_definitions(mimir_core PUBLIC ENABLE_VIZ)
else()
    add_library(mimir_core
        ${MIMIR_SOURCES_NO_SFML}
        ${MIMIR_HEADERS}
    )
endif()
add_library(Mimir::Core ALIAS mimir_core)
target_compile_features(mimir_core PUBLIC cxx_std_17)
set_target_properties(mimir_core PROPERTIES
    EXPORT_NAME Core
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}"
    POSITION_INDEPENDENT_CODE ON
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

if(NOT MIMIR_VIZ_BACKEND STREQUAL "NONE")
    # Graphics.hpp fait partie de l'interface de Visualizer.hpp : le backend doit
    # être visible par les consommateurs pour conserver exactement les mêmes
    # types et le même layout ABI que mimir_core.
    target_compile_definitions(mimir_core PUBLIC MIMIR_VIZ_BACKEND_${MIMIR_VIZ_BACKEND})
    if(MIMIR_VIZ_BACKEND MATCHES "^(QT|GTK|WEB)$")
        target_sources(mimir_core PRIVATE src/viz/SoftwareGraphics.cpp)
        target_link_libraries(mimir_core PUBLIC PkgConfig::VIZ_CAIRO)
    endif()
    if(MIMIR_VIZ_BACKEND STREQUAL "WEB")
        target_sources(mimir_core PRIVATE src/viz/WebHost.cpp)
    elseif(MIMIR_VIZ_BACKEND MATCHES "^(QT|GTK)$")
        target_sources(mimir_core PRIVATE src/viz/ProcessHost.cpp)
        if(MIMIR_VIZ_BACKEND STREQUAL "QT")
            add_executable(mimir_viz_host src/viz/backends/QtDesktop.cpp)
        else()
            add_executable(mimir_viz_host src/viz/backends/GtkDesktop.cpp)
        endif()
        target_compile_definitions(mimir_viz_host PRIVATE MIMIR_VIZ_BACKEND_${MIMIR_VIZ_BACKEND})
        target_sources(mimir_viz_host PRIVATE src/viz/BrandAssets.cpp)
        if(TARGET mimir_viz_brand_data)
            add_dependencies(mimir_viz_host mimir_viz_brand_data)
        endif()
        target_link_libraries(mimir_viz_host PRIVATE Threads::Threads)
        if(MIMIR_VIZ_BACKEND STREQUAL "QT")
            target_link_libraries(mimir_viz_host PRIVATE Qt6::Widgets)
        else()
            target_link_libraries(mimir_viz_host PRIVATE PkgConfig::VIZ_GTK)
        endif()
        set_target_properties(mimir_viz_host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}")
        install(TARGETS mimir_viz_host RUNTIME DESTINATION bin)
        add_dependencies(mimir_core mimir_viz_host)
    endif()
endif()

# Opt-in graphical integration executable (requires a display / Xvfb).
if(NOT MIMIR_VIZ_BACKEND STREQUAL "NONE")
    add_executable(mimir_viz_smoke EXCLUDE_FROM_ALL
        Tests/test_viz_window.cpp
        ${MIMIR_VIZ_WINDOW_SOURCES})
    target_include_directories(mimir_viz_smoke PRIVATE src)
    target_compile_definitions(mimir_viz_smoke PRIVATE MIMIR_VIZ_BACKEND_${MIMIR_VIZ_BACKEND})
    target_link_libraries(mimir_viz_smoke PRIVATE Threads::Threads)
    if(MIMIR_VIZ_BACKEND STREQUAL "SFML")
        target_link_libraries(mimir_viz_smoke PRIVATE SFML::Graphics SFML::Window SFML::System)
        if(MIMIR_PACKAGE_WITH_VIZ_X11)
            target_link_libraries(mimir_viz_smoke PRIVATE X11::X11)
        endif()
    else()
        target_sources(mimir_viz_smoke PRIVATE src/viz/SoftwareGraphics.cpp)
        target_link_libraries(mimir_viz_smoke PRIVATE PkgConfig::VIZ_CAIRO)
    endif()
    if(MIMIR_VIZ_BACKEND STREQUAL "WEB")
        target_sources(mimir_viz_smoke PRIVATE src/viz/WebHost.cpp)
    elseif(MIMIR_VIZ_BACKEND MATCHES "^(QT|GTK)$")
        target_sources(mimir_viz_smoke PRIVATE src/viz/ProcessHost.cpp)
        add_dependencies(mimir_viz_smoke mimir_viz_host)
    endif()
    set_target_properties(mimir_viz_smoke PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}")

    if(MIMIR_VIZ_BACKEND STREQUAL "QT")
        add_executable(mimir_viz_asset_cache_smoke EXCLUDE_FROM_ALL
            Tests/test_viz_asset_cache.cpp src/viz/SoftwareGraphics.cpp)
        target_include_directories(mimir_viz_asset_cache_smoke PRIVATE src)
        target_link_libraries(mimir_viz_asset_cache_smoke PRIVATE Qt6::Gui PkgConfig::VIZ_CAIRO)
    endif()

    add_executable(mimir_viz_script_smoke EXCLUDE_FROM_ALL Tests/test_viz_script.cpp Tests/test_log_stub.cpp)
    target_link_libraries(mimir_viz_script_smoke PRIVATE mimir_core)
    set_target_properties(mimir_viz_script_smoke PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}")
    if(TARGET mimir_viz_host)
        add_dependencies(mimir_viz_script_smoke mimir_viz_host)
    endif()
    add_executable(mimir_viz_scene_smoke EXCLUDE_FROM_ALL Tests/test_viz_scene.cpp Tests/test_log_stub.cpp)
    target_link_libraries(mimir_viz_scene_smoke PRIVATE mimir_core)
    if(TARGET mimir_viz_host)
        add_dependencies(mimir_viz_scene_smoke mimir_viz_host)
    endif()
    set_target_properties(mimir_viz_scene_smoke PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}")
endif()

target_include_directories(mimir_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/runtimes/cpu>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/include>
    $<BUILD_INTERFACE:${LUA_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/mimir>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/mimir/runtimes/cpu>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/mimir/include>
)
if(TARGET mimir_viz_brand_data)
    add_dependencies(mimir_core mimir_viz_brand_data)
endif()

install(DIRECTORY assets/viz/ DESTINATION "${CMAKE_INSTALL_DATADIR}/mimir/viz" COMPONENT Runtime)

target_compile_definitions(mimir_core PUBLIC
    MIMIR_PROJECT_VERSION="${PROJECT_VERSION}"
    MIMIR_SIMD_ENABLED=$<BOOL:${ENABLE_SIMD}>)

if(ENABLE_AMP)
    target_compile_definitions(mimir_core PUBLIC MIMIR_ENABLE_AMP)
endif()

if(ENABLE_SCRIPTING_RUST)
    target_compile_definitions(mimir_core PUBLIC MIMIR_ENABLE_SCRIPTING_RUST)
endif()
if(ENABLE_SCRIPTING_JS)
    target_compile_definitions(mimir_core PUBLIC MIMIR_ENABLE_SCRIPTING_JS)
endif()
if(ENABLE_SCRIPTING_CSHARP)
    target_compile_definitions(mimir_core PUBLIC MIMIR_ENABLE_SCRIPTING_CSHARP)
endif()
if(ENABLE_SCRIPTING_REST)
    target_compile_definitions(mimir_core PUBLIC MIMIR_ENABLE_SCRIPTING_REST)
endif()

# 🛡️ Appliquer la macro MIMIR_ENABLE_LEGACY_PARAMS si activée
if(MIMIR_ENABLE_LEGACY_PARAMS)
    target_compile_definitions(mimir_core PUBLIC MIMIR_ENABLE_LEGACY_PARAMS)
    message(WARNING "⚠️  Legacy params structure ENABLED - High RAM usage!")
else()
    message(STATUS "✅ Legacy params structure DISABLED (recommended for production)")
endif()

# Lier les dépendances
target_link_libraries(mimir_core PUBLIC
    SQLite::SQLite3
    "$<BUILD_INTERFACE:${LUA_LIBRARIES}>"
    $<INSTALL_INTERFACE:Mimir::Lua>
    Threads::Threads
)
if(ENABLE_MPI)
    target_compile_definitions(mimir_core PUBLIC MIMIR_HAS_MPI)
    target_link_libraries(mimir_core PUBLIC MPI::MPI_CXX)
endif()

if(ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(mimir_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(ENABLE_VULKAN AND Vulkan_FOUND)
    target_compile_definitions(mimir_core PUBLIC ENABLE_VULKAN)
    target_link_libraries(mimir_core PUBLIC Vulkan::Vulkan)
    # Native tests and custom SDK/Colab executables link the core directly.
    # Building those targets must also produce the fast-path shader assets.
    if(TARGET mimir_shaders)
        add_dependencies(mimir_core mimir_shaders)
    endif()
endif()

if(ENABLE_OPENCL AND OPENCL_LIBRARY)
    target_compile_definitions(mimir_core PUBLIC ENABLE_OPENCL)
    target_link_libraries(mimir_core PUBLIC
        $<BUILD_INTERFACE:${OPENCL_LIBRARY}>
        $<INSTALL_INTERFACE:Mimir::OpenCL>)
endif()

if(ENABLE_CUDA AND CUDAToolkit_FOUND)
    target_compile_definitions(mimir_core PUBLIC ENABLE_CUDA)
    if(TARGET CUDA::cudart)
        target_link_libraries(mimir_core PUBLIC CUDA::cudart)
    endif()
    if(TARGET CUDA::cublas)
        target_link_libraries(mimir_core PUBLIC CUDA::cublas)
    endif()
endif()

if(ENABLE_ROCM AND HIP_LIBRARY AND ROCBLAS_LIBRARY)
    target_compile_definitions(mimir_core PUBLIC ENABLE_ROCM)
    if(MIMIR_HIP_PLATFORM STREQUAL "NVIDIA")
        target_compile_definitions(mimir_core PUBLIC __HIP_PLATFORM_NVIDIA__)
    else()
        target_compile_definitions(mimir_core PUBLIC __HIP_PLATFORM_AMD__)
    endif()
    target_include_directories(mimir_core PUBLIC
        $<BUILD_INTERFACE:${HIP_INCLUDE_DIR}> $<BUILD_INTERFACE:${ROCBLAS_INCLUDE_DIR}>)
    target_link_libraries(mimir_core PUBLIC
        "$<BUILD_INTERFACE:${HIP_LIBRARY};${ROCBLAS_LIBRARY}>"
        $<INSTALL_INTERFACE:Mimir::ROCm> ${CMAKE_DL_LIBS})
endif()

if(ENABLE_LZ4 AND LZ4_LIBRARY)
    target_compile_definitions(mimir_core PUBLIC ENABLE_LZ4)
    target_link_libraries(mimir_core PUBLIC
        $<BUILD_INTERFACE:${LZ4_LIBRARY}>
        $<INSTALL_INTERFACE:Mimir::LZ4>)
endif()

if(ENABLE_FFMPEG AND FFMPEG_FOUND)
    target_compile_definitions(mimir_core PUBLIC MIMIR_ENABLE_FFMPEG)
    target_link_libraries(mimir_core PUBLIC PkgConfig::FFMPEG)
endif()

# SFML (visualisation)
if(MIMIR_VIZ_BACKEND STREQUAL "SFML" AND SFML_FOUND)
    if(TARGET SFML::Graphics)
        target_link_libraries(mimir_core PUBLIC SFML::Graphics SFML::Window SFML::System)
    else()
        target_link_libraries(mimir_core PUBLIC sfml-graphics sfml-window sfml-system)
    endif()
    if(MIMIR_PACKAGE_WITH_VIZ_X11)
        target_link_libraries(mimir_core PRIVATE X11::X11)
    endif()
endif()

# ============================================================================
# Exécutable principal
# ============================================================================

if(MIMIR_BUILD_CLI)
add_executable(mimir src/main.cpp
    src/runtimes/cpu/HardwareOpt.hpp)
target_link_libraries(mimir PRIVATE mimir_core)

# Native feature report: no kernel executes just to enumerate CPU capabilities.
add_executable(mimir_cpu_info src/runtimes/cpu/CpuInfo.cpp)
target_link_libraries(mimir_cpu_info PRIVATE mimir_core)
set_target_properties(mimir_cpu_info PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}")
add_dependencies(mimir mimir_cpu_info)


# Copier les shaders compilés à côté du binaire (best-effort)
if(TARGET mimir_shaders)
    add_dependencies(mimir mimir_shaders)
    add_custom_command(TARGET mimir POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:mimir>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_BINARY_DIR}/shaders"
            "$<TARGET_FILE_DIR:mimir>/shaders"
        COMMENT "Copy Vulkan shaders to bin/shaders"
    )
endif()

# Installation dans bin/
set_target_properties(mimir PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}"
)
endif()

# ==========================================================================
# Exécutable statique (optionnel) : mimir_static
# ==========================================================================

if((MIMIR_BUILD_CLI AND BUILD_MIMIR_STATIC) OR MIMIR_ARCADE_STATIC)
    # Trouver la lib Lua statique si possible (évite le lien contre liblua*.so)
    set(_MIMIR_OLD_FIND_LIBRARY_SUFFIXES ${CMAKE_FIND_LIBRARY_SUFFIXES})
    set(CMAKE_FIND_LIBRARY_SUFFIXES ".a")
    find_library(LUA_STATIC_LIBRARY NAMES lua5.3 lua)
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${_MIMIR_OLD_FIND_LIBRARY_SUFFIXES})

    if(NOT LUA_STATIC_LIBRARY)
        message(FATAL_ERROR "BUILD_MIMIR_STATIC requires a static Lua library (liblua5.3.a or liblua.a)")
    else()
        message(STATUS "Lua static library: ${LUA_STATIC_LIBRARY}")
    endif()

    # Variante minimale de la lib (sans SFML ni runtimes GPU)
    # pour maximiser les chances d'un lien 100% statique.
    add_library(mimir_core_static STATIC
        ${MIMIR_SOURCES_STATIC}
        ${MIMIR_HEADERS}
    )
    if(TARGET mimir_viz_brand_data)
        add_dependencies(mimir_core_static mimir_viz_brand_data)
    endif()

    # Optional developer-provided, fully static native GPU runtime providers.
    # They implement AbstractRuntime directly and do not require the OS SDK
    # ENABLE_VULKAN/OPENCL/CUDA/ROCM source branches in this target.
    set(_mimir_baremetal_static_providers OFF)
    foreach(_api IN ITEMS VULKAN OPENCL CUDA ROCM)
        set(MIMIR_BAREMETAL_DRIVER_${_api}_LIBRARIES "" CACHE STRING
            "Semicolon-separated absolute static provider archives for bare-metal ${_api}")
        if(MIMIR_BAREMETAL_DRIVER_${_api}_LIBRARIES)
            foreach(_archive IN LISTS MIMIR_BAREMETAL_DRIVER_${_api}_LIBRARIES)
                if(NOT IS_ABSOLUTE "${_archive}" OR NOT EXISTS "${_archive}" OR
                   IS_DIRECTORY "${_archive}" OR NOT _archive MATCHES "\\.a$")
                    message(FATAL_ERROR "Bare-metal ${_api} driver must be an existing absolute .a archive: ${_archive}")
                endif()
            endforeach()
            set(_mimir_baremetal_static_providers ON)
            target_compile_definitions(mimir_core_static PRIVATE MIMIR_BAREMETAL_STATIC_${_api}=1)
            target_link_libraries(mimir_core_static PUBLIC ${MIMIR_BAREMETAL_DRIVER_${_api}_LIBRARIES})
            message(STATUS "mimir_core_static: bare-metal ${_api} provider ${MIMIR_BAREMETAL_DRIVER_${_api}_LIBRARIES}")
        endif()
    endforeach()
    if(_mimir_baremetal_static_providers)
        target_sources(mimir_core_static PRIVATE src/runtimes/baremetal/StaticDrivers.cpp)
        target_compile_definitions(mimir_core_static PRIVATE MIMIR_BAREMETAL_STATIC_DRIVERS=1)
    endif()

    target_include_directories(mimir_core_static PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/runtimes/cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    )

    target_compile_definitions(mimir_core_static PUBLIC MIMIR_PROJECT_VERSION="${PROJECT_VERSION}")

    if(ENABLE_AMP)
        target_compile_definitions(mimir_core_static PUBLIC MIMIR_ENABLE_AMP)
    endif()

    if(ENABLE_SCRIPTING_RUST)
        target_compile_definitions(mimir_core_static PUBLIC MIMIR_ENABLE_SCRIPTING_RUST)
    endif()
    if(ENABLE_SCRIPTING_JS)
        target_compile_definitions(mimir_core_static PUBLIC MIMIR_ENABLE_SCRIPTING_JS)
    endif()
    if(ENABLE_SCRIPTING_CSHARP)
        target_compile_definitions(mimir_core_static PUBLIC MIMIR_ENABLE_SCRIPTING_CSHARP)
    endif()
    if(ENABLE_SCRIPTING_REST)
        target_compile_definitions(mimir_core_static PUBLIC MIMIR_ENABLE_SCRIPTING_REST)
    endif()

    if(MIMIR_ENABLE_LEGACY_PARAMS)
        target_compile_definitions(mimir_core_static PRIVATE MIMIR_ENABLE_LEGACY_PARAMS)
    endif()

    # This minimal, CPU-only executable must not inherit shared FFmpeg
    # libraries (nor their platform-dependent transitive dependencies).
    if(ENABLE_FFMPEG AND FFMPEG_FOUND)
        message(STATUS "mimir_static: FFmpeg disabled for the minimal fully static target")
    endif()
    if(ENABLE_OPENMP AND OpenMP_CXX_FOUND)
        # Imported OpenMP targets can contain an absolute libgomp.so path.
        # Let the compiler driver resolve its runtime under -static instead.
        separate_arguments(_MIMIR_STATIC_OPENMP_FLAGS NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
        target_compile_options(mimir_core_static PUBLIC ${_MIMIR_STATIC_OPENMP_FLAGS})
        target_link_options(mimir_core_static PUBLIC ${_MIMIR_STATIC_OPENMP_FLAGS})
    endif()

    set(_MIMIR_SAVED_LIBRARY_SUFFIXES ${CMAKE_FIND_LIBRARY_SUFFIXES})
    set(CMAKE_FIND_LIBRARY_SUFFIXES .a)
    find_library(SQLite3_STATIC_LIBRARY NAMES sqlite3)
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${_MIMIR_SAVED_LIBRARY_SUFFIXES})
    if(NOT SQLite3_STATIC_LIBRARY)
        message(FATAL_ERROR "BUILD_MIMIR_STATIC requires the SQLite3 static library (libsqlite3.a)")
    endif()
    target_include_directories(mimir_core_static PRIVATE ${SQLite3_INCLUDE_DIRS})
    target_link_libraries(mimir_core_static PUBLIC ${SQLite3_STATIC_LIBRARY} ${CMAKE_DL_LIBS})
    if(LUA_STATIC_LIBRARY)
        target_link_libraries(mimir_core_static PUBLIC
            ${LUA_STATIC_LIBRARY}
            Threads::Threads
        )
    else()
        target_link_libraries(mimir_core_static PUBLIC
            ${LUA_LIBRARIES}
            Threads::Threads
        )
    endif()

    if(ENABLE_MPI)
        target_compile_definitions(mimir_core_static PUBLIC MIMIR_HAS_MPI)
        target_link_libraries(mimir_core_static PUBLIC MPI::MPI_CXX)
    endif()

    if(MIMIR_BUILD_CLI AND BUILD_MIMIR_STATIC)
        add_executable(mimir_static src/main.cpp)
        target_link_libraries(mimir_static PRIVATE mimir_core_static)

        set_target_properties(mimir_static PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}"
        )

        if(UNIX AND NOT APPLE)
            # Tente un lien 100% statique. Si ça échoue, il manque probablement des *.a
            # (ex: liblua, libgomp, libc, etc.).
            if(MIMIR_STATIC_PIE)
                set_target_properties(mimir_core_static mimir_static PROPERTIES POSITION_INDEPENDENT_CODE ON)
                target_link_options(mimir_static PRIVATE -static-pie)
            else()
                target_link_options(mimir_static PRIVATE -static -static-libgcc -static-libstdc++)
                set_target_properties(mimir_static PROPERTIES
                    LINK_SEARCH_START_STATIC ON
                    LINK_SEARCH_END_STATIC ON
                )
            endif()
        endif()
    endif()
endif()

# ============================================================================
# Outil C++ de détection/reconnaissance faciale (OpenCV)
# ============================================================================

if(MIMIR_ENABLE_FACE_RECOGNITION_TOOL)
    find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs objdetect highgui videoio dnn)
    if(OpenCV_FOUND)
        add_executable(face_recognition_tool examples/face_recognition_tool.cpp)
        target_link_libraries(face_recognition_tool PRIVATE ${OpenCV_LIBS})
        target_include_directories(face_recognition_tool PRIVATE ${OpenCV_INCLUDE_DIRS})
        set_target_properties(face_recognition_tool PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${MIMIR_RUNTIME_OUTPUT_DIRECTORY}"
        )
        message(STATUS "Face recognition tool: enabled (${OpenCV_VERSION})")
    endif()
endif()

# ============================================================================
# Tests unitaires (CTest)
# ============================================================================

option(MIMIR_BUILD_ARCADE_GAME "Build Mimir Arcade games with native Mimir learning" OFF)
if(MIMIR_BUILD_ARCADE_GAME)
    if(NOT MIMIR_ARCADE_HEADLESS AND NOT MIMIR_ARCADE_SOFTWARE_VIDEO AND NOT MIMIR_VIZ_BACKEND STREQUAL "SFML")
        message(FATAL_ERROR "Mimir Arcade requires MIMIR_VIZ_BACKEND=SFML or MIMIR_ARCADE_HEADLESS=ON")
    endif()
    add_subdirectory(examples/arcade)
endif()

option(MIMIR_BUILD_EVOLUTION_GAME "Build the SFML DNA/RNA evolution example" OFF)
if(MIMIR_BUILD_EVOLUTION_GAME)
    if(NOT MIMIR_VIZ_BACKEND STREQUAL "SFML")
        message(FATAL_ERROR "The evolution example requires MIMIR_VIZ_BACKEND=SFML")
    endif()
    add_subdirectory(examples/evolution)
endif()

option(MIMIR_ENABLE_TESTS "Build unit tests (CTest)" OFF)
if(MIMIR_ENABLE_TESTS)
    include(CTest)
    if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/CMakeLists.txt")
        add_subdirectory(Tests)
        if(TARGET mimir_evolution)
            add_test(NAME Example.Evolution COMMAND mimir_evolution --self-test)
            set_tests_properties(Example.Evolution PROPERTIES TIMEOUT 60)
        endif()
        message(STATUS "Tests unitaires (CTest): activés")
    else()
        message(STATUS "Tests unitaires (CTest): désactivés (BUILD_TESTING=OFF ou répertoire Tests absent)")
    endif()
else()
    message(STATUS "Tests unitaires (CTest): désactivés (MIMIR_ENABLE_TESTS=OFF)")
endif()

# ============================================================================
# Scripts Lua
# ============================================================================

# Conserver les catégories et modules du langage dans le dossier de build.
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/scripts/lua"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/scripts")

# ============================================================================
# Installation
# ============================================================================

# Installer l'exécutable principal
if(MIMIR_BUILD_CLI)
install(TARGETS mimir mimir_cpu_info
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT Runtime
)
endif()

if(TARGET mimir_static)
    install(TARGETS mimir_static
        RUNTIME DESTINATION bin
    )
endif()

# Installer la bibliothèque
install(TARGETS mimir_core
    EXPORT MimirTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Development
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Runtime NAMELINK_COMPONENT Development
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime
)

# Headers retain their relative includes (Models/, Planning/, include/json.hpp,
# and runtime support headers), including headers not listed as IDE sources.
install(DIRECTORY src/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mimir
    COMPONENT Development
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h" PATTERN "*.cuh" PATTERN "*.inc"
)

set(MIMIR_PACKAGE_WITH_OPENMP OFF)
if(ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    set(MIMIR_PACKAGE_WITH_OPENMP ON)
endif()
set(MIMIR_PACKAGE_WITH_FFMPEG OFF)
if(ENABLE_FFMPEG AND FFMPEG_FOUND)
    set(MIMIR_PACKAGE_WITH_FFMPEG ON)
endif()
set(MIMIR_PACKAGE_WITH_LZ4 OFF)
if(ENABLE_LZ4 AND LZ4_LIBRARY)
    set(MIMIR_PACKAGE_WITH_LZ4 ON)
endif()
set(MIMIR_PACKAGE_WITH_OPENCL OFF)
if(ENABLE_OPENCL AND OPENCL_LIBRARY)
    set(MIMIR_PACKAGE_WITH_OPENCL ON)
endif()
set(MIMIR_PACKAGE_WITH_CUDA OFF)
if(ENABLE_CUDA AND CUDAToolkit_FOUND)
    set(MIMIR_PACKAGE_WITH_CUDA ON)
endif()
set(MIMIR_PACKAGE_WITH_ROCM OFF)
if(ENABLE_ROCM AND HIP_LIBRARY AND ROCBLAS_LIBRARY)
    set(MIMIR_PACKAGE_WITH_ROCM ON)
endif()
configure_package_config_file(cmake/MimirConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/MimirConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Mimir)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/MimirConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT MimirTargets
    FILE MimirTargets.cmake NAMESPACE Mimir::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Mimir COMPONENT Development)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/MimirConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/MimirConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Mimir COMPONENT Development)
install(FILES appimage/mimir.desktop
    DESTINATION ${CMAKE_INSTALL_DATADIR}/applications COMPONENT Runtime)
install(FILES assets/viz/mimir.svg
    DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor/scalable/apps COMPONENT Runtime)
install(FILES LICENSE COPYRIGHT
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/mimir COMPONENT Runtime)
install(DIRECTORY docs/licenses/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/mimir/third-party COMPONENT Runtime
    FILES_MATCHING PATTERN "*.txt")

# Installer les scripts Lua
install(DIRECTORY scripts/lua/
    DESTINATION share/mimir/scripts/lua
    COMPONENT Runtime
    FILES_MATCHING PATTERN "*.lua"
)

# Installer la documentation
install(DIRECTORY docs/
    DESTINATION share/mimir/docs
    FILES_MATCHING PATTERN "*.md"
)

# ============================================================================
# AppImage Linux portable (build non natif)
# ============================================================================

if(MIMIR_BUILD_CLI AND UNIX AND NOT APPLE AND NOT MIMIR_APPIMAGE_INNER_BUILD)
    set(MIMIR_LINUXDEPLOY "" CACHE FILEPATH
        "Path to linuxdeploy or linuxdeploy-x86_64.AppImage")
    if(MIMIR_LINUXDEPLOY)
        set(_MIMIR_LINUXDEPLOY "${MIMIR_LINUXDEPLOY}")
    else()
        find_program(_MIMIR_LINUXDEPLOY
            NAMES linuxdeploy linuxdeploy-x86_64.AppImage
            HINTS "${CMAKE_CURRENT_SOURCE_DIR}/tools")
    endif()

    set(MIMIR_APPIMAGE_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build_appimage")
    set(MIMIR_APPDIR "${MIMIR_APPIMAGE_BUILD_DIR}/AppDir")
    set(MIMIR_APPIMAGE_DIST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/dist")
    set(MIMIR_APPIMAGE_DESKTOP "${CMAKE_CURRENT_BINARY_DIR}/appimage/mimir.desktop")
    set(MIMIR_APPIMAGE_ICON "${CMAKE_CURRENT_BINARY_DIR}/appimage/mimir.svg")
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" MIMIR_APPIMAGE_ARCH)
    if(MIMIR_APPIMAGE_ARCH MATCHES "^(amd64|x86_64)$")
        set(MIMIR_APPIMAGE_ARCH "x86_64")
        set(MIMIR_APPIMAGE_ENABLE_SIMD ON)
    elseif(MIMIR_APPIMAGE_ARCH MATCHES "^(aarch64|arm64)$")
        set(MIMIR_APPIMAGE_ARCH "aarch64")
        set(MIMIR_APPIMAGE_ENABLE_SIMD OFF)
    else()
        set(MIMIR_APPIMAGE_ENABLE_SIMD OFF)
    endif()

    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/appimage")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/appimage/mimir.desktop" "${MIMIR_APPIMAGE_DESKTOP}" COPYONLY)
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/assets/viz/mimir.svg" "${MIMIR_APPIMAGE_ICON}" COPYONLY)

    if(_MIMIR_LINUXDEPLOY)
        add_custom_target(appimage
            COMMAND ${CMAKE_COMMAND} -E rm -rf "${MIMIR_APPIMAGE_BUILD_DIR}"
            COMMAND ${CMAKE_COMMAND} -S "${CMAKE_CURRENT_SOURCE_DIR}"
                    -B "${MIMIR_APPIMAGE_BUILD_DIR}"
                    -G "${CMAKE_GENERATOR}"
                    -DCMAKE_BUILD_TYPE=Release
                    -DCMAKE_INSTALL_PREFIX=/usr
                    -DMIMIR_APPIMAGE_INNER_BUILD=ON
                    -DMIMIR_PORTABLE_BUILD=ON
                    -DMIMIR_ENABLE_TESTS=OFF
                    -DENABLE_SIMD=${MIMIR_APPIMAGE_ENABLE_SIMD}
                    -DENABLE_VULKAN=ON
                    -DENABLE_OPENCL=ON
                    -DENABLE_CUDA=OFF
                    -DENABLE_ROCM=OFF
                    -DENABLE_SFML=ON
            COMMAND ${CMAKE_COMMAND} --build "${MIMIR_APPIMAGE_BUILD_DIR}"
                    --config Release --target mimir --parallel
            COMMAND ${CMAKE_COMMAND} -E env
                    DESTDIR=${MIMIR_APPDIR}
                    ${CMAKE_COMMAND} --install "${MIMIR_APPIMAGE_BUILD_DIR}"
                    --config Release --prefix /usr --component Runtime
            COMMAND ${CMAKE_COMMAND} -E make_directory "${MIMIR_APPIMAGE_DIST_DIR}"
            COMMAND ${CMAKE_COMMAND} -E env
                    VERSION=${PROJECT_VERSION}
                    ARCH=${MIMIR_APPIMAGE_ARCH}
                    OUTPUT=${MIMIR_APPIMAGE_DIST_DIR}/Mimir-${PROJECT_VERSION}-${MIMIR_APPIMAGE_ARCH}.AppImage
                    "${_MIMIR_LINUXDEPLOY}"
                    --appdir "${MIMIR_APPDIR}"
                    --executable "${MIMIR_APPDIR}/usr/bin/mimir"
                    --desktop-file "${MIMIR_APPIMAGE_DESKTOP}"
                    --icon-file "${MIMIR_APPIMAGE_ICON}"
                    --output appimage
            COMMENT "Building portable Mimir AppImage (no -march=native)"
            USES_TERMINAL
            VERBATIM
        )
    else()
        add_custom_target(appimage
            COMMAND ${CMAKE_COMMAND} -E echo
                    "linuxdeploy not found. Set -DMIMIR_LINUXDEPLOY=/path/to/linuxdeploy-x86_64.AppImage"
            COMMAND ${CMAKE_COMMAND} -E false
            COMMENT "Cannot build AppImage without linuxdeploy"
            VERBATIM
        )
    endif()
endif()

# ============================================================================
# Résumé de la configuration
# ============================================================================

message(STATUS "")
message(STATUS "╔═══════════════════════════════════════════════════════════════╗")
message(STATUS "║          Mímir Framework v${PROJECT_VERSION} - Configuration               ║")
message(STATUS "╚═══════════════════════════════════════════════════════════════╝")
message(STATUS "")
message(STATUS "Build type:          ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Compiler:        ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "C++ Standard:        C++${CMAKE_CXX_STANDARD}")
message(STATUS "")
message(STATUS "Features:")
message(STATUS "  SIMD (runtime ISA):   ${ENABLE_SIMD}")
message(STATUS "  OpenMP:            ${ENABLE_OPENMP}")
message(STATUS "  Vulkan Compute:    ${ENABLE_VULKAN}")
message(STATUS "  OpenCL Compute:    ${ENABLE_OPENCL}")
message(STATUS "  CUDA Compute:      ${ENABLE_CUDA}")
message(STATUS "  ROCm Compute:      ${ENABLE_ROCM}")
message(STATUS "  LZ4 Compression:   ${ENABLE_LZ4}")
message(STATUS "  REST Bridge:       ${ENABLE_SCRIPTING_REST}")
message(STATUS "  Rust Bridge:       ${ENABLE_SCRIPTING_RUST}")
message(STATUS "  JavaScript Bridge: ${ENABLE_SCRIPTING_JS}")
message(STATUS "  C# Bridge:         ${ENABLE_SCRIPTING_CSHARP}")
message(STATUS "")
message(STATUS "Build options:")
message(STATUS "  CLI/tools:         ${MIMIR_BUILD_CLI}")
message(STATUS "  Shared library:    ${BUILD_SHARED_LIBS}")
message(STATUS "  Examples:          ${BUILD_EXAMPLES}")
message(STATUS "")
message(STATUS "Install prefix:      ${CMAKE_INSTALL_PREFIX}")
message(STATUS "")

set_source_files_properties(src/runtimes/tpu/TpuRuntime.cpp PROPERTIES
    COMPILE_DEFINITIONS "MIMIR_TPU_WORKER=\"${CMAKE_CURRENT_SOURCE_DIR}/src/runtimes/tpu/worker.py\"")

install(FILES src/runtimes/tpu/worker.py DESTINATION share/mimir/tpu COMPONENT Runtime)

if(ENABLE_SCRIPTING_RUST)
    target_include_directories(mimir_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    if(TARGET mimir_core_static)
        target_include_directories(mimir_core_static PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    endif()
endif()
