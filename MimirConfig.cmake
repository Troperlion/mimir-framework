
####### Expanded from @PACKAGE_INIT@ by configure_package_config_file() #######
####### Any changes to this file will be overwritten by the next CMake run ####
####### The input file was MimirConfig.cmake.in                            ########

get_filename_component(PACKAGE_PREFIX_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../" ABSOLUTE)

macro(set_and_check _var _file)
  set(${_var} "${_file}")
  if(NOT EXISTS "${_file}")
    message(FATAL_ERROR "File or directory ${_file} referenced by variable ${_var} does not exist !")
  endif()
endmacro()

macro(check_required_components _NAME)
  foreach(comp ${${_NAME}_FIND_COMPONENTS})
    if(NOT ${_NAME}_${comp}_FOUND)
      if(${_NAME}_FIND_REQUIRED_${comp})
        set(${_NAME}_FOUND FALSE)
      endif()
    endif()
  endforeach()
endmacro()

####################################################################################

include(CMakeFindDependencyMacro)
find_dependency(SQLite3 3.24)
# Lua's major/minor API is an ABI boundary; patch releases remain compatible.
find_dependency(Lua 5.3 EXACT)
find_dependency(Threads)

# CMake's FindLua does not provide an imported target on all supported versions.
# Recreate this dependency on the consumer's machine instead of embedding the
# absolute Lua paths from the machine that compiled Mimir.
if(NOT TARGET Mimir::Lua)
    add_library(Mimir::Lua INTERFACE IMPORTED)
    set_target_properties(Mimir::Lua PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${LUA_INCLUDE_DIR}"
        INTERFACE_LINK_LIBRARIES "${LUA_LIBRARIES}")
endif()

if(ON)
    find_dependency(OpenMP COMPONENTS CXX)
endif()
if(OFF)
    find_dependency(MPI COMPONENTS CXX)
endif()
if(ON)
    find_dependency(Vulkan)
endif()
if(OFF)
    find_dependency(CUDAToolkit)
endif()
if(ON)
    find_dependency(OpenCL)
    if(NOT TARGET Mimir::OpenCL)
        add_library(Mimir::OpenCL INTERFACE IMPORTED)
        set_target_properties(Mimir::OpenCL PROPERTIES
            INTERFACE_LINK_LIBRARIES OpenCL::OpenCL)
    endif()
endif()
if(ON AND NOT TARGET Mimir::LZ4)
    find_path(Mimir_LZ4_INCLUDE_DIR NAMES lz4.h)
    find_library(Mimir_LZ4_LIBRARY NAMES lz4)
    if(NOT Mimir_LZ4_LIBRARY OR NOT Mimir_LZ4_INCLUDE_DIR)
        set(Mimir_FOUND FALSE)
        set(Mimir_NOT_FOUND_MESSAGE "This Mimir library requires the LZ4 development package")
        return()
    endif()
    add_library(Mimir::LZ4 UNKNOWN IMPORTED)
    set_target_properties(Mimir::LZ4 PROPERTIES
        IMPORTED_LOCATION "${Mimir_LZ4_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${Mimir_LZ4_INCLUDE_DIR}")
endif()
if(OFF AND NOT TARGET Mimir::ROCm)
    find_path(Mimir_HIP_INCLUDE_DIR NAMES hip/hip_runtime.h
        HINTS "${Mimir_ROCM_ROOT}" "$ENV{ROCM_PATH}" /opt/rocm /usr/local/rocm
        PATH_SUFFIXES include)
    find_path(Mimir_ROCBLAS_INCLUDE_DIR NAMES rocblas/rocblas.h
        HINTS "${Mimir_ROCM_ROOT}" "$ENV{ROCM_PATH}" /opt/rocm /usr/local/rocm
        PATH_SUFFIXES include)
    find_library(Mimir_HIP_LIBRARY NAMES amdhip64 hip
        HINTS "${Mimir_ROCM_ROOT}" "$ENV{ROCM_PATH}" /opt/rocm /usr/local/rocm
        PATH_SUFFIXES lib lib64)
    find_library(Mimir_ROCBLAS_LIBRARY NAMES rocblas
        HINTS "${Mimir_ROCM_ROOT}" "$ENV{ROCM_PATH}" /opt/rocm /usr/local/rocm
        PATH_SUFFIXES lib lib64)
    if(NOT Mimir_HIP_INCLUDE_DIR OR NOT Mimir_ROCBLAS_INCLUDE_DIR
            OR NOT Mimir_HIP_LIBRARY OR NOT Mimir_ROCBLAS_LIBRARY)
        set(Mimir_FOUND FALSE)
        set(Mimir_NOT_FOUND_MESSAGE "This Mimir library requires HIP and rocBLAS; set Mimir_ROCM_ROOT if needed")
        return()
    endif()
    add_library(Mimir::ROCm INTERFACE IMPORTED)
    set_target_properties(Mimir::ROCm PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${Mimir_HIP_INCLUDE_DIR};${Mimir_ROCBLAS_INCLUDE_DIR}"
        INTERFACE_LINK_LIBRARIES "${Mimir_HIP_LIBRARY};${Mimir_ROCBLAS_LIBRARY}")
endif()

if("SFML" STREQUAL "SFML")
    find_dependency(SFML 3 COMPONENTS Graphics Window System)
endif()
if(ON)
    find_dependency(X11)
endif()
if(ON OR "SFML" MATCHES "^(QT|GTK|WEB)$")
    find_dependency(PkgConfig)
endif()
if(ON)
    pkg_check_modules(FFMPEG QUIET IMPORTED_TARGET
        libavformat libavcodec libavutil libswscale libswresample)
    if(NOT FFMPEG_FOUND)
        set(Mimir_FOUND FALSE)
        set(Mimir_NOT_FOUND_MESSAGE "This Mimir library requires the FFmpeg development packages")
        return()
    endif()
endif()
if("SFML" MATCHES "^(QT|GTK|WEB)$")
    pkg_check_modules(VIZ_CAIRO QUIET IMPORTED_TARGET cairo)
    if(NOT VIZ_CAIRO_FOUND)
        set(Mimir_FOUND FALSE)
        set(Mimir_NOT_FOUND_MESSAGE "This Mimir visualization backend requires Cairo")
        return()
    endif()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/MimirTargets.cmake")
check_required_components(Mimir)
