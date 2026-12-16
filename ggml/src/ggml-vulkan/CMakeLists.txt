cmake_minimum_required(VERSION 3.22.1)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

if (GGML_STATIC AND GGML_VULKAN_SHADERC_SHARED AND UNIX AND NOT APPLE AND NOT CYGWIN)
    message(FATAL_ERROR "GGML_STATIC uses -static and cannot link a shared Shaderc wrapper. Disable GGML_VULKAN_SHADERC_SHARED or GGML_STATIC.")
endif()

find_package(Vulkan COMPONENTS glslc REQUIRED)
# clang-cl's checked STL iterators break the Vulkan backend in Debug builds.
# Set the flag here so the separately built Shaderc library uses the same STL ABI.
if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    string(APPEND CMAKE_CXX_FLAGS " -D_ITERATOR_DEBUG_LEVEL=0")
endif()

include(cmake/shaderc.cmake)
ggml_vk_add_shaderc()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Parallel build object files
    add_definitions(/MP)
endif()

function(detect_host_compiler)
    if (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        find_program(HOST_C_COMPILER NAMES cl gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES cl g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    else()
        find_program(HOST_C_COMPILER NAMES gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    endif()
    set(HOST_C_COMPILER "${HOST_C_COMPILER}" PARENT_SCOPE)
    set(HOST_CXX_COMPILER "${HOST_CXX_COMPILER}" PARENT_SCOPE)
endfunction()

# Test a shader extension against the shader compiler and define the matching
# GGML_VULKAN_*_GLSLC_SUPPORT macro, so the shader variants and the C++ pipeline
# creation that depend on it are both enabled. Without this the cooperative-matrix
# shader family (and the RDNA3 fragment layout probe) is compiled out.
# Parameters:
#  EXTENSION_NAME - Name of the extension to test (e.g. "GL_EXT_integer_dot_product")
#  TEST_SHADER_FILE - Path to the test shader file
#  RESULT_VARIABLE - Name of the variable to set (ON/OFF) based on test result
function(test_shader_extension_support EXTENSION_NAME TEST_SHADER_FILE RESULT_VARIABLE)
    # A probe whose source is missing would otherwise be reported as "supported"
    # (glslc fails with a message that is not "extension not supported"), so a
    # partially deleted feature-tests/ tree would silently enable shaders that
    # cannot compile. Treat that as a hard configuration error.
    if (NOT EXISTS "${TEST_SHADER_FILE}")
        message(FATAL_ERROR
            "Vulkan shader-extension probe shader is missing: ${TEST_SHADER_FILE}\n"
            "Every GGML_VULKAN_*_GLSLC_SUPPORT probe needs its source under "
            "ggml/src/ggml-vulkan/vulkan-shaders/feature-tests/.")
    endif()

    # Record every define this build *considered*, so the invariant below can tell
    # "probed and unsupported" apart from "never probed at all" (the upstream-sync
    # failure mode, where the whole block disappeared and nothing was reported).
    set(_probed_defines ${VULKAN_PROBED_GLSLC_DEFINES} ${RESULT_VARIABLE})
    set(VULKAN_PROBED_GLSLC_DEFINES "${_probed_defines}" PARENT_SCOPE)

    execute_process(
        COMMAND ${Vulkan_GLSLC_EXECUTABLE} -o - -fshader-stage=compute --target-env=vulkan1.3 "${TEST_SHADER_FILE}"
        OUTPUT_VARIABLE glslc_output
        ERROR_VARIABLE glslc_error
    )

    if (${glslc_error} MATCHES ".*extension not supported: ${EXTENSION_NAME}.*")
        message(STATUS "${EXTENSION_NAME} not supported by glslc")
        set(${RESULT_VARIABLE} OFF PARENT_SCOPE)
    else()
        if (NOT "${glslc_error}" STREQUAL "")
            message(WARNING
                "glslc reported an error probing ${EXTENSION_NAME} that is not an "
                "unsupported-extension rejection:\n${glslc_error}\n"
                "Assuming support; if this is a broken probe the shader build will fail.")
        endif()
        message(STATUS "${EXTENSION_NAME} supported by glslc")
        set(${RESULT_VARIABLE} ON PARENT_SCOPE)
        target_compile_definitions(ggml-vulkan PRIVATE ${RESULT_VARIABLE})

        # Ensure the extension support is forwarded to vulkan-shaders-gen
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -D${RESULT_VARIABLE}=ON)
        set(VULKAN_SHADER_GEN_CMAKE_ARGS "${VULKAN_SHADER_GEN_CMAKE_ARGS}" PARENT_SCOPE)
    endif()
endfunction()

ggml_add_backend_library(ggml-vulkan
                         ggml-vulkan.cpp
                         ../../include/ggml-vulkan.h
                         ggml-vulkan-types.h
                         ggml-vulkan-push-constants.h
                         ggml-vulkan-common.h
                         ggml-vulkan-buffers.cpp
                         ggml-vulkan-comm.cpp
                         ggml-vulkan-debug.cpp
                        )

# hide symbols, so dlclosed duplicate copies cannot interpose them
set_target_properties(ggml-vulkan PROPERTIES
                      CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)

target_link_libraries(ggml-vulkan PRIVATE Vulkan::Vulkan)
target_include_directories(ggml-vulkan PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

test_shader_extension_support(
    "GL_KHR_cooperative_matrix"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat.comp"
    "GGML_VULKAN_COOPMAT_GLSLC_SUPPORT"
)

test_shader_extension_support(
    "GL_NV_cooperative_matrix2"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat2.comp"
    "GGML_VULKAN_COOPMAT2_GLSLC_SUPPORT"
)

test_shader_extension_support(
    "GL_NV_cooperative_matrix_decode_vector"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat2_decode_vector.comp"
    "GGML_VULKAN_COOPMAT2_DECODE_VECTOR_GLSLC_SUPPORT"
)

test_shader_extension_support(
    "GL_EXT_cooperative_matrix_maintenance1"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat_maintenance1.comp"
    "GGML_VULKAN_COOPMAT_MAINTENANCE1_GLSLC_SUPPORT"
)

test_shader_extension_support(
    "GL_EXT_integer_dot_product"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/integer_dot.comp"
    "GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT"
)

test_shader_extension_support(
    "GL_EXT_bfloat16"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/bfloat16.comp"
    "GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT"
)

test_shader_extension_support(
    "GL_EXT_float_e2m1"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/float_e2m1.comp"
    "GGML_VULKAN_FLOAT_E2M1_GLSLC_SUPPORT"
)

test_shader_extension_support(
    "GL_EXT_float_e4m3"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/float_e4m3.comp"
    "GGML_VULKAN_FLOAT_E4M3_GLSLC_SUPPORT"
)

# Invariant: every GGML_VULKAN_*_GLSLC_SUPPORT macro the C++ or the shader generator
# tests must be one this build actually probed. Upstream's CMakeLists.txt does not
# have these probes, so taking it wholesale in a sync deletes them: all the guarded
# blocks then compile out, the cooperative-matrix shader family is never generated,
# and the MoE matmul fusions decline silently -- which cost 14% of prefill with every
# test still green. "Unsupported toolchain" is fine and stays a status message;
# "nobody ever asked" is a configuration bug and stops the build here.
set(_vk_support_define_regex "GGML_VULKAN_[A-Z0-9_]+_GLSLC_SUPPORT")
set(_vk_support_referenced "")
foreach(_vk_src ggml-vulkan.cpp vulkan-shaders/vulkan-shaders-gen.cpp)
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/${_vk_src}" _vk_lines
         REGEX "${_vk_support_define_regex}")
    foreach(_vk_line IN LISTS _vk_lines)
        string(REGEX MATCHALL "${_vk_support_define_regex}" _vk_hits "${_vk_line}")
        list(APPEND _vk_support_referenced ${_vk_hits})
    endforeach()
endforeach()
list(REMOVE_DUPLICATES _vk_support_referenced)
list(SORT _vk_support_referenced)

set(_vk_probed ${VULKAN_PROBED_GLSLC_DEFINES})
list(REMOVE_DUPLICATES _vk_probed)
list(SORT _vk_probed)

foreach(_vk_define IN LISTS _vk_support_referenced)
    if (NOT _vk_define IN_LIST _vk_probed)
        set(_vk_missing_invariant "${_vk_missing_invariant} ${_vk_define}")
    endif()
endforeach()

if (_vk_missing_invariant)
    message(FATAL_ERROR
        "Vulkan shader-extension probes are missing for macros the code tests:"
        "${_vk_missing_invariant}\n"
        "Add a test_shader_extension_support() call for each, or the guarded shader "
        "variants (and the pipelines that need them) will be compiled out silently.")
endif()

message(STATUS "Vulkan shader-extension probes: ${_vk_probed}")


# UmaLLama: FA quant-KV dequant-scratch gate calls common::host_available_ram().
# host-ram.cpp is in common/, but linking ggml-vulkan against llama-common creates a
# cyclic dep (llama-common already depends on ggml-vulkan). Compile the single TU
# directly into ggml-vulkan instead. The function is small and self-contained.
target_include_directories(ggml-vulkan PRIVATE ${CMAKE_SOURCE_DIR}/common)
target_sources(ggml-vulkan PRIVATE ${CMAKE_SOURCE_DIR}/common/host-ram.cpp)

if (GGML_VULKAN_CHECK_RESULTS)
    add_compile_definitions(GGML_VULKAN_CHECK_RESULTS)
    # the result-checking path computes a CPU reference graph via
    # ggml_graph_compute_with_ctx(), which is defined in ggml-cpu
    target_link_libraries(ggml-vulkan PRIVATE ggml-cpu)
endif()

if (GGML_VULKAN_DEBUG)
    add_compile_definitions(GGML_VULKAN_DEBUG)
endif()

if (GGML_VULKAN_MEMORY_DEBUG)
    add_compile_definitions(GGML_VULKAN_MEMORY_DEBUG)
endif()

if (GGML_VULKAN_SHADER_DEBUG_INFO)
    add_compile_definitions(GGML_VULKAN_SHADER_DEBUG_INFO)
endif()

if (GGML_VULKAN_VALIDATE)
    add_compile_definitions(GGML_VULKAN_VALIDATE)
endif()

if (GGML_VULKAN_RUN_TESTS)
    add_compile_definitions(GGML_VULKAN_RUN_TESTS)
    # the test path also calls ggml_graph_compute_with_ctx() (ggml-cpu)
    target_link_libraries(ggml-vulkan PRIVATE ggml-cpu)
endif()

# Set up toolchain for host compilation whether cross-compiling or not
if (CMAKE_CROSSCOMPILING)
    if (GGML_VULKAN_SHADERS_GEN_TOOLCHAIN)
        set(HOST_CMAKE_TOOLCHAIN_FILE ${GGML_VULKAN_SHADERS_GEN_TOOLCHAIN})
    else()
        detect_host_compiler()
        if (NOT HOST_C_COMPILER OR NOT HOST_CXX_COMPILER)
            message(FATAL_ERROR "Host compiler not found")
        else()
            message(STATUS "Host compiler: ${HOST_C_COMPILER} ${HOST_CXX_COMPILER}")
        endif()
        configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/host-toolchain.cmake.in ${CMAKE_BINARY_DIR}/host-toolchain.cmake @ONLY)
        set(HOST_CMAKE_TOOLCHAIN_FILE ${CMAKE_BINARY_DIR}/host-toolchain.cmake)
    endif()
else()
    # For non-cross-compiling, use empty toolchain (use host compiler)
    set(HOST_CMAKE_TOOLCHAIN_FILE "")
endif()

include(ExternalProject)

if (CMAKE_CROSSCOMPILING)
    list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DCMAKE_TOOLCHAIN_FILE=${HOST_CMAKE_TOOLCHAIN_FILE})
    message(STATUS "vulkan-shaders-gen toolchain file: ${HOST_CMAKE_TOOLCHAIN_FILE}")
endif()

ExternalProject_Add(
    vulkan-shaders-gen
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen
    CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/$<CONFIG>
               -DCMAKE_INSTALL_BINDIR=.
               -DCMAKE_BUILD_TYPE=$<CONFIG>
               ${VULKAN_SHADER_GEN_CMAKE_ARGS}

    BUILD_COMMAND ${CMAKE_COMMAND} --build . --config $<CONFIG>
    BUILD_ALWAYS  TRUE

    # NOTE: When DESTDIR is set using Makefile generators and
    # "make install" triggers the build step, vulkan-shaders-gen
    # would be installed into the DESTDIR prefix, so it is unset
    # to ensure that does not happen.

    INSTALL_COMMAND ${CMAKE_COMMAND} -E env --unset=DESTDIR
                    ${CMAKE_COMMAND} --install . --config $<CONFIG>
)

set (_ggml_vk_host_suffix $<IF:$<STREQUAL:${CMAKE_HOST_SYSTEM_NAME},Windows>,.exe,>)
set (_ggml_vk_genshaders_dir "${CMAKE_BINARY_DIR}/$<CONFIG>")
set (_ggml_vk_genshaders_cmd "${_ggml_vk_genshaders_dir}/vulkan-shaders-gen${_ggml_vk_host_suffix}")
set (_ggml_vk_header     "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shaders.hpp")
set (_ggml_vk_input_dir  "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders")

file(GLOB _ggml_vk_shader_files CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.comp")
set_source_files_properties(${_ggml_vk_shader_files} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-vulkan PRIVATE ${_ggml_vk_shader_files})

# Because external projects do not provide source-level tracking,
# the vulkan-shaders-gen sources need to be explicitly added to
# ensure that changes will cascade into shader re-generation.

file(GLOB _ggml_vk_shaders_gen_sources
          CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.cpp"
                            "${_ggml_vk_input_dir}/*.h")

set(variants "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shader-variants.cpp")
add_custom_command(
    OUTPUT ${_ggml_vk_header} ${variants}
    COMMAND ${_ggml_vk_genshaders_cmd} ${_ggml_vk_header} ${variants}
    DEPENDS ${_ggml_vk_shaders_gen_sources} vulkan-shaders-gen
    COMMENT "Generate Vulkan shader variant definitions"
    VERBATIM)

set(sources "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shader-sources.cpp")
file(GLOB includes CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.glsl")
add_custom_command(
    OUTPUT ${sources}
    COMMAND ${CMAKE_COMMAND} -DINPUT_DIR=${_ggml_vk_input_dir} -DOUTPUT=${sources}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    DEPENDS ${_ggml_vk_shader_files} ${includes} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    COMMENT "Embed Vulkan shader sources"
    VERBATIM)

target_sources(ggml-vulkan PRIVATE ${_ggml_vk_header} ${variants})
target_include_directories(ggml-vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
source_group("Generated Vulkan shaders" FILES ${_ggml_vk_header} ${variants} ${sources})

if (GGML_VULKAN_SHADERC_SHARED)
    # A shared library exports only ggml_vk_compile_shader, so the Shaderc, glslang and SPIRV-Tools symbols cannot clash with other copies in a static link.
    add_library(ggml-vulkan-shaderc SHARED ggml-vulkan-shaderc.cpp ${sources})
    target_compile_definitions(ggml-vulkan-shaderc PRIVATE GGML_VK_SHADERC_BUILD PUBLIC GGML_VK_SHADERC_SHARED)
    set_target_properties(ggml-vulkan-shaderc PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_link_libraries(ggml-vulkan-shaderc PRIVATE ggml-vulkan::shaderc)
    target_link_libraries(ggml-vulkan PRIVATE ggml-vulkan-shaderc)
    install(TARGETS ggml-vulkan-shaderc EXPORT ggml-vulkan-shaderc-targets)
    install(EXPORT ggml-vulkan-shaderc-targets NAMESPACE ggml:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ggml)
else()
    target_sources(ggml-vulkan PRIVATE ggml-vulkan-shaderc.cpp ${sources})
    target_link_libraries(ggml-vulkan PRIVATE ggml-vulkan::shaderc)
endif()
