cmake_minimum_required(VERSION 3.25)
project(DebevecRTX LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

enable_testing()

# Detect compiler target architecture strictly and reject mismatched vcpkg triplets
if(CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x64|AMD64|x86_64)$")
    set(RNL_TARGET_ARCH "x64")
    set(RNL_DEFAULT_FFMPEG_ROOT "C:/tools/ffmpeg-x64")
    set(RNL_ARCH_LABEL "x64")
elseif(CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(ARM64|arm64|aarch64)$"
       OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
    set(RNL_TARGET_ARCH "arm64")
    set(RNL_DEFAULT_FFMPEG_ROOT "C:/tools/ffmpeg")
    set(RNL_ARCH_LABEL "ARM64")
else()
    set(RNL_TARGET_ARCH "x64")
    set(RNL_DEFAULT_FFMPEG_ROOT "C:/tools/ffmpeg-x64")
    set(RNL_ARCH_LABEL "x64")
endif()

if(DEFINED VCPKG_TARGET_TRIPLET AND NOT VCPKG_TARGET_TRIPLET STREQUAL "")
    if(RNL_TARGET_ARCH STREQUAL "x64" AND NOT VCPKG_TARGET_TRIPLET MATCHES "^x64-")
        message(FATAL_ERROR "Compiler targets x64 (${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}) but VCPKG_TARGET_TRIPLET='${VCPKG_TARGET_TRIPLET}'. Configure from a matching vcvars shell.")
    elseif(RNL_TARGET_ARCH STREQUAL "arm64" AND NOT VCPKG_TARGET_TRIPLET MATCHES "^arm64-")
        message(FATAL_ERROR "Compiler targets ARM64 (${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}) but VCPKG_TARGET_TRIPLET='${VCPKG_TARGET_TRIPLET}'. Configure from a matching vcvars shell.")
    endif()
endif()

if(DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{VULKAN_SDK}" RNL_DEFAULT_VULKAN_SDK)
else()
    set(RNL_DEFAULT_VULKAN_SDK "C:/VulkanSDK/1.4.370.0")
endif()

set(VULKAN_SDK_DIR "${RNL_DEFAULT_VULKAN_SDK}" CACHE PATH "LunarG Vulkan SDK root")
set(FFMPEG_ROOT "${RNL_DEFAULT_FFMPEG_ROOT}" CACHE PATH "FFmpeg ${RNL_ARCH_LABEL} root")
set(STREAMLINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/streamline" CACHE PATH "NVIDIA Streamline SDK")
set(SLANG_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/slang" CACHE PATH "Slang root")
message(STATUS "Debevec-RTX target arch: ${RNL_TARGET_ARCH} (VULKAN_SDK_DIR=${VULKAN_SDK_DIR}, FFMPEG_ROOT=${FFMPEG_ROOT})")

find_package(glfw3 CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(TIFF REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(Stb REQUIRED)

# Slang -> SPIR-V compile targets with automatic Ninja DEPFILE tracking
set(SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

set(SLANGC_EXE "${SLANG_ROOT}/bin/slangc.exe")
set(SPIRV_VAL_EXE "${VULKAN_SDK_DIR}/Bin/spirv-val.exe")
set(RTXNS_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rtxns/src/NeuralShading_Shaders")

set(RNL_ALL_SPV_OUTPUTS "")

function(rnl_add_slang_shader out_name src_rel)
    cmake_parse_arguments(ARG "USE_RTXNS;USE_MAIN_ENTRYPOINT" "STAGE;ENTRY;CAPABILITY" "" ${ARGN})
    set(out_spv "${SHADER_OUT_DIR}/${out_name}")
    set(out_dep "${SHADER_OUT_DIR}/${out_name}.d")
    set(src_abs "${CMAKE_CURRENT_SOURCE_DIR}/${src_rel}")

    set(cmd "${SLANGC_EXE}" "${src_abs}"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    if(ARG_USE_RTXNS)
        list(APPEND cmd -I "${RTXNS_SHADER_DIR}")
    endif()
    list(APPEND cmd -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-scalar-layout)
    if(NOT ARG_USE_MAIN_ENTRYPOINT)
        list(APPEND cmd -fvk-use-entrypoint-name)
    endif()
    if(ARG_CAPABILITY)
        list(APPEND cmd -capability "${ARG_CAPABILITY}")
    endif()
    if(ARG_STAGE)
        list(APPEND cmd -stage "${ARG_STAGE}")
    endif()
    if(ARG_ENTRY)
        list(APPEND cmd -entry "${ARG_ENTRY}")
    endif()
    list(APPEND cmd -depfile "${out_dep}" -o "${out_spv}")

    add_custom_command(
        OUTPUT "${out_spv}"
        COMMAND ${cmd}
        COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${out_spv}"
        DEPENDS "${src_abs}"
        DEPFILE "${out_dep}"
        COMMENT "Compiling & validating ${out_name}"
    )
    list(APPEND RNL_ALL_SPV_OUTPUTS "${out_spv}")
    set(RNL_ALL_SPV_OUTPUTS "${RNL_ALL_SPV_OUTPUTS}" PARENT_SCOPE)
endfunction()

rnl_add_slang_shader(rnl_tier1_ref.spv shaders/pt/rnl_tier1_ref.slang
    CAPABILITY "spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV")
rnl_add_slang_shader(rnl_tier2_showcase.spv shaders/pt/rnl_tier2_showcase.slang
    CAPABILITY "spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV")
rnl_add_slang_shader(pflare_ref.spv shaders/post/pflare_ref.slang STAGE compute ENTRY csPost)
rnl_add_slang_shader(p010_pack.spv shaders/post/p010_pack.slang STAGE compute ENTRY csPackP010)
rnl_add_slang_shader(rnl_av1_qmap.spv shaders/post/rnl_av1_qmap.slang STAGE compute ENTRY csAv1QMap)
rnl_add_slang_shader(nrc_train.spv shaders/neural/nrc_train.slang USE_RTXNS STAGE compute ENTRY csNrcTrain)
rnl_add_slang_shader(nrc_adam.spv shaders/neural/nrc_adam.slang USE_RTXNS STAGE compute ENTRY csNrcAdam)
rnl_add_slang_shader(rnl_caustics.spv shaders/pt/rnl_caustics.slang
    CAPABILITY "spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV")
rnl_add_slang_shader(rnl_caustics_resolve.spv shaders/pt/rnl_caustics_resolve.slang STAGE compute ENTRY csCausticResolve)
rnl_add_slang_shader(rnl_tier3_neural.spv shaders/pt/rnl_tier3_neural.slang USE_RTXNS
    CAPABILITY "spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV+spvCooperativeVectorNV")
rnl_add_slang_shader(rnl_tier4_displace.spv shaders/pt/rnl_tier4_displace.slang STAGE compute ENTRY csTier4DisplacePedestal)
rnl_add_slang_shader(rnl_tier4_caustics.spv shaders/pt/rnl_tier4_caustics.slang
    CAPABILITY "spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV")
rnl_add_slang_shader(rnl_tier4_caustics_resolve.spv shaders/pt/rnl_tier4_caustics_resolve.slang STAGE compute ENTRY csTier4CausticResolve)
rnl_add_slang_shader(rnl_tier4_adaptive_prep.spv shaders/neural/rnl_tier4_adaptive_prep.slang)
rnl_add_slang_shader(rnl_tier4_adaptive.spv shaders/pt/rnl_tier4_adaptive.slang USE_RTXNS
    CAPABILITY "spvShaderInvocationReorderMotionNV+spvRayTracingMotionBlurNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV+spvCooperativeVectorNV")
rnl_add_slang_shader(rnl_tier4_ultra.spv shaders/pt/rnl_tier4_ultra.slang USE_RTXNS
    CAPABILITY "spvShaderInvocationReorderMotionNV+spvRayTracingMotionBlurNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV+spvCooperativeVectorNV")
rnl_add_slang_shader(hdr_display_vert.spv shaders/post/hdr_display.slang STAGE vertex ENTRY vsMain)
rnl_add_slang_shader(hdr_display_frag.spv shaders/post/hdr_display.slang STAGE fragment ENTRY fsMain)
rnl_add_slang_shader(hdr_display_composite_frag.spv shaders/post/hdr_display.slang STAGE fragment ENTRY fsCompositeUi)
rnl_add_slang_shader(imgui_scrgb_frag.spv shaders/post/imgui_scrgb.slang USE_MAIN_ENTRYPOINT STAGE fragment ENTRY fsMainScRgb)
rnl_add_slang_shader(imgui_hdr10_frag.spv shaders/post/imgui_scrgb.slang USE_MAIN_ENTRYPOINT STAGE fragment ENTRY fsMainHdr10)

add_custom_target(rnl_shaders ALL DEPENDS ${RNL_ALL_SPV_OUTPUTS})

# Phase 1: RNL Scene Parser, Geometry (GenBox/GenWorm/Xform), Viewfile & Asset Loader
add_library(rnl_scene STATIC
    src/scene/math_types.h
    src/scene/rnl_rgbe_tiff.h
    src/scene/rnl_rgbe_tiff.cpp
    src/scene/rnl_anim_vf.h
    src/scene/rnl_anim_vf.cpp
    src/scene/rnl_rad_parser.h
    src/scene/rnl_rad_parser.cpp
)
target_include_directories(rnl_scene PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(rnl_scene PUBLIC TIFF::TIFF)
target_compile_definitions(rnl_scene PUBLIC
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    RNL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/rnl_source"
    RNL_REFERENCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/rnl_reference"
    RNL_DEFAULT_SHADER_DIR="${SHADER_OUT_DIR}"
)

function(rnl_configure_gpu_target tgt)
    target_include_directories(${tgt} BEFORE PUBLIC "${VULKAN_SDK_DIR}/Include")
    target_include_directories(${tgt} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${STREAMLINE_ROOT}/include"
        "${FFMPEG_ROOT}/include"
        "${Stb_INCLUDE_DIR}"
    )
    target_link_libraries(${tgt} PUBLIC
        rnl_scene
        glfw
        volk::volk
        GPUOpen::VulkanMemoryAllocator
        imgui::imgui
        "${STREAMLINE_ROOT}/lib/${RNL_TARGET_ARCH}/sl.interposer.lib"
        "${FFMPEG_ROOT}/lib/avformat.lib"
        "${FFMPEG_ROOT}/lib/avcodec.lib"
        "${FFMPEG_ROOT}/lib/avutil.lib"
        dxgi
    )
    target_compile_definitions(${tgt} PUBLIC
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        VK_NO_PROTOTYPES
        VK_USE_PLATFORM_WIN32_KHR
    )
endfunction()

# Phase 2: Platform + Renderer
add_library(rnl_renderer STATIC
    src/platform/vk_context.h
    src/platform/vk_context.cpp
    src/renderer/probe_preprocessor.h
    src/renderer/probe_preprocessor.cpp
    src/renderer/as_builder.h
    src/renderer/as_builder.cpp
    src/renderer/spectral_lut.h
    src/renderer/spectral_lut.cpp
    src/renderer/nrc_cache.h
    src/renderer/nrc_cache.cpp
    src/renderer/dlss_wrapper.h
    src/renderer/dlss_wrapper.cpp
    src/renderer/rnl_renderer.h
    src/renderer/rnl_renderer.cpp
    src/renderer/hdr_display.h
    src/renderer/hdr_display.cpp
    src/video/av1_exporter.h
    src/video/av1_exporter.cpp
)
rnl_configure_gpu_target(rnl_renderer)
add_dependencies(rnl_renderer rnl_shaders)

# Shared runtime DLL staging target (used cleanly by both debevec_rtx and test_gpu)
file(GLOB SL_RUNTIME_DLLS CONFIGURE_DEPENDS "${STREAMLINE_ROOT}/bin/${RNL_TARGET_ARCH}/*.dll")
file(GLOB FFMPEG_DLLS CONFIGURE_DEPENDS "${FFMPEG_ROOT}/bin/*.dll")
if(NOT SL_RUNTIME_DLLS)
    message(FATAL_ERROR "No Streamline ${RNL_ARCH_LABEL} runtime DLLs found in ${STREAMLINE_ROOT}/bin/${RNL_TARGET_ARCH}")
endif()
if(NOT FFMPEG_DLLS)
    message(FATAL_ERROR "No FFmpeg ${RNL_ARCH_LABEL} runtime DLLs found in ${FFMPEG_ROOT}/bin")
endif()
add_custom_target(rnl_stage_runtime_dlls ALL
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SL_RUNTIME_DLLS} "${CMAKE_CURRENT_BINARY_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${FFMPEG_DLLS} "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Staging ${RNL_ARCH_LABEL} Streamline and FFmpeg runtime DLLs"
)

add_executable(debevec_rtx
    src/app/main.cpp
    third_party/imgui_backends/imgui_impl_vulkan.cpp
)
target_include_directories(debevec_rtx BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui_backends")
set_source_files_properties(third_party/imgui_backends/imgui_impl_vulkan.cpp PROPERTIES
    COMPILE_DEFINITIONS "IMGUI_IMPL_VULKAN_USE_VOLK"
)
target_link_libraries(debevec_rtx PRIVATE rnl_renderer)
add_dependencies(debevec_rtx rnl_shaders rnl_stage_runtime_dlls)

# Tests
add_executable(test_scene tests/test_scene.cpp)
target_link_libraries(test_scene PRIVATE rnl_scene GTest::gtest GTest::gtest_main)

add_executable(test_gpu tests/test_gpu.cpp)
target_link_libraries(test_gpu PRIVATE rnl_renderer GTest::gtest GTest::gtest_main)
add_dependencies(test_gpu rnl_shaders rnl_stage_runtime_dlls)

include(GoogleTest)
gtest_discover_tests(test_scene)
gtest_discover_tests(test_gpu)
