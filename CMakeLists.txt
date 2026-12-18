cmake_minimum_required(VERSION 3.25)
project(DebevecRTX LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

enable_testing()

if(VCPKG_TARGET_TRIPLET MATCHES "^x64-"
   OR CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x64|AMD64|x86_64)$")
    set(RNL_TARGET_ARCH "x64")
    set(RNL_DEFAULT_FFMPEG_ROOT "C:/tools/ffmpeg-x64")
    set(RNL_ARCH_LABEL "x64")
else()
    set(RNL_TARGET_ARCH "arm64")
    set(RNL_DEFAULT_FFMPEG_ROOT "C:/tools/ffmpeg")
    set(RNL_ARCH_LABEL "ARM64")
endif()

set(VULKAN_SDK_DIR "C:/VulkanSDK/1.4.370.0" CACHE PATH "LunarG Vulkan SDK root")
set(FFMPEG_ROOT "${RNL_DEFAULT_FFMPEG_ROOT}" CACHE PATH "FFmpeg ${RNL_ARCH_LABEL} root")
set(STREAMLINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/streamline" CACHE PATH "NVIDIA Streamline SDK")
set(SLANG_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/slang" CACHE PATH "Slang root")
message(STATUS "Debevec-RTX target arch: ${RNL_TARGET_ARCH} (FFMPEG_ROOT=${FFMPEG_ROOT})")

find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(TIFF REQUIRED)
find_package(tinyexr CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(Stb REQUIRED)

# Slang -> SPIR-V compile targets
set(SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

set(SLANGC_EXE "${SLANG_ROOT}/bin/slangc.exe")
set(SPIRV_VAL_EXE "${VULKAN_SDK_DIR}/Bin/spirv-val.exe")

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier1_ref.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier1_ref.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -capability spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV
        -o "${SHADER_OUT_DIR}/rnl_tier1_ref.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier1_ref.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier1_ref.slang"
    COMMENT "Compiling & validating rnl_tier1_ref.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier2_showcase.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier2_showcase.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -capability spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV
        -o "${SHADER_OUT_DIR}/rnl_tier2_showcase.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier2_showcase.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier2_showcase.slang"
    COMMENT "Compiling & validating rnl_tier2_showcase.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/pflare_ref.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/pflare_ref.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csPost
        -o "${SHADER_OUT_DIR}/pflare_ref.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/pflare_ref.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/pflare_ref.slang"
    COMMENT "Compiling & validating pflare_ref.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/p010_pack.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/p010_pack.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csPackP010
        -o "${SHADER_OUT_DIR}/p010_pack.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/p010_pack.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/p010_pack.slang"
    COMMENT "Compiling & validating p010_pack.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_av1_qmap.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/rnl_av1_qmap.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csAv1QMap
        -o "${SHADER_OUT_DIR}/rnl_av1_qmap.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_av1_qmap.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/rnl_av1_qmap.slang"
    COMMENT "Compiling & validating rnl_av1_qmap.spv"
)

set(RTXNS_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rtxns/src/NeuralShading_Shaders")

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/nrc_train.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/neural/nrc_train.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -I "${RTXNS_SHADER_DIR}"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csNrcTrain
        -o "${SHADER_OUT_DIR}/nrc_train.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/nrc_train.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/nrc_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/neural/nrc_train.slang"
    COMMENT "Compiling & validating nrc_train.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/nrc_adam.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/neural/nrc_adam.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -I "${RTXNS_SHADER_DIR}"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csNrcAdam
        -o "${SHADER_OUT_DIR}/nrc_adam.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/nrc_adam.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/nrc_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/neural/nrc_adam.slang"
    COMMENT "Compiling & validating nrc_adam.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_caustics.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_caustics.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -capability spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV
        -o "${SHADER_OUT_DIR}/rnl_caustics.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_caustics.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/spectral_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_caustics.slang"
    COMMENT "Compiling & validating rnl_caustics.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_caustics_resolve.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_caustics_resolve.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csCausticResolve
        -o "${SHADER_OUT_DIR}/rnl_caustics_resolve.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_caustics_resolve.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_caustics_resolve.slang"
    COMMENT "Compiling & validating rnl_caustics_resolve.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier3_neural.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier3_neural.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -I "${RTXNS_SHADER_DIR}"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -capability spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV+spvCooperativeVectorNV
        -o "${SHADER_OUT_DIR}/rnl_tier3_neural.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier3_neural.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/spectral_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/nrc_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier3_neural.slang"
    COMMENT "Compiling & validating rnl_tier3_neural.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier4_displace.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_displace.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csTier4DisplacePedestal
        -o "${SHADER_OUT_DIR}/rnl_tier4_displace.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier4_displace.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_displace.slang"
    COMMENT "Compiling & validating rnl_tier4_displace.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier4_caustics.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_caustics.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -capability spvShaderInvocationReorderNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV
        -o "${SHADER_OUT_DIR}/rnl_tier4_caustics.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier4_caustics.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/spectral_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/tier4_params.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_caustics.slang"
    COMMENT "Compiling & validating rnl_tier4_caustics.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier4_caustics_resolve.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_caustics_resolve.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage compute -entry csTier4CausticResolve
        -o "${SHADER_OUT_DIR}/rnl_tier4_caustics_resolve.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier4_caustics_resolve.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_caustics_resolve.slang"
    COMMENT "Compiling & validating rnl_tier4_caustics_resolve.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier4_adaptive_prep.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/neural/rnl_tier4_adaptive_prep.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -o "${SHADER_OUT_DIR}/rnl_tier4_adaptive_prep.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier4_adaptive_prep.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/neural/rnl_tier4_adaptive_prep.slang"
    COMMENT "Compiling & validating rnl_tier4_adaptive_prep.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier4_adaptive.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_adaptive.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -I "${RTXNS_SHADER_DIR}"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -capability spvShaderInvocationReorderMotionNV+spvRayTracingMotionBlurNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV+spvCooperativeVectorNV
        -o "${SHADER_OUT_DIR}/rnl_tier4_adaptive.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier4_adaptive.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/spectral_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/nrc_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/tier4_params.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_adaptive.slang"
    COMMENT "Compiling & validating rnl_tier4_adaptive.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/rnl_tier4_ultra.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_ultra.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -I "${RTXNS_SHADER_DIR}"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -capability spvShaderInvocationReorderMotionNV+spvRayTracingMotionBlurNV+spvRayTracingLinearSweptSpheresGeometryNV+spvRayTracingSpheresGeometryNV+spvRayTracingClusterAccelerationStructureNV+spvCooperativeVectorNV
        -o "${SHADER_OUT_DIR}/rnl_tier4_ultra.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/rnl_tier4_ultra.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/rad_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/spectral_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/nrc_common.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/tier4_params.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pt/rnl_tier4_ultra.slang"
    COMMENT "Compiling & validating rnl_tier4_ultra.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/hdr_display_vert.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/hdr_display.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage vertex -entry vsMain
        -o "${SHADER_OUT_DIR}/hdr_display_vert.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/hdr_display_vert.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/hdr_display.slang"
    COMMENT "Compiling & validating hdr_display_vert.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/hdr_display_frag.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/hdr_display.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage fragment -entry fsMain
        -o "${SHADER_OUT_DIR}/hdr_display_frag.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/hdr_display_frag.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/hdr_display.slang"
    COMMENT "Compiling & validating hdr_display_frag.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/hdr_display_composite_frag.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/hdr_display.slang"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name -fvk-use-scalar-layout
        -stage fragment -entry fsCompositeUi
        -o "${SHADER_OUT_DIR}/hdr_display_composite_frag.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/hdr_display_composite_frag.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/hdr_display.slang"
    COMMENT "Compiling & validating hdr_display_composite_frag.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/imgui_scrgb_frag.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/imgui_scrgb.slang"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-scalar-layout
        -stage fragment -entry fsMainScRgb
        -o "${SHADER_OUT_DIR}/imgui_scrgb_frag.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/imgui_scrgb_frag.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/imgui_scrgb.slang"
    COMMENT "Compiling & validating imgui_scrgb_frag.spv"
)

add_custom_command(
    OUTPUT "${SHADER_OUT_DIR}/imgui_hdr10_frag.spv"
    COMMAND "${SLANGC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/imgui_scrgb.slang"
        -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-scalar-layout
        -stage fragment -entry fsMainHdr10
        -o "${SHADER_OUT_DIR}/imgui_hdr10_frag.spv"
    COMMAND "${SPIRV_VAL_EXE}" --target-env vulkan1.4 "${SHADER_OUT_DIR}/imgui_hdr10_frag.spv"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/post/imgui_scrgb.slang"
    COMMENT "Compiling & validating imgui_hdr10_frag.spv"
)

add_custom_target(rnl_shaders ALL DEPENDS
    "${SHADER_OUT_DIR}/rnl_tier1_ref.spv"
    "${SHADER_OUT_DIR}/rnl_tier2_showcase.spv"
    "${SHADER_OUT_DIR}/pflare_ref.spv"
    "${SHADER_OUT_DIR}/p010_pack.spv"
    "${SHADER_OUT_DIR}/rnl_av1_qmap.spv"
    "${SHADER_OUT_DIR}/nrc_train.spv"
    "${SHADER_OUT_DIR}/nrc_adam.spv"
    "${SHADER_OUT_DIR}/rnl_caustics.spv"
    "${SHADER_OUT_DIR}/rnl_caustics_resolve.spv"
    "${SHADER_OUT_DIR}/rnl_tier3_neural.spv"
    "${SHADER_OUT_DIR}/rnl_tier4_displace.spv"
    "${SHADER_OUT_DIR}/rnl_tier4_caustics.spv"
    "${SHADER_OUT_DIR}/rnl_tier4_caustics_resolve.spv"
    "${SHADER_OUT_DIR}/rnl_tier4_adaptive_prep.spv"
    "${SHADER_OUT_DIR}/rnl_tier4_adaptive.spv"
    "${SHADER_OUT_DIR}/rnl_tier4_ultra.spv"
    "${SHADER_OUT_DIR}/hdr_display_vert.spv"
    "${SHADER_OUT_DIR}/hdr_display_frag.spv"
    "${SHADER_OUT_DIR}/hdr_display_composite_frag.spv"
    "${SHADER_OUT_DIR}/imgui_scrgb_frag.spv"
    "${SHADER_OUT_DIR}/imgui_hdr10_frag.spv"
)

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
target_link_libraries(rnl_scene PUBLIC
    glm::glm
    TIFF::TIFF
    unofficial::tinyexr::tinyexr
    nlohmann_json::nlohmann_json
)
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

add_executable(debevec_rtx
    src/app/main.cpp
    third_party/imgui_backends/imgui_impl_vulkan.cpp
)
set_source_files_properties(third_party/imgui_backends/imgui_impl_vulkan.cpp PROPERTIES
    COMPILE_DEFINITIONS "IMGUI_IMPL_VULKAN_USE_VOLK"
)
target_link_libraries(debevec_rtx PRIVATE rnl_renderer)
add_dependencies(debevec_rtx rnl_shaders)

# Copy runtime Streamline & FFmpeg DLLs next to binaries
file(GLOB SL_RUNTIME_DLLS "${STREAMLINE_ROOT}/bin/${RNL_TARGET_ARCH}/*.dll")
file(GLOB FFMPEG_DLLS "${FFMPEG_ROOT}/bin/*.dll")
if(NOT SL_RUNTIME_DLLS)
    message(FATAL_ERROR "No Streamline ${RNL_ARCH_LABEL} runtime DLLs found in ${STREAMLINE_ROOT}/bin/${RNL_TARGET_ARCH}")
endif()
if(NOT FFMPEG_DLLS)
    message(FATAL_ERROR "No FFmpeg ${RNL_ARCH_LABEL} runtime DLLs found in ${FFMPEG_ROOT}/bin")
endif()
add_custom_command(TARGET debevec_rtx POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SL_RUNTIME_DLLS} "$<TARGET_FILE_DIR:debevec_rtx>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${FFMPEG_DLLS} "$<TARGET_FILE_DIR:debevec_rtx>"
    COMMENT "Staging ${RNL_ARCH_LABEL} Streamline and FFmpeg runtime DLLs"
)

# Tests
add_executable(test_scene tests/test_scene.cpp)
target_link_libraries(test_scene PRIVATE rnl_scene GTest::gtest GTest::gtest_main)

add_executable(test_gpu tests/test_gpu.cpp)
target_link_libraries(test_gpu PRIVATE rnl_renderer GTest::gtest GTest::gtest_main)
add_dependencies(test_gpu rnl_shaders debevec_rtx)

include(GoogleTest)
gtest_discover_tests(test_scene)
gtest_discover_tests(test_gpu)
