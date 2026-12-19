#include "renderer/as_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace rnl {

namespace {

std::vector<uint32_t> loadSpvWordsAs(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint32_t> w(sz / 4);
    ifs.read(reinterpret_cast<char*>(w.data()), sz);
    return w;
}

VkTransformMatrixKHR makeHeroTransform(float angleRad, float liftY) {
    float c = std::cos(angleRad);
    float s = std::sin(angleRad);
    return VkTransformMatrixKHR{{
        { c, 0.0f, s, 0.0f },
        { 0.0f, 1.0f, 0.0f, liftY },
        { -s, 0.0f, c, 0.0f },
    }};
}

BlasHandle buildSingleAs(
    const VkContext& ctx,
    VkAccelerationStructureTypeKHR asType,
    uint32_t geomCount,
    const VkAccelerationStructureGeometryKHR* geoms,
    const uint32_t* primCounts,
    VkBuildAccelerationStructureFlagsKHR buildFlags)
{
    VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bgi.type = asType;
    bgi.flags = buildFlags;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = geomCount;
    bgi.pGeometries = geoms;

    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(
        ctx.device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &bgi,
        primCounts,
        &sizes);

    BlasHandle out{};
    out.buffer = ctx.createBuffer(
        sizes.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.buffer = out.buffer.buffer;
    asci.size = sizes.accelerationStructureSize;
    asci.type = asType;
    if (vkCreateAccelerationStructureKHR(ctx.device, &asci, nullptr, &out.handle) != VK_SUCCESS) {
        return {};
    }

    VkAccelerationStructureDeviceAddressInfoKHR adai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    adai.accelerationStructure = out.handle;
    out.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &adai);

    AllocatedBuffer scratch = ctx.createBuffer(
        sizes.buildScratchSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        false,
        256);

    bgi.dstAccelerationStructure = out.handle;
    bgi.scratchData.deviceAddress = scratch.deviceAddress;

    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(geomCount);
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> pRanges(geomCount);
    for (uint32_t i = 0; i < geomCount; ++i) {
        ranges[i] = {primCounts[i], 0, 0, 0};
        pRanges[i] = &ranges[i];
    }

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, pRanges.data());
    });

    ctx.destroyBuffer(scratch);
    return out;
}

} // namespace

bool RnlAccelerationStructures::buildFromScene(const VkContext& ctx, const RnlScene& scene, std::string* err, const std::string& shaderDir) {
    if (!ctx.caps.hasLss || !ctx.caps.hasSpheres) {
        if (err) *err = "Device missing VK_NV_ray_tracing_linear_swept_spheres / spheres support";
        return false;
    }

    // Upload materials buffer
    std::vector<GpuMaterial> gpuMats(scene.materials.size());
    for (size_t i = 0; i < scene.materials.size(); ++i) {
        gpuMats[i].color[0] = scene.materials[i].color[0];
        gpuMats[i].color[1] = scene.materials[i].color[1];
        gpuMats[i].color[2] = scene.materials[i].color[2];
        gpuMats[i].type = static_cast<uint32_t>(scene.materials[i].type);
        gpuMats[i].specularity = scene.materials[i].specularity;
        gpuMats[i].roughness = scene.materials[i].roughness;
        gpuMats[i].texture = static_cast<uint32_t>(scene.materials[i].texture);
    }
    materialBuf = ctx.createBuffer(
        gpuMats.size() * sizeof(GpuMaterial),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(materialBuf, gpuMats.data(), gpuMats.size() * sizeof(GpuMaterial));

    // 1. Triangle BLAS (coltop/colmid/colbot/boxenv faces)
    VkDeviceSize triVBytes = scene.triVertices.size() * sizeof(RnlVertex);
    VkDeviceSize triIBytes = scene.triIndices.size() * sizeof(uint32_t);
    triVertexBuf = ctx.createBuffer(
        triVBytes,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    triIndexBuf = ctx.createBuffer(
        triIBytes,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(triVertexBuf, scene.triVertices.data(), triVBytes);
    ctx.uploadBufferData(triIndexBuf, scene.triIndices.data(), triIBytes);

    VkAccelerationStructureGeometryTrianglesDataKHR triData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triData.vertexData.deviceAddress = triVertexBuf.deviceAddress;
    triData.vertexStride = sizeof(RnlVertex);
    triData.maxVertex = static_cast<uint32_t>(scene.triVertices.size() - 1);
    triData.indexType = VK_INDEX_TYPE_UINT32;
    triData.indexData.deviceAddress = triIndexBuf.deviceAddress;

    VkAccelerationStructureGeometryKHR triGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    triGeom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    triGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    triGeom.geometry.triangles = triData;

    uint32_t triPrimCount = static_cast<uint32_t>(scene.triIndices.size() / 3);
    triBlas = buildSingleAs(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 1, &triGeom, &triPrimCount,
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);

    // 2. Sphere BLAS (10 named spheres + 8 coltop corner spheres)
    std::vector<Float3> sphPos(scene.spheres.size());
    std::vector<float> sphRad(scene.spheres.size());
    std::vector<GpuSphereMeta> sphMeta(scene.spheres.size());
    for (size_t i = 0; i < scene.spheres.size(); ++i) {
        sphPos[i] = {scene.spheres[i].center[0], scene.spheres[i].center[1], scene.spheres[i].center[2]};
        sphRad[i] = scene.spheres[i].radius;
        sphMeta[i].center[0] = scene.spheres[i].center[0];
        sphMeta[i].center[1] = scene.spheres[i].center[1];
        sphMeta[i].center[2] = scene.spheres[i].center[2];
        sphMeta[i].radius = scene.spheres[i].radius;
        sphMeta[i].materialId = scene.spheres[i].materialId;
    }
    spherePosBuf = ctx.createBuffer(
        sphPos.size() * sizeof(Float3),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    sphereRadBuf = ctx.createBuffer(
        sphRad.size() * sizeof(float),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    sphereMetaBuf = ctx.createBuffer(
        sphMeta.size() * sizeof(GpuSphereMeta),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(spherePosBuf, sphPos.data(), sphPos.size() * sizeof(Float3));
    ctx.uploadBufferData(sphereRadBuf, sphRad.data(), sphRad.size() * sizeof(float));
    ctx.uploadBufferData(sphereMetaBuf, sphMeta.data(), sphMeta.size() * sizeof(GpuSphereMeta));

    VkAccelerationStructureGeometrySpheresDataNV sphData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_SPHERES_DATA_NV};
    sphData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    sphData.vertexData.deviceAddress = spherePosBuf.deviceAddress;
    sphData.vertexStride = sizeof(Float3);
    sphData.radiusFormat = VK_FORMAT_R32_SFLOAT;
    sphData.radiusData.deviceAddress = sphereRadBuf.deviceAddress;
    sphData.radiusStride = sizeof(float);
    sphData.indexType = VK_INDEX_TYPE_NONE_KHR;

    VkAccelerationStructureGeometryKHR sphGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR, &sphData};
    sphGeom.geometryType = VK_GEOMETRY_TYPE_SPHERES_NV;
    sphGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

    uint32_t sphPrimCount = static_cast<uint32_t>(scene.spheres.size());
    sphereBlas = buildSingleAs(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 1, &sphGeom, &sphPrimCount,
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);

    // 3. LSS BLAS: partitioned into Geometry 0 (genworm chained segments) and Geometry 1 (coltop edge cylinders w/ NONE caps)
    std::vector<RnlLssSegment> sortedSegs;
    sortedSegs.reserve(scene.lssSegments.size());
    for (const auto& s : scene.lssSegments) {
        if (s.roundedCaps) sortedSegs.push_back(s);
    }
    genwormLssCount = static_cast<uint32_t>(sortedSegs.size());
    for (const auto& s : scene.lssSegments) {
        if (!s.roundedCaps) sortedSegs.push_back(s);
    }
    coltopLssCount = static_cast<uint32_t>(sortedSegs.size()) - genwormLssCount;

    std::vector<Float3> lssPos(sortedSegs.size() * 2);
    std::vector<float> lssRad(sortedSegs.size() * 2);
    std::vector<GpuLssSegment> lssMeta(sortedSegs.size());
    for (size_t i = 0; i < sortedSegs.size(); ++i) {
        const auto& s = sortedSegs[i];
        lssPos[i * 2 + 0] = {s.p0[0], s.p0[1], s.p0[2]};
        lssPos[i * 2 + 1] = {s.p1[0], s.p1[1], s.p1[2]};
        lssRad[i * 2 + 0] = s.r0;
        lssRad[i * 2 + 1] = s.r1;
        std::memcpy(lssMeta[i].p0, s.p0, 12);
        lssMeta[i].r0 = s.r0;
        std::memcpy(lssMeta[i].p1, s.p1, 12);
        lssMeta[i].r1 = s.r1;
        lssMeta[i].materialId = s.materialId;
    }

    lssVertexBuf = ctx.createBuffer(
        lssPos.size() * sizeof(Float3),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    lssRadBuf = ctx.createBuffer(
        lssRad.size() * sizeof(float),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    lssSegMetaBuf = ctx.createBuffer(
        lssMeta.size() * sizeof(GpuLssSegment),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(lssVertexBuf, lssPos.data(), lssPos.size() * sizeof(Float3));
    ctx.uploadBufferData(lssRadBuf, lssRad.data(), lssRad.size() * sizeof(float));
    ctx.uploadBufferData(lssSegMetaBuf, lssMeta.data(), lssMeta.size() * sizeof(GpuLssSegment));

    VkAccelerationStructureGeometryLinearSweptSpheresDataNV lssData0{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_LINEAR_SWEPT_SPHERES_DATA_NV};
    lssData0.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    lssData0.vertexData.deviceAddress = lssVertexBuf.deviceAddress;
    lssData0.vertexStride = sizeof(Float3);
    lssData0.radiusFormat = VK_FORMAT_R32_SFLOAT;
    lssData0.radiusData.deviceAddress = lssRadBuf.deviceAddress;
    lssData0.radiusStride = sizeof(float);
    lssData0.indexType = VK_INDEX_TYPE_NONE_KHR;
    lssData0.indexingMode = VK_RAY_TRACING_LSS_INDEXING_MODE_LIST_NV;
    lssData0.endCapsMode = VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_CHAINED_NV;

    VkAccelerationStructureGeometryLinearSweptSpheresDataNV lssData1 = lssData0;
    lssData1.vertexData.deviceAddress = lssVertexBuf.deviceAddress + genwormLssCount * 2 * sizeof(Float3);
    lssData1.radiusData.deviceAddress = lssRadBuf.deviceAddress + genwormLssCount * 2 * sizeof(float);
    lssData1.endCapsMode = VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_NONE_NV;

    VkAccelerationStructureGeometryKHR lssGeoms[2]{};
    lssGeoms[0] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR, &lssData0};
    lssGeoms[0].geometryType = VK_GEOMETRY_TYPE_LINEAR_SWEPT_SPHERES_NV;
    lssGeoms[0].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

    lssGeoms[1] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR, &lssData1};
    lssGeoms[1].geometryType = VK_GEOMETRY_TYPE_LINEAR_SWEPT_SPHERES_NV;
    lssGeoms[1].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

    uint32_t lssCounts[2] = {genwormLssCount, coltopLssCount};
    uint32_t lssGeomCount = (coltopLssCount > 0) ? 2u : 1u;
    lssBlas = buildSingleAs(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, lssGeomCount, lssGeoms, lssCounts,
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);

    // 4. Top-Level AS with 3 separated BLAS instances
    VkTransformMatrixKHR ident = {{
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
    }};

    VkAccelerationStructureInstanceKHR instances[3]{};
    for (int i = 0; i < 3; ++i) {
        instances[i].transform = ident;
        instances[i].instanceCustomIndex = static_cast<uint32_t>(i);
        instances[i].mask = 0xFF;
        instances[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }
    instances[0].accelerationStructureReference = triBlas.deviceAddress;
    instances[1].accelerationStructureReference = sphereBlas.deviceAddress;
    instances[2].accelerationStructureReference = lssBlas.deviceAddress;

    AllocatedBuffer instBuf = ctx.createBuffer(
        sizeof(instances),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(instBuf, instances, sizeof(instances));

    VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    instData.data.deviceAddress = instBuf.deviceAddress;

    VkAccelerationStructureGeometryKHR tlasGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlasGeom.geometry.instances = instData;

    uint32_t tlasCount = 3;
    tlas = buildSingleAs(ctx, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, 1, &tlasGeom, &tlasCount,
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);

    ctx.destroyBuffer(instBuf);
    if (tlas.handle == VK_NULL_HANDLE) return false;

    if (!buildTier3MegaGeometry(ctx, scene, err)) {
        // Non-fatal fallback if CLAS/PTLAS unavailable on non-Blackwell GPUs: tier3Tlas stays VK_NULL_HANDLE
        if (err && !err->empty()) {
            std::fprintf(stderr, "Tier 3 CLAS/PTLAS skipped: %s\n", err->c_str());
        }
    }
    if (!initTier4Dynamic(ctx, scene, shaderDir, err)) {
        return false;
    }
    return true;
}

bool RnlAccelerationStructures::buildTier3MegaGeometry(const VkContext& ctx, const RnlScene& scene, std::string* err) {
    if (!ctx.caps.hasClas || !ctx.caps.hasPtlas) return true;

    auto pfnGetClasSizes = vkGetClusterAccelerationStructureBuildSizesNV
        ? vkGetClusterAccelerationStructureBuildSizesNV
        : reinterpret_cast<PFN_vkGetClusterAccelerationStructureBuildSizesNV>(vkGetDeviceProcAddr(ctx.device, "vkGetClusterAccelerationStructureBuildSizesNV"));
    auto pfnCmdBuildClas = vkCmdBuildClusterAccelerationStructureIndirectNV
        ? vkCmdBuildClusterAccelerationStructureIndirectNV
        : reinterpret_cast<PFN_vkCmdBuildClusterAccelerationStructureIndirectNV>(vkGetDeviceProcAddr(ctx.device, "vkCmdBuildClusterAccelerationStructureIndirectNV"));
    auto pfnGetPtlasSizes = vkGetPartitionedAccelerationStructuresBuildSizesNV
        ? vkGetPartitionedAccelerationStructuresBuildSizesNV
        : reinterpret_cast<PFN_vkGetPartitionedAccelerationStructuresBuildSizesNV>(vkGetDeviceProcAddr(ctx.device, "vkGetPartitionedAccelerationStructuresBuildSizesNV"));
    auto pfnCmdBuildPtlas = vkCmdBuildPartitionedAccelerationStructuresNV
        ? vkCmdBuildPartitionedAccelerationStructuresNV
        : reinterpret_cast<PFN_vkCmdBuildPartitionedAccelerationStructuresNV>(vkGetDeviceProcAddr(ctx.device, "vkCmdBuildPartitionedAccelerationStructuresNV"));

    if (!pfnGetClasSizes || !pfnCmdBuildClas || !pfnGetPtlasSizes || !pfnCmdBuildPtlas) {
        if (err) *err = "Missing CLAS/PTLAS entrypoints";
        return false;
    }

    // 1. Subdivide pedestal triangles (4x4 barycentric tessellation = 16x sub-tris per coarse tri)
    // and partition into hardware-friendly <=64-triangle CLAS clusters.
    std::vector<RnlVertex> subVerts;
    std::vector<uint32_t> subTriIndices;
    std::vector<uint32_t> nonPedTris;
    constexpr uint32_t kSubDiv = 16;

    auto evalEdgeCarve = [](RnlVertex& v) {
        if (v.pos[1] > -0.01f && v.normal[1] > 0.9f) {
            float m = std::max(std::abs(v.pos[0]), std::abs(v.pos[2]));
            if (m > 3.25f && m < 3.45f) {
                float t = (m - 3.25f) / 0.20f * 3.14159265f;
                v.pos[1] -= 0.0025f * std::sin(t);
            }
        }
    };

    const size_t rawTriCount = scene.triIndices.size() / 3u;
    subVerts.reserve(rawTriCount * 160u);
    subTriIndices.reserve(rawTriCount * kSubDiv * kSubDiv * 3u);

    for (size_t t = 0; t < rawTriCount; ++t) {
        uint32_t i0 = scene.triIndices[t * 3u + 0u];
        uint32_t i1 = scene.triIndices[t * 3u + 1u];
        uint32_t i2 = scene.triIndices[t * 3u + 2u];
        const RnlVertex& a = scene.triVertices[i0];
        const RnlVertex& b = scene.triVertices[i1];
        const RnlVertex& c = scene.triVertices[i2];

        if ((a.objectFlags & 2u) == 0u) {
            nonPedTris.push_back(i0);
            nonPedTris.push_back(i1);
            nonPedTris.push_back(i2);
            continue;
        }

        uint32_t baseV = static_cast<uint32_t>(subVerts.size());
        uint32_t gridIdx[kSubDiv + 1][kSubDiv + 1]{};
        for (uint32_t r = 0; r <= kSubDiv; ++r) {
            for (uint32_t q = 0; q <= kSubDiv - r; ++q) {
                float v = float(r) / float(kSubDiv);
                float w = float(q) / float(kSubDiv);
                float u = 1.0f - v - w;
                RnlVertex rv{};
                for (int k = 0; k < 3; ++k) {
                    rv.pos[k] = u * a.pos[k] + v * b.pos[k] + w * c.pos[k];
                    rv.normal[k] = u * a.normal[k] + v * b.normal[k] + w * c.normal[k];
                }
                float nlen = std::sqrt(rv.normal[0]*rv.normal[0] + rv.normal[1]*rv.normal[1] + rv.normal[2]*rv.normal[2]);
                if (nlen > 1e-6f) {
                    rv.normal[0] /= nlen; rv.normal[1] /= nlen; rv.normal[2] /= nlen;
                }
                rv.materialId = a.materialId;
                rv.objectFlags = a.objectFlags;
                evalEdgeCarve(rv);
                gridIdx[r][q] = baseV + static_cast<uint32_t>(subVerts.size() - baseV);
                subVerts.push_back(rv);
            }
        }
        for (uint32_t r = 0; r < kSubDiv; ++r) {
            for (uint32_t q = 0; q < kSubDiv - r; ++q) {
                subTriIndices.push_back(gridIdx[r][q]);
                subTriIndices.push_back(gridIdx[r + 1][q]);
                subTriIndices.push_back(gridIdx[r][q + 1]);
                if (q + 1 < kSubDiv - r) {
                    subTriIndices.push_back(gridIdx[r + 1][q]);
                    subTriIndices.push_back(gridIdx[r + 1][q + 1]);
                    subTriIndices.push_back(gridIdx[r][q + 1]);
                }
            }
        }
    }

    const uint32_t totalPedTris = static_cast<uint32_t>(subTriIndices.size() / 3u);
    if (totalPedTris == 0u) return true;

    constexpr uint32_t kClusterMaxTris = 64u;
    const uint32_t numClusters = (totalPedTris + kClusterMaxTris - 1u) / kClusterMaxTris;
    clasClusterCount = numClusters;
    clasTriangleCount = totalPedTris;

    // Pack local non-shared per-cluster vertices (<= 192 vertices per cluster) & 16-bit local indices
    std::vector<RnlVertex> packedVerts;
    std::vector<uint16_t> packedLocalIdx;
    std::vector<uint32_t> clusterTriBase(numClusters, 0u);
    std::vector<uint32_t> clusterVertBase(numClusters, 0u);
    std::vector<uint32_t> clusterIdxBase(numClusters, 0u);
    std::vector<uint32_t> clusterTriCount(numClusters, 0u);
    std::vector<uint32_t> clusterVertCount(numClusters, 0u);
    clasVertBase_.assign(numClusters, 0u);

    packedVerts.reserve(size_t(totalPedTris) * 3u);
    packedLocalIdx.reserve(size_t(totalPedTris) * 3u);

    for (uint32_t ci = 0; ci < numClusters; ++ci) {
        uint32_t tStart = ci * kClusterMaxTris;
        uint32_t tEnd = std::min(totalPedTris, tStart + kClusterMaxTris);
        uint32_t cTris = tEnd - tStart;
        clusterTriBase[ci] = tStart;
        clusterTriCount[ci] = cTris;
        clusterVertBase[ci] = static_cast<uint32_t>(packedVerts.size());
        clasVertBase_[ci] = clusterVertBase[ci];
        clusterIdxBase[ci] = static_cast<uint32_t>(packedLocalIdx.size());

        std::vector<uint32_t> remappedIdx;
        std::vector<uint32_t> localToGlobal;
        remappedIdx.reserve(size_t(cTris) * 3u);

        for (uint32_t t = tStart; t < tEnd; ++t) {
            for (uint32_t k = 0; k < 3u; ++k) {
                uint32_t gvi = subTriIndices[t * 3u + k];
                auto it = std::find(localToGlobal.begin(), localToGlobal.end(), gvi);
                uint16_t lvi = 0;
                if (it == localToGlobal.end()) {
                    lvi = static_cast<uint16_t>(localToGlobal.size());
                    localToGlobal.push_back(gvi);
                    packedVerts.push_back(subVerts[gvi]);
                } else {
                    lvi = static_cast<uint16_t>(std::distance(localToGlobal.begin(), it));
                }
                packedLocalIdx.push_back(lvi);
            }
        }
        clusterVertCount[ci] = static_cast<uint32_t>(localToGlobal.size());
    }

    // Also build flat global vertex index table (global tri index * 3 -> vertex index in packedVerts) for GetClusterID() attribute lookup
    std::vector<uint32_t> triVertIndices(size_t(totalPedTris) * 3u);
    for (uint32_t ci = 0; ci < numClusters; ++ci) {
        for (uint32_t lt = 0; lt < clusterTriCount[ci]; ++lt) {
            uint32_t gt = clusterTriBase[ci] + lt;
            for (uint32_t k = 0; k < 3u; ++k) {
                triVertIndices[gt * 3u + k] = clusterVertBase[ci] + uint32_t(packedLocalIdx[clusterIdxBase[ci] + lt * 3u + k]);
            }
        }
    }

    clasVertexCount = static_cast<uint32_t>(packedVerts.size());
    clasVertexBuf = ctx.createBuffer(
        packedVerts.size() * sizeof(RnlVertex),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    clasIndexBuf = ctx.createBuffer(
        packedLocalIdx.size() * sizeof(uint16_t),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    clasClusterTriBaseBuf = ctx.createBuffer(
        clusterTriBase.size() * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    clasTriVertIndicesBuf = ctx.createBuffer(
        triVertIndices.size() * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    ctx.uploadBufferData(clasVertexBuf, packedVerts.data(), packedVerts.size() * sizeof(RnlVertex));
    ctx.uploadBufferData(clasIndexBuf, packedLocalIdx.data(), packedLocalIdx.size() * sizeof(uint16_t));
    ctx.uploadBufferData(clasClusterTriBaseBuf, clusterTriBase.data(), clusterTriBase.size() * sizeof(uint32_t));
    ctx.uploadBufferData(clasTriVertIndicesBuf, triVertIndices.data(), triVertIndices.size() * sizeof(uint32_t));

    // 2. Build CLAS Triangle Clusters (BUILD_TRIANGLE_CLUSTER_NV)
    uint32_t maxVertsInCluster = 0;
    for (uint32_t v : clusterVertCount) maxVertsInCluster = std::max(maxVertsInCluster, v);

    VkClusterAccelerationStructureTriangleClusterInputNV triClustInput{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
    triClustInput.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triClustInput.maxGeometryIndexValue = 0;
    triClustInput.maxClusterUniqueGeometryCount = 1;
    triClustInput.maxClusterTriangleCount = std::min(kClusterMaxTris, ctx.caps.clasProps.maxTrianglesPerCluster);
    triClustInput.maxClusterVertexCount = std::min(maxVertsInCluster, ctx.caps.clasProps.maxVerticesPerCluster);
    triClustInput.maxTotalTriangleCount = totalPedTris;
    triClustInput.maxTotalVertexCount = static_cast<uint32_t>(packedVerts.size());
    triClustInput.minPositionTruncateBitCount = 0;

    VkClusterAccelerationStructureInputInfoNV clasIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    clasIn.maxAccelerationStructureCount = numClusters;
    clasIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    clasIn.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
    clasIn.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
    clasIn.opInput.pTriangleClusters = &triClustInput;

    VkAccelerationStructureBuildSizesInfoKHR clasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfnGetClasSizes(ctx.device, &clasIn, &clasSizes);

    std::vector<VkClusterAccelerationStructureBuildTriangleClusterInfoNV> srcClusters(numClusters);
    for (uint32_t ci = 0; ci < numClusters; ++ci) {
        auto& info = srcClusters[ci];
        info = {};
        info.clusterID = ci;
        info.triangleCount = clusterTriCount[ci];
        info.vertexCount = clusterVertCount[ci];
        info.indexType = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_16BIT_NV;
        info.baseGeometryIndexAndGeometryFlags.geometryFlags = VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV;
        info.indexBufferStride = sizeof(uint16_t);
        info.vertexBufferStride = sizeof(RnlVertex);
        info.indexBuffer = clasIndexBuf.deviceAddress + VkDeviceSize(clusterIdxBase[ci]) * sizeof(uint16_t);
        info.vertexBuffer = clasVertexBuf.deviceAddress + VkDeviceSize(clusterVertBase[ci]) * sizeof(RnlVertex);
    }

    AllocatedBuffer srcClustersBuf = ctx.createBuffer(
        srcClusters.size() * sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(srcClustersBuf, srcClusters.data(), srcClusters.size() * sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV));

    uint32_t clusterAlign = std::max<uint32_t>(256u, ctx.caps.clasProps.clusterByteAlignment);
    uint32_t blasAlign = std::max<uint32_t>(256u, ctx.caps.clasProps.clusterBottomLevelByteAlignment);
    uint32_t scratchAlign = std::max<uint32_t>(256u, ctx.caps.clasProps.clusterScratchByteAlignment);

    clasClusterDataBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, clasSizes.accelerationStructureSize),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, clusterAlign);
    clasClusterAddrsBuf = ctx.createBuffer(
        numClusters * sizeof(uint64_t),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64);
    clasClusterSizesBuf = ctx.createBuffer(
        numClusters * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64);

    // 3. Query sizes for Cluster Bottom-Level AS (BUILD_CLUSTERS_BOTTOM_LEVEL_NV)
    VkClusterAccelerationStructureClustersBottomLevelInputNV blasClustIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV};
    blasClustIn.maxTotalClusterCount = numClusters;
    blasClustIn.maxClusterCountPerAccelerationStructure = numClusters;

    VkClusterAccelerationStructureInputInfoNV clasBlasIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    clasBlasIn.maxAccelerationStructureCount = 1;
    clasBlasIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    clasBlasIn.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
    clasBlasIn.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
    clasBlasIn.opInput.pClustersBottomLevel = &blasClustIn;

    VkAccelerationStructureBuildSizesInfoKHR clasBlasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfnGetClasSizes(ctx.device, &clasBlasIn, &clasBlasSizes);

    clasBlasDataBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, clasBlasSizes.accelerationStructureSize),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, blasAlign);

    AllocatedBuffer blasSrcInfoBuf = ctx.createBuffer(
        sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV blasInfo{};
    blasInfo.clusterReferencesCount = numClusters;
    blasInfo.clusterReferencesStride = sizeof(uint64_t);
    blasInfo.clusterReferences = clasClusterAddrsBuf.deviceAddress;
    ctx.uploadBufferData(blasSrcInfoBuf, &blasInfo, sizeof(blasInfo));

    AllocatedBuffer blasDstAddrHost = ctx.createBuffer(
        sizeof(uint64_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, true);
    AllocatedBuffer blasDstSizeHost = ctx.createBuffer(
        sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, true);

    VkDeviceSize maxClasScratch = std::max(clasSizes.buildScratchSize, clasBlasSizes.buildScratchSize);
    AllocatedBuffer clasScratch = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, maxClasScratch),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, scratchAlign);

    VkClusterAccelerationStructureCommandsInfoNV cmdCluster{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdCluster.input = clasIn;
    cmdCluster.dstImplicitData = clasClusterDataBuf.deviceAddress;
    cmdCluster.scratchData = clasScratch.deviceAddress;
    cmdCluster.dstAddressesArray = {clasClusterAddrsBuf.deviceAddress, sizeof(uint64_t), numClusters * sizeof(uint64_t)};
    cmdCluster.dstSizesArray = {clasClusterSizesBuf.deviceAddress, sizeof(uint32_t), numClusters * sizeof(uint32_t)};
    cmdCluster.srcInfosArray = {srcClustersBuf.deviceAddress, sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV), srcClusters.size() * sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV)};

    VkClusterAccelerationStructureCommandsInfoNV cmdBlas{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdBlas.input = clasBlasIn;
    cmdBlas.dstImplicitData = clasBlasDataBuf.deviceAddress;
    cmdBlas.scratchData = clasScratch.deviceAddress;
    cmdBlas.dstAddressesArray = {blasDstAddrHost.deviceAddress, sizeof(uint64_t), sizeof(uint64_t)};
    cmdBlas.dstSizesArray = {blasDstSizeHost.deviceAddress, sizeof(uint32_t), sizeof(uint32_t)};
    cmdBlas.srcInfosArray = {blasSrcInfoBuf.deviceAddress, sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV), sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV)};

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        pfnCmdBuildClas(cmd, &cmdCluster);
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bar.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        bar.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        bar.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        bar.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &bar;
        vkCmdPipelineBarrier2(cmd, &dep);
        pfnCmdBuildClas(cmd, &cmdBlas);
    });

    vmaInvalidateAllocation(ctx.allocator, blasDstAddrHost.allocation, 0, sizeof(uint64_t));
    clasPedestalBlasAddr = *static_cast<const uint64_t*>(blasDstAddrHost.allocInfo.pMappedData);

    ctx.destroyBuffer(srcClustersBuf);
    ctx.destroyBuffer(blasSrcInfoBuf);
    ctx.destroyBuffer(blasDstAddrHost);
    ctx.destroyBuffer(blasDstSizeHost);
    ctx.destroyBuffer(clasScratch);

    if (clasPedestalBlasAddr == 0) {
        if (err) *err = "CLAS BLAS returned null device address";
        return false;
    }
    hasClas = true;

    // 4. Build Partitioned TLAS (PTLAS) using VK_NV_partitioned_acceleration_structure
    VkPartitionedAccelerationStructureFlagsNV ptFlags{VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV};
    ptFlags.enablePartitionTranslation = VK_TRUE;

    VkPartitionedAccelerationStructureInstancesInputNV ptIn{VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV, &ptFlags};
    ptIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    ptIn.instanceCount = 3;
    ptIn.maxInstancePerPartitionCount = 2;
    ptIn.partitionCount = 2;
    ptIn.maxInstanceInGlobalPartitionCount = 2;

    VkAccelerationStructureBuildSizesInfoKHR ptSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfnGetPtlasSizes(ctx.device, &ptIn, &ptSizes);

    ptlasBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, ptSizes.accelerationStructureSize),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 256);
    ptlasScratchBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, std::max(ptSizes.buildScratchSize, ptSizes.updateScratchSize)),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 256);

    VkTransformMatrixKHR ident = {{
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
    }};
    VkPartitionedAccelerationStructureWriteInstanceDataNV ptInsts[3]{};
    // Instance 0 (Partition 0): Subdivided CLAS Marble Pedestal
    ptInsts[0].transform = ident;
    ptInsts[0].instanceID = 3u;
    ptInsts[0].instanceMask = 0xFFu;
    ptInsts[0].instanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;
    ptInsts[0].instanceIndex = 0u;
    ptInsts[0].partitionIndex = 0u;
    ptInsts[0].accelerationStructure = clasPedestalBlasAddr;
    // Instance 1 (Partition 1): Hardware Spheres
    ptInsts[1].transform = ident;
    ptInsts[1].instanceID = 1u;
    ptInsts[1].instanceMask = 0xFFu;
    ptInsts[1].instanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;
    ptInsts[1].instanceIndex = 1u;
    ptInsts[1].partitionIndex = 1u;
    ptInsts[1].accelerationStructure = sphereBlas.deviceAddress;
    // Instance 2 (Global Partition): Hardware LSS
    ptInsts[2].transform = ident;
    ptInsts[2].instanceID = 2u;
    ptInsts[2].instanceMask = 0xFFu;
    ptInsts[2].instanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;
    ptInsts[2].instanceIndex = 2u;
    ptInsts[2].partitionIndex = VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV;
    ptInsts[2].accelerationStructure = lssBlas.deviceAddress;

    AllocatedBuffer ptInstsBuf = ctx.createBuffer(
        sizeof(ptInsts),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(ptInstsBuf, ptInsts, sizeof(ptInsts));

    VkBuildPartitionedAccelerationStructureIndirectCommandNV ptCmd{};
    ptCmd.opType = VK_PARTITIONED_ACCELERATION_STRUCTURE_OP_TYPE_WRITE_INSTANCE_NV;
    ptCmd.argCount = 3u;
    ptCmd.argData = {ptInstsBuf.deviceAddress, sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV)};
    AllocatedBuffer ptCmdBuf = ctx.createBuffer(
        sizeof(ptCmd),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(ptCmdBuf, &ptCmd, sizeof(ptCmd));

    uint32_t opCount = 1u;
    AllocatedBuffer ptCountBuf = ctx.createBuffer(
        sizeof(uint32_t),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(ptCountBuf, &opCount, sizeof(uint32_t));

    VkBuildPartitionedAccelerationStructureInfoNV ptBuild{VK_STRUCTURE_TYPE_BUILD_PARTITIONED_ACCELERATION_STRUCTURE_INFO_NV};
    ptBuild.input = ptIn;
    ptBuild.srcAccelerationStructureData = 0;
    ptBuild.dstAccelerationStructureData = ptlasBuf.deviceAddress;
    ptBuild.scratchData = ptlasScratchBuf.deviceAddress;
    ptBuild.srcInfos = ptCmdBuf.deviceAddress;
    ptBuild.srcInfosCount = ptCountBuf.deviceAddress;

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        pfnCmdBuildPtlas(cmd, &ptBuild);
    });

    ctx.destroyBuffer(ptInstsBuf);
    ctx.destroyBuffer(ptCmdBuf);
    ctx.destroyBuffer(ptCountBuf);
    hasPtlas = true;

    // 5. Build Tier 3 TLAS referencing clasPedestalBlasAddr + sphereBlas + lssBlas (instanceCustomIndex=3 for CLAS!)
    VkAccelerationStructureInstanceKHR t3Insts[3]{};
    for (int i = 0; i < 3; ++i) {
        t3Insts[i].transform = ident;
        t3Insts[i].mask = 0xFFu;
        t3Insts[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }
    t3Insts[0].instanceCustomIndex = 3u;
    t3Insts[0].accelerationStructureReference = clasPedestalBlasAddr;
    t3Insts[1].instanceCustomIndex = 1u;
    t3Insts[1].accelerationStructureReference = sphereBlas.deviceAddress;
    t3Insts[2].instanceCustomIndex = 2u;
    t3Insts[2].accelerationStructureReference = lssBlas.deviceAddress;

    AllocatedBuffer t3InstBuf = ctx.createBuffer(
        sizeof(t3Insts),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(t3InstBuf, t3Insts, sizeof(t3Insts));

    VkAccelerationStructureGeometryInstancesDataKHR t3Data{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    t3Data.data.deviceAddress = t3InstBuf.deviceAddress;
    VkAccelerationStructureGeometryKHR t3Geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    t3Geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    t3Geom.geometry.instances = t3Data;
    uint32_t t3Count = 3;
    tier3Tlas = buildSingleAs(ctx, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, 1, &t3Geom, &t3Count,
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
    ctx.destroyBuffer(t3InstBuf);

    return tier3Tlas.handle != VK_NULL_HANDLE;
}

void RnlAccelerationStructures::evalHeroSphereXform(float timeSec, bool enableOrbit, float& outAngleRad, float& outLiftY) {
    if (!enableOrbit) {
        outAngleRad = 0.0f;
        outLiftY = 0.0f;
        return;
    }
    outAngleRad = timeSec * 0.60f;
    outLiftY = 0.055f * (1.0f - std::cos(timeSec * 1.45f));
}

bool RnlAccelerationStructures::buildTier4StaticAndHeroSpheres(const VkContext& ctx, const RnlScene& scene, std::string* err) {
    std::vector<Float3> statPos, heroPos;
    std::vector<float> statRad, heroRad;
    std::vector<uint32_t> statMap, heroMap;

    for (size_t i = 0; i < scene.spheres.size(); ++i) {
        const auto& s = scene.spheres[i];
        bool isCorner = (s.name.size() >= 7 && s.name.compare(s.name.size() - 7, 7, ".corner") == 0);
        if (isCorner) {
            statPos.push_back({s.center[0], s.center[1], s.center[2]});
            statRad.push_back(s.radius);
            statMap.push_back(static_cast<uint32_t>(i));
        } else {
            heroPos.push_back({s.center[0], s.center[1], s.center[2]});
            heroRad.push_back(s.radius);
            heroMap.push_back(static_cast<uint32_t>(i));
        }
    }
    if (heroPos.empty() || statPos.empty()) {
        // Fallback if scene layout unexpected: treat all spheres as hero
        statPos = heroPos;
        statRad = heroRad;
        statMap = heroMap;
    }
    tier4StaticSphereCount = static_cast<uint32_t>(statPos.size());
    tier4HeroSphereCount = static_cast<uint32_t>(heroPos.size());

    auto buildSphSubset = [&](
        const std::vector<Float3>& pos,
        const std::vector<float>& rad,
        const std::vector<uint32_t>& map,
        AllocatedBuffer& posBuf,
        AllocatedBuffer& radBuf,
        AllocatedBuffer& mapBuf,
        BlasHandle& outBlas)
    {
        posBuf = ctx.createBuffer(
            pos.size() * sizeof(Float3),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        radBuf = ctx.createBuffer(
            rad.size() * sizeof(float),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        mapBuf = ctx.createBuffer(
            map.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        ctx.uploadBufferData(posBuf, pos.data(), pos.size() * sizeof(Float3));
        ctx.uploadBufferData(radBuf, rad.data(), rad.size() * sizeof(float));
        ctx.uploadBufferData(mapBuf, map.data(), map.size() * sizeof(uint32_t));

        VkAccelerationStructureGeometrySpheresDataNV sd{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_SPHERES_DATA_NV};
        sd.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        sd.vertexData.deviceAddress = posBuf.deviceAddress;
        sd.vertexStride = sizeof(Float3);
        sd.radiusFormat = VK_FORMAT_R32_SFLOAT;
        sd.radiusData.deviceAddress = radBuf.deviceAddress;
        sd.radiusStride = sizeof(float);
        sd.indexType = VK_INDEX_TYPE_NONE_KHR;

        VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR, &sd};
        g.geometryType = VK_GEOMETRY_TYPE_SPHERES_NV;
        g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        uint32_t cnt = static_cast<uint32_t>(pos.size());
        outBlas = buildSingleAs(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 1, &g, &cnt,
            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
        return outBlas.handle != VK_NULL_HANDLE;
    };

    if (!buildSphSubset(statPos, statRad, statMap, tier4StaticSpherePosBuf, tier4StaticSphereRadBuf, tier4StaticSphereMapBuf, tier4StaticSphereBlas) ||
        !buildSphSubset(heroPos, heroRad, heroMap, tier4HeroSpherePosBuf, tier4HeroSphereRadBuf, tier4HeroSphereMapBuf, tier4HeroSphereBlas)) {
        if (err) *err = "Failed to build Tier 4 static/hero sphere BLAS";
        return false;
    }
    return true;
}

bool RnlAccelerationStructures::initTier4Dynamic(
    const VkContext& ctx,
    const RnlScene& scene,
    const std::string& shaderDir,
    std::string* err)
{
    if (!hasClas || !hasPtlas || clasClusterCount == 0 || clasVertexCount == 0) {
        return true; // Tier 3 mega-geometry absent; skip Tier 4 dynamic AS gracefully
    }
    if (!buildTier4StaticAndHeroSpheres(ctx, scene, err)) {
        return false;
    }

    auto pfnGetClasSizes = vkGetClusterAccelerationStructureBuildSizesNV
        ? vkGetClusterAccelerationStructureBuildSizesNV
        : reinterpret_cast<PFN_vkGetClusterAccelerationStructureBuildSizesNV>(vkGetDeviceProcAddr(ctx.device, "vkGetClusterAccelerationStructureBuildSizesNV"));
    auto pfnCmdBuildClas = vkCmdBuildClusterAccelerationStructureIndirectNV
        ? vkCmdBuildClusterAccelerationStructureIndirectNV
        : reinterpret_cast<PFN_vkCmdBuildClusterAccelerationStructureIndirectNV>(vkGetDeviceProcAddr(ctx.device, "vkCmdBuildClusterAccelerationStructureIndirectNV"));
    auto pfnGetPtlasSizes = vkGetPartitionedAccelerationStructuresBuildSizesNV
        ? vkGetPartitionedAccelerationStructuresBuildSizesNV
        : reinterpret_cast<PFN_vkGetPartitionedAccelerationStructuresBuildSizesNV>(vkGetDeviceProcAddr(ctx.device, "vkGetPartitionedAccelerationStructuresBuildSizesNV"));
    auto pfnCmdBuildPtlas = vkCmdBuildPartitionedAccelerationStructuresNV
        ? vkCmdBuildPartitionedAccelerationStructuresNV
        : reinterpret_cast<PFN_vkCmdBuildPartitionedAccelerationStructuresNV>(vkGetDeviceProcAddr(ctx.device, "vkCmdBuildPartitionedAccelerationStructuresNV"));

    if (!pfnGetClasSizes || !pfnCmdBuildClas || !pfnGetPtlasSizes || !pfnCmdBuildPtlas) {
        return true;
    }

    // 1. Mutable CLAS vertex buffer initialized identically to clasVertexBuf
    VkDeviceSize dynVertBytes = VkDeviceSize(clasVertexCount) * sizeof(RnlVertex);
    clasDynVertexBuf = ctx.createBuffer(
        dynVertBytes,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy cpy{0, 0, dynVertBytes};
        vkCmdCopyBuffer(cmd, clasVertexBuf.buffer, clasDynVertexBuf.buffer, 1, &cpy);
    });

    // 2. Compute pipeline for pedestal displacement (rnl_tier4_displace.spv)
    {
        VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = 2; dci.pBindings = b;
        vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &displaceDsl_);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &displaceDsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        vkCreatePipelineLayout(ctx.device, &plci, nullptr, &displacePl_);

        auto spv = loadSpvWordsAs(shaderDir + "/rnl_tier4_displace.spv");
        if (spv.empty()) {
            if (err) *err = "Missing rnl_tier4_displace.spv";
            return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        vkCreateShaderModule(ctx.device, &smci, nullptr, &sm);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "csTier4DisplacePedestal", nullptr};
        cpci.layout = displacePl_;
        VkResult vr = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &displacePipe_);
        vkDestroyShaderModule(ctx.device, sm, nullptr);
        if (vr != VK_SUCCESS) {
            if (err) *err = "vkCreateComputePipelines(rnl_tier4_displace) failed";
            return false;
        }

        VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &psz;
        vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &displaceDp_);
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = displaceDp_; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &displaceDsl_;
        vkAllocateDescriptorSets(ctx.device, &dsai, &displaceDs_);

        VkDescriptorBufferInfo db[2] = {
            {clasVertexBuf.buffer, 0, VK_WHOLE_SIZE},
            {clasDynVertexBuf.buffer, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet ws[2]{};
        for (int i = 0; i < 2; ++i) {
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, displaceDs_, uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db[i], nullptr};
        }
        vkUpdateDescriptorSets(ctx.device, 2, ws, 0, nullptr);
    }

    // 3. Build CLAS Cluster Templates (BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV) -> Instantate Clusters dynamically
    const uint32_t numClusters = clasClusterCount;
    constexpr uint32_t kClusterMaxTris = 64u;
    std::vector<uint32_t> triCounts(numClusters);
    std::vector<uint32_t> vertCounts(numClusters);
    uint32_t maxVertsInCluster = 0;
    for (uint32_t ci = 0; ci < numClusters; ++ci) {
        uint32_t tStart = ci * kClusterMaxTris;
        triCounts[ci] = std::min(clasTriangleCount - tStart, kClusterMaxTris);
        uint32_t vEnd = (ci + 1 < numClusters) ? clasVertBase_[ci + 1] : clasVertexCount;
        vertCounts[ci] = vEnd - clasVertBase_[ci];
        maxVertsInCluster = std::max(maxVertsInCluster, vertCounts[ci]);
    }

    VkClusterAccelerationStructureTriangleClusterInputNV triClustInput{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
    triClustInput.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triClustInput.maxGeometryIndexValue = 0;
    triClustInput.maxClusterUniqueGeometryCount = 1;
    triClustInput.maxClusterTriangleCount = std::min(kClusterMaxTris, ctx.caps.clasProps.maxTrianglesPerCluster);
    triClustInput.maxClusterVertexCount = std::min(maxVertsInCluster, ctx.caps.clasProps.maxVerticesPerCluster);
    triClustInput.maxTotalTriangleCount = clasTriangleCount;
    triClustInput.maxTotalVertexCount = clasVertexCount;
    triClustInput.minPositionTruncateBitCount = 0;

    VkClusterAccelerationStructureInputInfoNV templIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    templIn.maxAccelerationStructureCount = numClusters;
    templIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    templIn.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV;
    templIn.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
    templIn.opInput.pTriangleClusters = &triClustInput;

    VkAccelerationStructureBuildSizesInfoKHR templSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfnGetClasSizes(ctx.device, &templIn, &templSizes);

    VkClusterAccelerationStructureInputInfoNV instIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    instIn.maxAccelerationStructureCount = numClusters;
    instIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    instIn.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
    instIn.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
    instIn.opInput.pTriangleClusters = &triClustInput;

    VkAccelerationStructureBuildSizesInfoKHR instSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfnGetClasSizes(ctx.device, &instIn, &instSizes);

    VkClusterAccelerationStructureClustersBottomLevelInputNV blasClustIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV};
    blasClustIn.maxTotalClusterCount = numClusters;
    blasClustIn.maxClusterCountPerAccelerationStructure = numClusters;

    VkClusterAccelerationStructureInputInfoNV blasIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    blasIn.maxAccelerationStructureCount = 1;
    blasIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    blasIn.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
    blasIn.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
    blasIn.opInput.pClustersBottomLevel = &blasClustIn;

    VkAccelerationStructureBuildSizesInfoKHR blasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfnGetClasSizes(ctx.device, &blasIn, &blasSizes);

    uint32_t templAlign = std::max<uint32_t>(256u, ctx.caps.clasProps.clusterTemplateByteAlignment);
    uint32_t clusterAlign = std::max<uint32_t>(256u, ctx.caps.clasProps.clusterByteAlignment);
    uint32_t blasAlign = std::max<uint32_t>(256u, ctx.caps.clasProps.clusterBottomLevelByteAlignment);
    uint32_t scratchAlign = std::max<uint32_t>(256u, ctx.caps.clasProps.clusterScratchByteAlignment);

    clasTemplateDataBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, templSizes.accelerationStructureSize),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, templAlign);
    clasTemplateAddrsBuf = ctx.createBuffer(
        numClusters * sizeof(uint64_t),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64);
    clasTemplateSizesBuf = ctx.createBuffer(
        numClusters * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64);

    std::vector<VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV> srcTempls(numClusters);
    for (uint32_t ci = 0; ci < numClusters; ++ci) {
        auto& info = srcTempls[ci];
        info = {};
        info.clusterID = ci;
        info.triangleCount = triCounts[ci];
        info.vertexCount = vertCounts[ci];
        info.indexType = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_16BIT_NV;
        info.baseGeometryIndexAndGeometryFlags.geometryFlags = VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV;
        info.indexBufferStride = sizeof(uint16_t);
        info.vertexBufferStride = sizeof(RnlVertex);
        info.indexBuffer = clasIndexBuf.deviceAddress + VkDeviceSize(ci * kClusterMaxTris * 3u) * sizeof(uint16_t);
        info.vertexBuffer = clasVertexBuf.deviceAddress + VkDeviceSize(clasVertBase_[ci]) * sizeof(RnlVertex);
        info.instantiationBoundingBoxLimit = 0;
    }
    AllocatedBuffer srcTemplsBuf = ctx.createBuffer(
        srcTempls.size() * sizeof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(srcTemplsBuf, srcTempls.data(), srcTempls.size() * sizeof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV));

    clasDynClusterDataBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, instSizes.accelerationStructureSize),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, clusterAlign);
    clasDynClusterAddrsBuf = ctx.createBuffer(
        numClusters * sizeof(uint64_t),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64);
    clasDynClusterSizesBuf = ctx.createBuffer(
        numClusters * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64);
    clasDynBlasDataBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, blasSizes.accelerationStructureSize),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, blasAlign);

    clasDynBlasAddrDevBuf = ctx.createBuffer(
        sizeof(uint64_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, true);
    clasDynBlasSizeDevBuf = ctx.createBuffer(
        sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    VkDeviceSize maxDynScratch = std::max({templSizes.buildScratchSize, instSizes.buildScratchSize, blasSizes.buildScratchSize});
    clasDynScratchBuf = ctx.createBuffer(
        std::max<VkDeviceSize>(4096, maxDynScratch),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, scratchAlign);

    clasDynBlasSrcInfoBuf = ctx.createBuffer(
        sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV dynBlasInfo{};
    dynBlasInfo.clusterReferencesCount = numClusters;
    dynBlasInfo.clusterReferencesStride = sizeof(uint64_t);
    dynBlasInfo.clusterReferences = clasDynClusterAddrsBuf.deviceAddress;
    ctx.uploadBufferData(clasDynBlasSrcInfoBuf, &dynBlasInfo, sizeof(dynBlasInfo));

    // Build templates & read their GPU addresses back once at init
    AllocatedBuffer templAddrsHost = ctx.createBuffer(
        numClusters * sizeof(uint64_t),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, true);

    VkClusterAccelerationStructureCommandsInfoNV cmdTempl{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdTempl.input = templIn;
    cmdTempl.dstImplicitData = clasTemplateDataBuf.deviceAddress;
    cmdTempl.scratchData = clasDynScratchBuf.deviceAddress;
    cmdTempl.dstAddressesArray = {clasTemplateAddrsBuf.deviceAddress, sizeof(uint64_t), numClusters * sizeof(uint64_t)};
    cmdTempl.dstSizesArray = {clasTemplateSizesBuf.deviceAddress, sizeof(uint32_t), numClusters * sizeof(uint32_t)};
    cmdTempl.srcInfosArray = {srcTemplsBuf.deviceAddress, sizeof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV), srcTempls.size() * sizeof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV)};

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        pfnCmdBuildClas(cmd, &cmdTempl);
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bar.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        bar.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
        vkCmdPipelineBarrier2(cmd, &dep);
        VkBufferCopy cpy{0, 0, numClusters * sizeof(uint64_t)};
        vkCmdCopyBuffer(cmd, clasTemplateAddrsBuf.buffer, templAddrsHost.buffer, 1, &cpy);
    });
    ctx.destroyBuffer(srcTemplsBuf);

    vmaInvalidateAllocation(ctx.allocator, templAddrsHost.allocation, 0, numClusters * sizeof(uint64_t));
    const uint64_t* templAddrsPtr = static_cast<const uint64_t*>(templAddrsHost.allocInfo.pMappedData);

    std::vector<VkClusterAccelerationStructureInstantiateClusterInfoNV> instInfos(numClusters);
    for (uint32_t ci = 0; ci < numClusters; ++ci) {
        instInfos[ci] = {};
        instInfos[ci].clusterIdOffset = 0u; // Template clusterID already encodes ci
        instInfos[ci].geometryIndexOffset = 0;
        instInfos[ci].clusterTemplateAddress = templAddrsPtr[ci];
        instInfos[ci].vertexBuffer = {clasDynVertexBuf.deviceAddress + VkDeviceSize(clasVertBase_[ci]) * sizeof(RnlVertex), sizeof(RnlVertex)};
    }
    ctx.destroyBuffer(templAddrsHost);

    clasDynSrcInfosBuf = ctx.createBuffer(
        instInfos.size() * sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ctx.uploadBufferData(clasDynSrcInfosBuf, instInfos.data(), instInfos.size() * sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV));

    // Initial instantiate -> dynamic BLAS build
    VkClusterAccelerationStructureCommandsInfoNV cmdInst{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdInst.input = instIn;
    cmdInst.dstImplicitData = clasDynClusterDataBuf.deviceAddress;
    cmdInst.scratchData = clasDynScratchBuf.deviceAddress;
    cmdInst.dstAddressesArray = {clasDynClusterAddrsBuf.deviceAddress, sizeof(uint64_t), numClusters * sizeof(uint64_t)};
    cmdInst.dstSizesArray = {clasDynClusterSizesBuf.deviceAddress, sizeof(uint32_t), numClusters * sizeof(uint32_t)};
    cmdInst.srcInfosArray = {clasDynSrcInfosBuf.deviceAddress, sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV), instInfos.size() * sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV)};

    VkClusterAccelerationStructureCommandsInfoNV cmdDynBlas{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdDynBlas.input = blasIn;
    cmdDynBlas.dstImplicitData = clasDynBlasDataBuf.deviceAddress;
    cmdDynBlas.scratchData = clasDynScratchBuf.deviceAddress;
    cmdDynBlas.dstAddressesArray = {clasDynBlasAddrDevBuf.deviceAddress, sizeof(uint64_t), sizeof(uint64_t)};
    cmdDynBlas.dstSizesArray = {clasDynBlasSizeDevBuf.deviceAddress, sizeof(uint32_t), sizeof(uint32_t)};
    cmdDynBlas.srcInfosArray = {clasDynBlasSrcInfoBuf.deviceAddress, sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV), sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV)};

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        pfnCmdBuildClas(cmd, &cmdInst);
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bar.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        bar.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        bar.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        bar.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
        vkCmdPipelineBarrier2(cmd, &dep);
        pfnCmdBuildClas(cmd, &cmdDynBlas);
    });
    vmaInvalidateAllocation(ctx.allocator, clasDynBlasAddrDevBuf.allocation, 0, sizeof(uint64_t));
    clasDynPedestalBlasAddr = *static_cast<const uint64_t*>(clasDynBlasAddrDevBuf.allocInfo.pMappedData);
    hasTier4DynamicClas = (clasDynPedestalBlasAddr != 0);

    // 4. Allocate Dynamic PTLAS (4 instances across 3 partitions + global)
    {
        VkPartitionedAccelerationStructureFlagsNV ptFlags{VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV};
        ptFlags.enablePartitionTranslation = VK_TRUE;
        VkPartitionedAccelerationStructureInstancesInputNV ptIn{VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV, &ptFlags};
        ptIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        ptIn.instanceCount = 4;
        ptIn.maxInstancePerPartitionCount = 2;
        ptIn.partitionCount = 3;
        ptIn.maxInstanceInGlobalPartitionCount = 2;

        VkAccelerationStructureBuildSizesInfoKHR ptSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        pfnGetPtlasSizes(ctx.device, &ptIn, &ptSizes);

        ptlasDynBuf = ctx.createBuffer(
            std::max<VkDeviceSize>(4096, ptSizes.accelerationStructureSize),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 256);
        ptlasDynScratchBuf = ctx.createBuffer(
            std::max<VkDeviceSize>(4096, std::max(ptSizes.buildScratchSize, ptSizes.updateScratchSize)),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 256);
        ptlasDynInstsDevBuf = ctx.createBuffer(
            4u * sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        ptlasDynCmdBuf = ctx.createBuffer(
            sizeof(VkBuildPartitionedAccelerationStructureIndirectCommandNV),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        ptlasDynCountBuf = ctx.createBuffer(
            sizeof(uint32_t),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        VkBuildPartitionedAccelerationStructureIndirectCommandNV ptCmd{};
        ptCmd.opType = VK_PARTITIONED_ACCELERATION_STRUCTURE_OP_TYPE_WRITE_INSTANCE_NV;
        ptCmd.argCount = 4u;
        ptCmd.argData = {ptlasDynInstsDevBuf.deviceAddress, sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV)};
        uint32_t opCnt = 1u;
        ctx.uploadBufferData(ptlasDynCmdBuf, &ptCmd, sizeof(ptCmd));
        ctx.uploadBufferData(ptlasDynCountBuf, &opCnt, sizeof(uint32_t));
    }

    // 5. Allocate Standard Tier 4 Dynamic TLAS (4 instances)
    {
        tier4TlasInstsDevBuf = ctx.createBuffer(
            4u * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        instData.data.deviceAddress = tier4TlasInstsDevBuf.deviceAddress;
        VkAccelerationStructureGeometryKHR tGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tGeom.geometry.instances = instData;

        uint32_t instCount = 4;
        VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        bgi.geometryCount = 1;
        bgi.pGeometries = &tGeom;

        VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &instCount, &sz);

        tier4Tlas.buffer = ctx.createBuffer(
            sz.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        tier4TlasScratchBuf = ctx.createBuffer(
            std::max<VkDeviceSize>(4096, sz.buildScratchSize),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 256);

        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        asci.buffer = tier4Tlas.buffer.buffer;
        asci.size = sz.accelerationStructureSize;
        asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        vkCreateAccelerationStructureKHR(ctx.device, &asci, nullptr, &tier4Tlas.handle);
        VkAccelerationStructureDeviceAddressInfoKHR adai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        adai.accelerationStructure = tier4Tlas.handle;
        tier4Tlas.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &adai);
    }

    // Hardware Ray Tracing Motion Blur TLAS (VK_NV_ray_tracing_motion_blur)
    // Spec mandates 160-byte stride for VkAccelerationStructureMotionInstanceNV arrays (sizeof struct is 152 bytes).
    // 4 instances: [0] clasDynPedestal (STATIC), [1] tier4StaticSphereBlas (STATIC), [2] lssBlas (STATIC), [3] tier4HeroSphereBlas (MATRIX_MOTION).
    if (ctx.caps.hasMotionBlur) {
        motionInstDevBuf = ctx.createBuffer(
            4u * 160u,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 16);

        VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        instData.data.deviceAddress = motionInstDevBuf.deviceAddress;
        VkAccelerationStructureGeometryKHR tGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tGeom.geometry.instances = instData;

        uint32_t instCount = 4;
        VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_MOTION_BIT_NV | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        bgi.geometryCount = 1;
        bgi.pGeometries = &tGeom;

        VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &instCount, &sz);

        motionTlas.buffer = ctx.createBuffer(
            sz.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        motionTlasScratchBuf = ctx.createBuffer(
            std::max<VkDeviceSize>(4096, sz.buildScratchSize),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 256);

        VkAccelerationStructureMotionInfoNV motionInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_MOTION_INFO_NV};
        motionInfo.maxInstances = 4;
        motionInfo.flags = 0;

        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, &motionInfo};
        asci.createFlags = VK_ACCELERATION_STRUCTURE_CREATE_MOTION_BIT_NV;
        asci.buffer = motionTlas.buffer.buffer;
        asci.size = sz.accelerationStructureSize;
        asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        if (vkCreateAccelerationStructureKHR(ctx.device, &asci, nullptr, &motionTlas.handle) == VK_SUCCESS) {
            VkAccelerationStructureDeviceAddressInfoKHR adai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            adai.accelerationStructure = motionTlas.handle;
            motionTlas.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &adai);
            hasTier4Motion = true;
        }
    }

    // Perform initial synchronous build of tier4Tlas + motionTlas + ptlasDynBuf
    bool dummyUpdated = false;
    lastDispAmp_ = -1.0f;
    lastDispTime_ = -1.0f;
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        updateTier4DynamicScene(ctx, cmd, 0.0f, 0.0f, false, false, 0.0f, 1.0f / 60.0f, dummyUpdated);
    });
    return true;
}

void RnlAccelerationStructures::updateTier4DynamicScene(
    const VkContext& ctx,
    VkCommandBuffer cmd,
    float timeSec,
    float dispAmp,
    bool enableOrbit,
    bool enableMotionBlur,
    float shutterSpeed,
    float dtSec,
    bool& outUpdated) const
{
    outUpdated = false;
    if (!hasTier4DynamicClas) return;

    auto pfnCmdBuildClas = vkCmdBuildClusterAccelerationStructureIndirectNV
        ? vkCmdBuildClusterAccelerationStructureIndirectNV
        : reinterpret_cast<PFN_vkCmdBuildClusterAccelerationStructureIndirectNV>(vkGetDeviceProcAddr(ctx.device, "vkCmdBuildClusterAccelerationStructureIndirectNV"));
    auto pfnCmdBuildPtlas = vkCmdBuildPartitionedAccelerationStructuresNV
        ? vkCmdBuildPartitionedAccelerationStructuresNV
        : reinterpret_cast<PFN_vkCmdBuildPartitionedAccelerationStructuresNV>(vkGetDeviceProcAddr(ctx.device, "vkCmdBuildPartitionedAccelerationStructuresNV"));

    auto barrierMem = [&](VkPipelineStageFlags2 sStg, VkAccessFlags2 sAcc, VkPipelineStageFlags2 dStg, VkAccessFlags2 dAcc) {
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bar.srcStageMask = sStg; bar.srcAccessMask = sAcc;
        bar.dstStageMask = dStg; bar.dstAccessMask = dAcc;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
        vkCmdPipelineBarrier2(cmd, &dep);
    };

    // 1. Dynamic Displaced CLAS Pedestal rebuild when dispAmp changed or animated
    const bool needDisplace = (lastDispAmp_ < 0.0f) || (dispAmp > 1e-5f) || (std::abs(dispAmp - lastDispAmp_) > 1e-5f);
    if (needDisplace && displacePipe_ && pfnCmdBuildClas) {
        struct DisplacePushCpu {
            uint32_t vertexCount;
            float dispAmp;
            float timeSec;
            float pad;
        } push{clasVertexCount, dispAmp, timeSec, 0.0f};

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, displacePipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, displacePl_, 0, 1, &displaceDs_, 0, nullptr);
        vkCmdPushConstants(cmd, displacePl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (clasVertexCount + 63u) / 64u, 1u, 1u);

        barrierMem(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);

        constexpr uint32_t kClusterMaxTris = 64u;
        uint32_t maxVertsInCluster = 0;
        for (uint32_t ci = 0; ci < clasClusterCount; ++ci) {
            uint32_t vEnd = (ci + 1 < clasClusterCount) ? clasVertBase_[ci + 1] : clasVertexCount;
            maxVertsInCluster = std::max(maxVertsInCluster, vEnd - clasVertBase_[ci]);
        }

        VkClusterAccelerationStructureTriangleClusterInputNV triClustInput{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
        triClustInput.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triClustInput.maxGeometryIndexValue = 0;
        triClustInput.maxClusterUniqueGeometryCount = 1;
        triClustInput.maxClusterTriangleCount = std::min(kClusterMaxTris, ctx.caps.clasProps.maxTrianglesPerCluster);
        triClustInput.maxClusterVertexCount = std::min(maxVertsInCluster, ctx.caps.clasProps.maxVerticesPerCluster);
        triClustInput.maxTotalTriangleCount = clasTriangleCount;
        triClustInput.maxTotalVertexCount = clasVertexCount;
        triClustInput.minPositionTruncateBitCount = 0;

        VkClusterAccelerationStructureInputInfoNV instIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
        instIn.maxAccelerationStructureCount = clasClusterCount;
        instIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        instIn.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
        instIn.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        instIn.opInput.pTriangleClusters = &triClustInput;

        VkClusterAccelerationStructureCommandsInfoNV cmdInst{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
        cmdInst.input = instIn;
        cmdInst.dstImplicitData = clasDynClusterDataBuf.deviceAddress;
        cmdInst.scratchData = clasDynScratchBuf.deviceAddress;
        cmdInst.dstAddressesArray = {clasDynClusterAddrsBuf.deviceAddress, sizeof(uint64_t), clasClusterCount * sizeof(uint64_t)};
        cmdInst.dstSizesArray = {clasDynClusterSizesBuf.deviceAddress, sizeof(uint32_t), clasClusterCount * sizeof(uint32_t)};
        cmdInst.srcInfosArray = {clasDynSrcInfosBuf.deviceAddress, sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV), clasClusterCount * sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV)};

        pfnCmdBuildClas(cmd, &cmdInst);
        barrierMem(
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);

        VkClusterAccelerationStructureClustersBottomLevelInputNV blasClustIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV};
        blasClustIn.maxTotalClusterCount = clasClusterCount;
        blasClustIn.maxClusterCountPerAccelerationStructure = clasClusterCount;

        VkClusterAccelerationStructureInputInfoNV blasIn{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
        blasIn.maxAccelerationStructureCount = 1;
        blasIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        blasIn.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
        blasIn.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        blasIn.opInput.pClustersBottomLevel = &blasClustIn;

        VkClusterAccelerationStructureCommandsInfoNV cmdDynBlas{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
        cmdDynBlas.input = blasIn;
        cmdDynBlas.dstImplicitData = clasDynBlasDataBuf.deviceAddress;
        cmdDynBlas.scratchData = clasDynScratchBuf.deviceAddress;
        cmdDynBlas.dstAddressesArray = {clasDynBlasAddrDevBuf.deviceAddress, sizeof(uint64_t), sizeof(uint64_t)};
        cmdDynBlas.dstSizesArray = {clasDynBlasSizeDevBuf.deviceAddress, sizeof(uint32_t), sizeof(uint32_t)};
        cmdDynBlas.srcInfosArray = {clasDynBlasSrcInfoBuf.deviceAddress, sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV), sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV)};

        pfnCmdBuildClas(cmd, &cmdDynBlas);
        barrierMem(
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

        lastDispAmp_ = dispAmp;
        lastDispTime_ = timeSec;
    }

    // 2. Hero sphere orbital poses at shutter open (T0) & shutter close/present (T1)
    float a1 = 0.0f, y1 = 0.0f;
    float a0 = 0.0f, y0 = 0.0f;
    evalHeroSphereXform(timeSec, enableOrbit, a1, y1);
    float shutterDt = enableMotionBlur ? std::max(0.0f, dtSec * shutterSpeed) : 0.0f;
    evalHeroSphereXform(timeSec - shutterDt, enableOrbit, a0, y0);
    VkTransformMatrixKHR ident = makeHeroTransform(0.0f, 0.0f);
    VkTransformMatrixKHR heroT0 = makeHeroTransform(a0, y0);
    VkTransformMatrixKHR heroT1 = makeHeroTransform(a1, y1);

    // 3. Upload instance arrays inline via vkCmdUpdateBuffer + GPU-side 8-byte patch of clasDynBlasAddrDevBuf
    VkAccelerationStructureInstanceKHR t4Insts[4]{};
    for (int i = 0; i < 4; ++i) {
        t4Insts[i].transform = ident;
        t4Insts[i].mask = 0xFFu;
        t4Insts[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }
    t4Insts[0].instanceCustomIndex = 3u;
    t4Insts[0].accelerationStructureReference = clasDynPedestalBlasAddr;
    t4Insts[1].instanceCustomIndex = 1u;
    t4Insts[1].accelerationStructureReference = tier4StaticSphereBlas.deviceAddress;
    t4Insts[2].instanceCustomIndex = 2u;
    t4Insts[2].accelerationStructureReference = lssBlas.deviceAddress;
    t4Insts[3].instanceCustomIndex = 4u;
    t4Insts[3].transform = heroT1;
    t4Insts[3].accelerationStructureReference = tier4HeroSphereBlas.deviceAddress;

    vkCmdUpdateBuffer(cmd, tier4TlasInstsDevBuf.buffer, 0, sizeof(t4Insts), t4Insts);

    VkPartitionedAccelerationStructureWriteInstanceDataNV ptInsts[4]{};
    ptInsts[0].transform = ident;
    ptInsts[0].instanceID = 3u; ptInsts[0].instanceMask = 0xFFu;
    ptInsts[0].instanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;
    ptInsts[0].instanceIndex = 0u; ptInsts[0].partitionIndex = 0u;
    ptInsts[0].accelerationStructure = clasDynPedestalBlasAddr;

    ptInsts[1].transform = ident;
    ptInsts[1].instanceID = 1u; ptInsts[1].instanceMask = 0xFFu;
    ptInsts[1].instanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;
    ptInsts[1].instanceIndex = 1u; ptInsts[1].partitionIndex = 1u;
    ptInsts[1].accelerationStructure = tier4StaticSphereBlas.deviceAddress;

    ptInsts[2].transform = ident;
    ptInsts[2].instanceID = 2u; ptInsts[2].instanceMask = 0xFFu;
    ptInsts[2].instanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;
    ptInsts[2].instanceIndex = 2u; ptInsts[2].partitionIndex = VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV;
    ptInsts[2].accelerationStructure = lssBlas.deviceAddress;

    ptInsts[3].transform = heroT1;
    ptInsts[3].instanceID = 4u; ptInsts[3].instanceMask = 0xFFu;
    ptInsts[3].instanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;
    ptInsts[3].instanceIndex = 3u; ptInsts[3].partitionIndex = 2u;
    ptInsts[3].accelerationStructure = tier4HeroSphereBlas.deviceAddress;

    vkCmdUpdateBuffer(cmd, ptlasDynInstsDevBuf.buffer, 0, sizeof(ptInsts), ptInsts);

    struct alignas(16) MotionInstanceSlot {
        VkAccelerationStructureMotionInstanceNV inst{};
        uint8_t pad[160u - sizeof(VkAccelerationStructureMotionInstanceNV)]{};
    };
    static_assert(sizeof(MotionInstanceSlot) == 160u, "Vulkan motion instance array stride must be 160 bytes");

    MotionInstanceSlot mInsts[4]{};
    if (hasTier4Motion) {
        mInsts[0].inst.type = VK_ACCELERATION_STRUCTURE_MOTION_INSTANCE_TYPE_STATIC_NV;
        mInsts[0].inst.data.staticInstance = t4Insts[0];
        mInsts[1].inst.type = VK_ACCELERATION_STRUCTURE_MOTION_INSTANCE_TYPE_STATIC_NV;
        mInsts[1].inst.data.staticInstance = t4Insts[1];
        mInsts[2].inst.type = VK_ACCELERATION_STRUCTURE_MOTION_INSTANCE_TYPE_STATIC_NV;
        mInsts[2].inst.data.staticInstance = t4Insts[2];
        mInsts[3].inst.type = VK_ACCELERATION_STRUCTURE_MOTION_INSTANCE_TYPE_MATRIX_MOTION_NV;
        mInsts[3].inst.data.matrixMotionInstance.transformT0 = heroT0;
        mInsts[3].inst.data.matrixMotionInstance.transformT1 = heroT1;
        mInsts[3].inst.data.matrixMotionInstance.instanceCustomIndex = 4u;
        mInsts[3].inst.data.matrixMotionInstance.mask = 0xFFu;
        mInsts[3].inst.data.matrixMotionInstance.instanceShaderBindingTableRecordOffset = 0u;
        mInsts[3].inst.data.matrixMotionInstance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        mInsts[3].inst.data.matrixMotionInstance.accelerationStructureReference = tier4HeroSphereBlas.deviceAddress;
        vkCmdUpdateBuffer(cmd, motionInstDevBuf.buffer, 0, sizeof(mInsts), mInsts);
    }

    barrierMem(
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);

    // Patch latest clasDynBlasAddrDevBuf (8 bytes) on GPU into instance 0 without CPU readback
    {
        VkBufferCopy cpyT4{0, offsetof(VkAccelerationStructureInstanceKHR, accelerationStructureReference), sizeof(uint64_t)};
        vkCmdCopyBuffer(cmd, clasDynBlasAddrDevBuf.buffer, tier4TlasInstsDevBuf.buffer, 1, &cpyT4);

        VkBufferCopy cpyPt{0, offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, accelerationStructure), sizeof(uint64_t)};
        vkCmdCopyBuffer(cmd, clasDynBlasAddrDevBuf.buffer, ptlasDynInstsDevBuf.buffer, 1, &cpyPt);

        if (hasTier4Motion) {
            VkBufferCopy cpyMot{0, offsetof(VkAccelerationStructureMotionInstanceNV, data.staticInstance.accelerationStructureReference), sizeof(uint64_t)};
            vkCmdCopyBuffer(cmd, clasDynBlasAddrDevBuf.buffer, motionInstDevBuf.buffer, 1, &cpyMot);
        }
    }

    barrierMem(
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);

    // 4. Build standard Tier 4 TLAS
    {
        VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        instData.data.deviceAddress = tier4TlasInstsDevBuf.deviceAddress;
        VkAccelerationStructureGeometryKHR tGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tGeom.geometry.instances = instData;
        VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        bgi.geometryCount = 1;
        bgi.pGeometries = &tGeom;
        bgi.dstAccelerationStructure = tier4Tlas.handle;
        bgi.scratchData.deviceAddress = tier4TlasScratchBuf.deviceAddress;
        VkAccelerationStructureBuildRangeInfoKHR rng{4, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* pRng = &rng;
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pRng);
    }

    // 5. Build Motion Blur TLAS
    if (hasTier4Motion) {
        VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        instData.data.deviceAddress = motionInstDevBuf.deviceAddress;
        VkAccelerationStructureGeometryKHR tGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tGeom.geometry.instances = instData;
        VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_MOTION_BIT_NV | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        bgi.geometryCount = 1;
        bgi.pGeometries = &tGeom;
        bgi.dstAccelerationStructure = motionTlas.handle;
        bgi.scratchData.deviceAddress = motionTlasScratchBuf.deviceAddress;
        VkAccelerationStructureBuildRangeInfoKHR rng{4, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* pRng = &rng;
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pRng);
    }

    // 6. Build/Update Dynamic PTLAS
    if (pfnCmdBuildPtlas) {
        VkPartitionedAccelerationStructureFlagsNV ptFlags{VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV};
        ptFlags.enablePartitionTranslation = VK_TRUE;
        VkPartitionedAccelerationStructureInstancesInputNV ptIn{VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV, &ptFlags};
        ptIn.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        ptIn.instanceCount = 4;
        ptIn.maxInstancePerPartitionCount = 2;
        ptIn.partitionCount = 3;
        ptIn.maxInstanceInGlobalPartitionCount = 2;

        VkBuildPartitionedAccelerationStructureInfoNV ptBuild{VK_STRUCTURE_TYPE_BUILD_PARTITIONED_ACCELERATION_STRUCTURE_INFO_NV};
        ptBuild.input = ptIn;
        ptBuild.srcAccelerationStructureData = 0;
        ptBuild.dstAccelerationStructureData = ptlasDynBuf.deviceAddress;
        ptBuild.scratchData = ptlasDynScratchBuf.deviceAddress;
        ptBuild.srcInfos = ptlasDynCmdBuf.deviceAddress;
        ptBuild.srcInfosCount = ptlasDynCountBuf.deviceAddress;
        pfnCmdBuildPtlas(cmd, &ptBuild);
    }

    barrierMem(
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);
    outUpdated = true;
}

void RnlAccelerationStructures::destroy(const VkContext& ctx) {
    if (displacePipe_) vkDestroyPipeline(ctx.device, displacePipe_, nullptr);
    if (displacePl_) vkDestroyPipelineLayout(ctx.device, displacePl_, nullptr);
    if (displaceDsl_) vkDestroyDescriptorSetLayout(ctx.device, displaceDsl_, nullptr);
    if (displaceDp_) vkDestroyDescriptorPool(ctx.device, displaceDp_, nullptr);
    if (motionTlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, motionTlas.handle, nullptr);
    if (tier4Tlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, tier4Tlas.handle, nullptr);
    if (tier4HeroSphereBlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, tier4HeroSphereBlas.handle, nullptr);
    if (tier4StaticSphereBlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, tier4StaticSphereBlas.handle, nullptr);
    if (tier3Tlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, tier3Tlas.handle, nullptr);
    if (tlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, tlas.handle, nullptr);
    if (lssBlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, lssBlas.handle, nullptr);
    if (sphereBlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, sphereBlas.handle, nullptr);
    if (triBlas.handle && vkDestroyAccelerationStructureKHR) vkDestroyAccelerationStructureKHR(ctx.device, triBlas.handle, nullptr);
    ctx.destroyBuffer(motionTlasScratchBuf);
    ctx.destroyBuffer(motionInstDevBuf);
    ctx.destroyBuffer(motionTlas.buffer);
    ctx.destroyBuffer(tier4TlasScratchBuf);
    ctx.destroyBuffer(tier4TlasInstsDevBuf);
    ctx.destroyBuffer(tier4Tlas.buffer);
    ctx.destroyBuffer(ptlasDynCountBuf);
    ctx.destroyBuffer(ptlasDynCmdBuf);
    ctx.destroyBuffer(ptlasDynInstsDevBuf);
    ctx.destroyBuffer(ptlasDynScratchBuf);
    ctx.destroyBuffer(ptlasDynBuf);
    ctx.destroyBuffer(clasDynScratchBuf);
    ctx.destroyBuffer(clasDynBlasSizeDevBuf);
    ctx.destroyBuffer(clasDynBlasAddrDevBuf);
    ctx.destroyBuffer(clasDynBlasSrcInfoBuf);
    ctx.destroyBuffer(clasDynSrcInfosBuf);
    ctx.destroyBuffer(clasDynBlasDataBuf);
    ctx.destroyBuffer(clasDynClusterSizesBuf);
    ctx.destroyBuffer(clasDynClusterAddrsBuf);
    ctx.destroyBuffer(clasDynClusterDataBuf);
    ctx.destroyBuffer(clasTemplateSizesBuf);
    ctx.destroyBuffer(clasTemplateAddrsBuf);
    ctx.destroyBuffer(clasTemplateDataBuf);
    ctx.destroyBuffer(clasDynVertexBuf);
    ctx.destroyBuffer(tier4HeroSphereMapBuf);
    ctx.destroyBuffer(tier4HeroSphereRadBuf);
    ctx.destroyBuffer(tier4HeroSpherePosBuf);
    ctx.destroyBuffer(tier4HeroSphereBlas.buffer);
    ctx.destroyBuffer(tier4StaticSphereMapBuf);
    ctx.destroyBuffer(tier4StaticSphereRadBuf);
    ctx.destroyBuffer(tier4StaticSpherePosBuf);
    ctx.destroyBuffer(tier4StaticSphereBlas.buffer);
    ctx.destroyBuffer(tier3Tlas.buffer);
    ctx.destroyBuffer(ptlasScratchBuf);
    ctx.destroyBuffer(ptlasBuf);
    ctx.destroyBuffer(clasBlasDataBuf);
    ctx.destroyBuffer(clasClusterSizesBuf);
    ctx.destroyBuffer(clasClusterAddrsBuf);
    ctx.destroyBuffer(clasClusterDataBuf);
    ctx.destroyBuffer(clasTriVertIndicesBuf);
    ctx.destroyBuffer(clasClusterTriBaseBuf);
    ctx.destroyBuffer(clasIndexBuf);
    ctx.destroyBuffer(clasVertexBuf);
    ctx.destroyBuffer(tlas.buffer);
    ctx.destroyBuffer(lssBlas.buffer);
    ctx.destroyBuffer(sphereBlas.buffer);
    ctx.destroyBuffer(triBlas.buffer);
    ctx.destroyBuffer(triVertexBuf);
    ctx.destroyBuffer(triIndexBuf);
    ctx.destroyBuffer(spherePosBuf);
    ctx.destroyBuffer(sphereRadBuf);
    ctx.destroyBuffer(lssVertexBuf);
    ctx.destroyBuffer(lssRadBuf);
    ctx.destroyBuffer(materialBuf);
    ctx.destroyBuffer(sphereMetaBuf);
    ctx.destroyBuffer(lssSegMetaBuf);
    *this = {};
}

} // namespace rnl
