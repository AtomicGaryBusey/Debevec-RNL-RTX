#pragma once

#include "platform/vk_context.h"
#include "scene/math_types.h"
#include <cstdint>
#include <vector>

namespace rnl {

struct GpuMaterial {
    float color[3];
    uint32_t type;       // 0=Plastic, 1=Metal, 2=Dielectric, 3=Glow
    float specularity;   // plastic/metal rspec, dielectric IOR
    float roughness;     // plastic/metal rough, dielectric Hartmann
    uint32_t texture;    // 0=None, 1=MarbleTex, 2=EnvProbe
    float pad;
};

struct GpuLssSegment {
    float p0[3];
    float r0;
    float p1[3];
    float r1;
    uint32_t materialId;
    uint32_t pad[3];
};

struct GpuSphereMeta {
    float center[3];
    float radius;
    uint32_t materialId;
    uint32_t pad[3];
};

struct BlasHandle {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    AllocatedBuffer buffer;
    VkDeviceAddress deviceAddress = 0;
};

class RnlAccelerationStructures {
public:
    bool buildFromScene(const VkContext& ctx, const RnlScene& scene, std::string* err = nullptr);
    void destroy(const VkContext& ctx);

    BlasHandle triBlas;
    BlasHandle sphereBlas;
    BlasHandle lssBlas;
    BlasHandle tlas;

    AllocatedBuffer triVertexBuf;
    AllocatedBuffer triIndexBuf;
    AllocatedBuffer spherePosBuf;
    AllocatedBuffer sphereRadBuf;
    AllocatedBuffer lssVertexBuf;
    AllocatedBuffer lssRadBuf;

    // Shader-accessible metadata buffers
    AllocatedBuffer materialBuf;
    AllocatedBuffer sphereMetaBuf;
    AllocatedBuffer lssSegMetaBuf;

    // Phase 5: Blackwell Mega-Geometry (CLAS subdivided marble pedestal + PTLAS)
    BlasHandle tier3Tlas; // Uses clasPedestalBlasAddr + sphereBlas + lssBlas (+ boxenv non-pedestal tris)
    bool hasClas = false;
    bool hasPtlas = false;
    VkDeviceAddress clasPedestalBlasAddr = 0;
    uint32_t clasClusterCount = 0;
    uint32_t clasTriangleCount = 0;
    AllocatedBuffer clasVertexBuf;        // RnlVertex[] for CLAS clusters
    AllocatedBuffer clasIndexBuf;         // uint16_t[] local indices (stride 2)
    AllocatedBuffer clasClusterTriBaseBuf;// uint32_t[clasClusterCount]: global base triangle index for ClusterID() lookup
    AllocatedBuffer clasTriVertIndicesBuf;// uint32_t[clasTriangleCount * 3]: vertex indices into clasVertexBuf
    AllocatedBuffer clasClusterDataBuf;
    AllocatedBuffer clasClusterAddrsBuf;
    AllocatedBuffer clasClusterSizesBuf;
    AllocatedBuffer clasBlasDataBuf;
    AllocatedBuffer ptlasBuf;
    AllocatedBuffer ptlasScratchBuf;

    uint32_t genwormLssCount = 0;
    uint32_t coltopLssCount = 0;

private:
    bool buildTier3MegaGeometry(const VkContext& ctx, const RnlScene& scene, std::string* err);
};

} // namespace rnl
