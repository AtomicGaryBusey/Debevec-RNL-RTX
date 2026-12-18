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
    bool buildFromScene(const VkContext& ctx, const RnlScene& scene, std::string* err = nullptr, const std::string& shaderDir = RNL_DEFAULT_SHADER_DIR);
    bool initTier4Dynamic(const VkContext& ctx, const RnlScene& scene, const std::string& shaderDir, std::string* err = nullptr);
    void updateTier4DynamicScene(
        const VkContext& ctx,
        VkCommandBuffer cmd,
        float timeSec,
        float dispAmp,
        bool enableOrbit,
        bool enableMotionBlur,
        float shutterSpeed,
        float dtSec,
        bool& outUpdated) const;
    void destroy(const VkContext& ctx);

    static void evalHeroSphereXform(float timeSec, bool enableOrbit, float& outAngleRad, float& outLiftY);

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

    // Tier 4 Blackwell Dynamic CLAS Templates + PTLAS + Hardware Motion Blur TLAS
    BlasHandle tier4StaticSphereBlas;
    BlasHandle tier4HeroSphereBlas;
    BlasHandle tier4Tlas;
    BlasHandle motionTlas;
    bool hasTier4Motion = false;
    bool hasTier4DynamicClas = false;
    uint32_t tier4StaticSphereCount = 0;
    uint32_t tier4HeroSphereCount = 0;
    uint32_t clasVertexCount = 0;

    AllocatedBuffer tier4StaticSpherePosBuf;
    AllocatedBuffer tier4StaticSphereRadBuf;
    AllocatedBuffer tier4StaticSphereMapBuf;
    AllocatedBuffer tier4HeroSpherePosBuf;
    AllocatedBuffer tier4HeroSphereRadBuf;
    AllocatedBuffer tier4HeroSphereMapBuf;

    AllocatedBuffer clasDynVertexBuf;
    AllocatedBuffer clasTemplateDataBuf;
    AllocatedBuffer clasTemplateAddrsBuf;
    AllocatedBuffer clasTemplateSizesBuf;
    AllocatedBuffer clasDynClusterDataBuf;
    AllocatedBuffer clasDynClusterAddrsBuf;
    AllocatedBuffer clasDynClusterSizesBuf;
    AllocatedBuffer clasDynBlasDataBuf;
    AllocatedBuffer clasDynSrcInfosBuf;
    AllocatedBuffer clasDynBlasSrcInfoBuf;
    AllocatedBuffer clasDynBlasAddrDevBuf;
    AllocatedBuffer clasDynBlasSizeDevBuf;
    AllocatedBuffer clasDynScratchBuf;
    VkDeviceAddress clasDynPedestalBlasAddr = 0;

    AllocatedBuffer ptlasDynBuf;
    AllocatedBuffer ptlasDynScratchBuf;
    AllocatedBuffer ptlasDynInstsDevBuf;
    AllocatedBuffer ptlasDynCmdBuf;
    AllocatedBuffer ptlasDynCountBuf;

    AllocatedBuffer tier4TlasInstsDevBuf;
    AllocatedBuffer tier4TlasScratchBuf;
    AllocatedBuffer motionInstDevBuf;
    AllocatedBuffer motionTlasScratchBuf;

    uint32_t genwormLssCount = 0;
    uint32_t coltopLssCount = 0;

private:
    bool buildTier3MegaGeometry(const VkContext& ctx, const RnlScene& scene, std::string* err);
    bool buildTier4StaticAndHeroSpheres(const VkContext& ctx, const RnlScene& scene, std::string* err);

    std::vector<uint32_t> clasVertBase_;
    VkDescriptorSetLayout displaceDsl_ = VK_NULL_HANDLE;
    VkPipelineLayout displacePl_ = VK_NULL_HANDLE;
    VkPipeline displacePipe_ = VK_NULL_HANDLE;
    VkDescriptorPool displaceDp_ = VK_NULL_HANDLE;
    VkDescriptorSet displaceDs_ = VK_NULL_HANDLE;
    mutable float lastDispAmp_ = -1.0f;
    mutable float lastDispTime_ = -1.0f;
};

} // namespace rnl
