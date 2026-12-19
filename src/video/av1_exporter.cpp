#include "video/av1_exporter.h"

extern "C" {
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/mem.h>
#include <libavutil/pixfmt.h>
}

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace rnl {

namespace {

uint32_t alignUp(uint32_t v, uint32_t a) {
    return (a > 1u) ? (((v + a - 1u) / a) * a) : v;
}

std::vector<uint32_t> loadSpvWords(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint32_t> w(sz / 4);
    ifs.read(reinterpret_cast<char*>(w.data()), sz);
    return w;
}

struct MuxerCtx {
    AVFormatContext* fmt = nullptr;
    AVStream* stream = nullptr;
    AVRational srcTimeBase{1, 60};
    bool headerWritten = false;
};

uint32_t findMemoryType(const VkPhysicalDeviceMemoryProperties& mp, uint32_t typeBits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (typeBits & (1u << i)) return i;
    }
    return 0;
}

VkVideoProfileInfoKHR makeAv1Profile(
    VkVideoEncodeUsageInfoKHR& usageOut,
    VkVideoEncodeAV1ProfileInfoKHR& av1ProfOut,
    VkVideoProfileInfoKHR& profOut)
{
    av1ProfOut = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR};
    av1ProfOut.stdProfile = STD_VIDEO_AV1_PROFILE_MAIN;

    usageOut = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_USAGE_INFO_KHR, &av1ProfOut};
    usageOut.videoUsageHints = VK_VIDEO_ENCODE_USAGE_RECORDING_BIT_KHR;
    usageOut.videoContentHints = VK_VIDEO_ENCODE_CONTENT_RENDERED_BIT_KHR;
    usageOut.tuningMode = VK_VIDEO_ENCODE_TUNING_MODE_HIGH_QUALITY_KHR;

    profOut = {VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, &usageOut};
    profOut.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
    profOut.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR;
    profOut.lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
    profOut.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
    return profOut;
}

} // namespace

bool Av1Exporter::createP010Pipeline(
    const VkContext& ctx,
    const std::string& shaderDir,
    uint32_t creditsW,
    uint32_t creditsH,
    std::string* err)
{
    creditsW_ = creditsW;
    creditsH_ = creditsH;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslCi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslCi.bindingCount = 4;
    dslCi.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &p010Dsl_) != VK_SUCCESS) {
        if (err) *err = "Av1Exporter p010 DSL creation failed";
        return false;
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo plCi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &p010Dsl_;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcr;
    vkCreatePipelineLayout(ctx.device, &plCi, nullptr, &p010PipeLayout_);

    auto words = loadSpvWords(shaderDir + "/p010_pack.spv");
    if (words.empty()) {
        if (err) *err = "Missing compiled SPIR-V: " + shaderDir + "/p010_pack.spv";
        return false;
    }
    VkShaderModuleCreateInfo smCi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smCi.codeSize = words.size() * sizeof(uint32_t);
    smCi.pCode = words.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    vkCreateShaderModule(ctx.device, &smCi, nullptr, &sm);

    VkComputePipelineCreateInfo cpCi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpCi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "csPackP010", nullptr};
    cpCi.layout = p010PipeLayout_;
    VkResult vr = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpCi, nullptr, &p010Pipeline_);
    vkDestroyShaderModule(ctx.device, sm, nullptr);
    if (vr != VK_SUCCESS) {
        if (err) *err = "vkCreateComputePipelines failed for p010_pack";
        return false;
    }

    VkDescriptorPoolSize psz[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo dpCi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpCi.maxSets = 4;
    dpCi.poolSizeCount = 3;
    dpCi.pPoolSizes = psz;
    vkCreateDescriptorPool(ctx.device, &dpCi, nullptr, &descPool_);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descPool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p010Dsl_;
    vkAllocateDescriptorSets(ctx.device, &dsai, &p010Set_);

    // Optional Saliency Quantization Delta Map compute pipeline
    if (cfg_.enableQuantizationMap && ctx.caps.hasAv1QuantMap && ctx.caps.av1QuantMapTexelW > 0 && ctx.caps.av1QuantMapTexelH > 0) {
        VkDescriptorSetLayoutBinding qb[] = {
            {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo qdci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        qdci.bindingCount = 3; qdci.pBindings = qb;
        vkCreateDescriptorSetLayout(ctx.device, &qdci, nullptr, &qMapDsl_);

        VkPushConstantRange qpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 52};
        VkPipelineLayoutCreateInfo qplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        qplci.setLayoutCount = 1; qplci.pSetLayouts = &qMapDsl_;
        qplci.pushConstantRangeCount = 1; qplci.pPushConstantRanges = &qpcr;
        vkCreatePipelineLayout(ctx.device, &qplci, nullptr, &qMapPipeLayout_);

        auto qwords = loadSpvWords(shaderDir + "/rnl_av1_qmap.spv");
        if (!qwords.empty()) {
            VkShaderModuleCreateInfo qsmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            qsmci.codeSize = qwords.size() * 4; qsmci.pCode = qwords.data();
            VkShaderModule qsm = VK_NULL_HANDLE;
            if (vkCreateShaderModule(ctx.device, &qsmci, nullptr, &qsm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo qcpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                qcpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, qsm, "csAv1QMap", nullptr};
                qcpci.layout = qMapPipeLayout_;
                if (vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &qcpci, nullptr, &qMapPipeline_) == VK_SUCCESS) {
                    dsai.pSetLayouts = &qMapDsl_;
                    if (vkAllocateDescriptorSets(ctx.device, &dsai, &qMapSet_) != VK_SUCCESS) {
                        qMapSet_ = VK_NULL_HANDLE;
                        vkDestroyPipeline(ctx.device, qMapPipeline_, nullptr);
                        qMapPipeline_ = VK_NULL_HANDLE;
                    }
                }
                vkDestroyShaderModule(ctx.device, qsm, nullptr);
            }
        }
    }
    return true;
}

bool Av1Exporter::initVulkanVideoSession(const VkContext& ctx, std::string* err) {
    if (!ctx.caps.hasAv1Encode || ctx.videoEncodeFamily == UINT32_MAX || !ctx.videoEncodeQueue) {
        if (err) *err = "GPU0 hardware AV1 video encode queue unavailable";
        return false;
    }

    VkVideoEncodeUsageInfoKHR usageInfo{};
    VkVideoEncodeAV1ProfileInfoKHR av1Prof{};
    VkVideoProfileInfoKHR prof{};
    makeAv1Profile(usageInfo, av1Prof, prof);

    VkVideoEncodeAV1QuantizationMapCapabilitiesKHR av1QMapCaps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUANTIZATION_MAP_CAPABILITIES_KHR};
    VkVideoEncodeQuantizationMapCapabilitiesKHR qMapCaps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_CAPABILITIES_KHR, &av1QMapCaps};
    VkVideoEncodeAV1CapabilitiesKHR av1Caps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR};
    if (qMapPipeline_ != VK_NULL_HANDLE && ctx.caps.hasAv1QuantMap) {
        av1Caps.pNext = &qMapCaps;
    }
    VkVideoEncodeCapabilitiesKHR encCaps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR, &av1Caps};
    VkVideoCapabilitiesKHR vidCaps{VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, &encCaps};
    if (vkGetPhysicalDeviceVideoCapabilitiesKHR(ctx.physicalDevice, &prof, &vidCaps) != VK_SUCCESS) {
        if (err) *err = "vkGetPhysicalDeviceVideoCapabilitiesKHR(AV1 10-bit) failed";
        return false;
    }

    if (cfg_.width < vidCaps.minCodedExtent.width || cfg_.height < vidCaps.minCodedExtent.height ||
        cfg_.width > vidCaps.maxCodedExtent.width || cfg_.height > vidCaps.maxCodedExtent.height) {
        if (err) *err = "Requested AV1 video extent outside device minCodedExtent/maxCodedExtent";
        return false;
    }

    minBitstreamOffsetAlign_ = std::max<VkDeviceSize>(256u, vidCaps.minBitstreamBufferOffsetAlignment);
    minBitstreamSizeAlign_ = std::max<VkDeviceSize>(256u, vidCaps.minBitstreamBufferSizeAlignment);
    uint32_t alignW = std::max({2u, vidCaps.pictureAccessGranularity.width, av1Caps.codedPictureAlignment.width});
    uint32_t alignH = std::max({2u, vidCaps.pictureAccessGranularity.height, av1Caps.codedPictureAlignment.height});
    codedW_ = alignUp(cfg_.width, alignW);
    codedH_ = alignUp(cfg_.height, alignH);

    qIndexIntra_ = std::clamp(cfg_.constantQIndex, av1Caps.minQIndex, av1Caps.maxQIndex);
    qIndexInter_ = std::clamp(cfg_.constantQIndex + 4u, av1Caps.minQIndex, av1Caps.maxQIndex);
    av1LevelIdx_ = static_cast<uint8_t>(std::min<uint32_t>((cfg_.width > 2048u) ? 13u : 9u, uint32_t(av1Caps.maxLevel))); // 5.1 (4K) or 4.1 (1080p)

    // Query supported 10-bit P010 format for SRC & DPB & Quantization Delta Map
    VkVideoProfileListInfoKHR profList{VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR};
    profList.profileCount = 1;
    profList.pProfiles = &prof;

    VkVideoEncodeAV1SuperblockSizeFlagsKHR qMapCompatSb = 0;
    VkImageCreateFlags qMapImgFlags = 0;
    useQMap_ = false;
    if (qMapPipeline_ != VK_NULL_HANDLE && qMapSet_ != VK_NULL_HANDLE && ctx.caps.hasAv1QuantMap &&
        ctx.caps.av1QuantMapTexelW > 0 && ctx.caps.av1QuantMapTexelH > 0 &&
        av1QMapCaps.minQIndexDelta < av1QMapCaps.maxQIndexDelta) {
        VkPhysicalDeviceVideoFormatInfoKHR vfi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, &profList};
        vfi.imageUsage = VK_IMAGE_USAGE_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        uint32_t cnt = 0;
        vkGetPhysicalDeviceVideoFormatPropertiesKHR(ctx.physicalDevice, &vfi, &cnt, nullptr);
        if (cnt > 0) {
            std::vector<VkVideoFormatPropertiesKHR> props(cnt, VkVideoFormatPropertiesKHR{VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
            std::vector<VkVideoFormatQuantizationMapPropertiesKHR> qp(cnt, VkVideoFormatQuantizationMapPropertiesKHR{VK_STRUCTURE_TYPE_VIDEO_FORMAT_QUANTIZATION_MAP_PROPERTIES_KHR});
            std::vector<VkVideoFormatAV1QuantizationMapPropertiesKHR> av1qp(cnt, VkVideoFormatAV1QuantizationMapPropertiesKHR{VK_STRUCTURE_TYPE_VIDEO_FORMAT_AV1_QUANTIZATION_MAP_PROPERTIES_KHR});
            for (uint32_t i = 0; i < cnt; ++i) {
                qp[i].pNext = &av1qp[i];
                props[i].pNext = &qp[i];
            }
            vkGetPhysicalDeviceVideoFormatPropertiesKHR(ctx.physicalDevice, &vfi, &cnt, props.data());
            for (uint32_t i = 0; i < cnt; ++i) {
                if (props[i].format == VK_FORMAT_R8_SINT &&
                    qp[i].quantizationMapTexelSize.width > 0 && qp[i].quantizationMapTexelSize.height > 0) {
                    qMapTexelW_ = qp[i].quantizationMapTexelSize.width;
                    qMapTexelH_ = qp[i].quantizationMapTexelSize.height;
                    // VUID-vkCmdEncodeVideoKHR-pNext-10316: extent must match ceil(srcRes.codedExtent / texelSize)
                    qMapW_ = (cfg_.width + qMapTexelW_ - 1u) / qMapTexelW_;
                    qMapH_ = (cfg_.height + qMapTexelH_ - 1u) / qMapTexelH_;
                    if (qMapW_ <= qMapCaps.maxQuantizationMapExtent.width &&
                        qMapH_ <= qMapCaps.maxQuantizationMapExtent.height) {
                        qMapMinDelta_ = av1QMapCaps.minQIndexDelta;
                        qMapMaxDelta_ = av1QMapCaps.maxQIndexDelta;
                        qMapRowStride_ = alignUp(qMapW_, 4u);
                        qMapCompatSb = av1qp[i].compatibleSuperblockSizes;
                        qMapImgFlags = props[i].imageCreateFlags;
                        useQMap_ = true;
                        break;
                    }
                }
            }
        }
    }

    auto pickFormat = [&](VkImageUsageFlags usage, VkFormat& outFmt, VkImageCreateFlags& outFlags) {
        VkPhysicalDeviceVideoFormatInfoKHR vfi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, &profList};
        vfi.imageUsage = usage;
        uint32_t cnt = 0;
        vkGetPhysicalDeviceVideoFormatPropertiesKHR(ctx.physicalDevice, &vfi, &cnt, nullptr);
        std::vector<VkVideoFormatPropertiesKHR> props(cnt, VkVideoFormatPropertiesKHR{VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
        if (cnt > 0) vkGetPhysicalDeviceVideoFormatPropertiesKHR(ctx.physicalDevice, &vfi, &cnt, props.data());
        for (const auto& p : props) {
            if (p.format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16) {
                outFmt = p.format;
                outFlags = p.imageCreateFlags;
                return true;
            }
        }
        if (!props.empty()) {
            outFmt = props[0].format;
            outFlags = props[0].imageCreateFlags;
            return true;
        }
        return false;
    };

    VkFormat srcFmt = VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
    VkFormat dpbFmt = VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
    VkImageCreateFlags srcFlags = 0, dpbFlags = 0;
    if (!pickFormat(VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT, srcFmt, srcFlags) ||
        !pickFormat(VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR, dpbFmt, dpbFlags)) {
        if (err) *err = "No compatible 10-bit AV1 encode format returned";
        return false;
    }

    // Create Video Session
    VkVideoEncodeAV1SessionCreateInfoKHR av1SessCi{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR};
    av1SessCi.useMaxLevel = VK_TRUE;
    av1SessCi.maxLevel = static_cast<StdVideoAV1Level>(std::min<uint32_t>(av1LevelIdx_, uint32_t(av1Caps.maxLevel)));

    VkVideoSessionCreateInfoKHR sessCi{VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR, &av1SessCi};
    sessCi.flags = useQMap_ ? VK_VIDEO_SESSION_CREATE_ALLOW_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR : 0u;
    sessCi.queueFamilyIndex = ctx.videoEncodeFamily;
    sessCi.pVideoProfile = &prof;
    sessCi.pictureFormat = srcFmt;
    sessCi.maxCodedExtent = {codedW_, codedH_};
    sessCi.referencePictureFormat = dpbFmt;
    sessCi.maxDpbSlots = std::min(kDpbCount, vidCaps.maxDpbSlots);
    sessCi.maxActiveReferencePictures = std::min(1u, vidCaps.maxActiveReferencePictures);
    sessCi.pStdHeaderVersion = &vidCaps.stdHeaderVersion;

    if (vkCreateVideoSessionKHR(ctx.device, &sessCi, nullptr, &videoSession_) != VK_SUCCESS) {
        if (err) *err = "vkCreateVideoSessionKHR(AV1 10-bit) failed";
        return false;
    }

    // Bind Video Session device memory
    uint32_t memReqCount = 0;
    vkGetVideoSessionMemoryRequirementsKHR(ctx.device, videoSession_, &memReqCount, nullptr);
    std::vector<VkVideoSessionMemoryRequirementsKHR> memReqs(
        memReqCount, VkVideoSessionMemoryRequirementsKHR{VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR});
    if (memReqCount > 0) {
        vkGetVideoSessionMemoryRequirementsKHR(ctx.device, videoSession_, &memReqCount, memReqs.data());
    }

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(ctx.physicalDevice, &mp);
    std::vector<VkBindVideoSessionMemoryInfoKHR> bindInfos;
    sessionMem_.resize(memReqCount, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < memReqCount; ++i) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = memReqs[i].memoryRequirements.size;
        mai.memoryTypeIndex = findMemoryType(mp, memReqs[i].memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &sessionMem_[i]) != VK_SUCCESS) {
            if (err) *err = "vkAllocateMemory failed for AV1 video session";
            return false;
        }
        VkBindVideoSessionMemoryInfoKHR bi{VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR};
        bi.memoryBindIndex = memReqs[i].memoryBindIndex;
        bi.memory = sessionMem_[i];
        bi.memoryOffset = 0;
        bi.memorySize = memReqs[i].memoryRequirements.size;
        bindInfos.push_back(bi);
    }
    if (!bindInfos.empty() &&
        vkBindVideoSessionMemoryKHR(ctx.device, videoSession_, uint32_t(bindInfos.size()), bindInfos.data()) != VK_SUCCESS) {
        if (err) *err = "vkBindVideoSessionMemoryKHR failed";
        return false;
    }

    // Create AV1 Sequence Header parameters (10-bit Main Profile + HDR10 BT.2020 PQ)
    StdVideoAV1ColorConfig colorCfg{};
    colorCfg.flags.color_description_present_flag = 1;
    colorCfg.flags.color_range = 0; // Limited range ITU-R BT.2100 (64..940)
    colorCfg.BitDepth = 10;
    colorCfg.subsampling_x = 1;
    colorCfg.subsampling_y = 1;
    colorCfg.color_primaries = STD_VIDEO_AV1_COLOR_PRIMARIES_BT_2020;
    colorCfg.transfer_characteristics = STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_SMPTE_2084;
    colorCfg.matrix_coefficients = STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT_2020_NCL;
    colorCfg.chroma_sample_position = STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_VERTICAL;

    StdVideoAV1TimingInfo timing{};
    timing.flags.equal_picture_interval = 1;
    timing.num_units_in_display_tick = 1;
    timing.time_scale = std::max(1u, cfg_.fps);
    timing.num_ticks_per_picture_minus_1 = 0;

    StdVideoAV1SequenceHeader seqHdr{};
    bool prefer128Sb = (av1Caps.superblockSizes & VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_128_BIT_KHR) != 0u;
    if (useQMap_ && qMapCompatSb != 0u && !(qMapCompatSb & VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_128_BIT_KHR)) {
        prefer128Sb = false;
    }
    seqHdr.flags.use_128x128_superblock = prefer128Sb ? 1u : 0u;
    seqHdr.flags.enable_order_hint = 1;
    seqHdr.flags.enable_cdef = 1;
    seqHdr.flags.timing_info_present_flag = 1;
    seqHdr.seq_profile = STD_VIDEO_AV1_PROFILE_MAIN;
    seqHdr.frame_width_bits_minus_1 = 15;
    seqHdr.frame_height_bits_minus_1 = 15;
    seqHdr.max_frame_width_minus_1 = static_cast<uint16_t>(cfg_.width - 1u);
    seqHdr.max_frame_height_minus_1 = static_cast<uint16_t>(cfg_.height - 1u);
    seqHdr.order_hint_bits_minus_1 = 7;
    seqHdr.seq_force_integer_mv = STD_VIDEO_AV1_SELECT_INTEGER_MV;
    seqHdr.seq_force_screen_content_tools = STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS;
    seqHdr.pColorConfig = &colorCfg;
    seqHdr.pTimingInfo = &timing;

    StdVideoEncodeAV1OperatingPointInfo opInfo{};
    opInfo.flags.low_delay_mode_flag = 1;
    opInfo.operating_point_idc = 0;
    opInfo.seq_level_idx = av1LevelIdx_;
    opInfo.seq_tier = 0;

    VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR qmSpCi{VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_SESSION_PARAMETERS_CREATE_INFO_KHR};
    qmSpCi.quantizationMapTexelSize = {qMapTexelW_, qMapTexelH_};

    VkVideoEncodeAV1SessionParametersCreateInfoKHR av1SpCi{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR};
    if (useQMap_) av1SpCi.pNext = &qmSpCi;
    av1SpCi.pStdSequenceHeader = &seqHdr;
    av1SpCi.stdOperatingPointCount = 1;
    av1SpCi.pStdOperatingPoints = &opInfo;

    VkVideoSessionParametersCreateInfoKHR spCi{VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR, &av1SpCi};
    spCi.flags = useQMap_ ? VK_VIDEO_SESSION_PARAMETERS_CREATE_QUANTIZATION_MAP_COMPATIBLE_BIT_KHR : 0u;
    spCi.videoSession = videoSession_;
    if (vkCreateVideoSessionParametersKHR(ctx.device, &spCi, nullptr, &videoParams_) != VK_SUCCESS) {
        if (err) *err = "vkCreateVideoSessionParametersKHR(AV1) failed";
        return false;
    }

    // Retrieve hardware-generated Sequence Header OBU for av1C extradata
    VkVideoEncodeSessionParametersGetInfoKHR spGet{VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR};
    spGet.videoSessionParameters = videoParams_;
    VkVideoEncodeSessionParametersFeedbackInfoKHR spFb{VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_FEEDBACK_INFO_KHR};
    size_t seqSz = 0;
    vkGetEncodedVideoSessionParametersKHR(ctx.device, &spGet, &spFb, &seqSz, nullptr);
    std::vector<uint8_t> seqObu(seqSz);
    if (seqSz > 0) {
        vkGetEncodedVideoSessionParametersKHR(ctx.device, &spGet, &spFb, &seqSz, seqObu.data());
    }
    seqHdrObu_ = seqObu;

    // Allocate staging Y / UV images + VIDEO_ENCODE_SRC P010 + DPB images
    VkImageUsageFlags yUvUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    imgY_ = ctx.createImage(codedW_, codedH_, VK_FORMAT_R16_UNORM, yUvUsage);
    imgUV_ = ctx.createImage(codedW_ / 2u, codedH_ / 2u, VK_FORMAT_R16G16_UNORM, yUvUsage);

    uint32_t qFams[2] = {ctx.graphicsFamily, ctx.videoEncodeFamily};
    bool sameFam = (ctx.graphicsFamily == ctx.videoEncodeFamily);

    auto createVidImg = [&](uint32_t imgW, uint32_t imgH, VkImageUsageFlags usage, VkImageCreateFlags flags, VkFormat fmt, VkImage& outImg, VkImageView& outView, VmaAllocation& outAlloc, bool concurrent) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &profList};
        ici.flags = flags;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {imgW, imgH, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = (concurrent && !sameFam) ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
        if (concurrent && !sameFam) {
            ici.queueFamilyIndexCount = 2;
            ici.pQueueFamilyIndices = qFams;
        }
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(ctx.allocator, &ici, &aci, &outImg, &outAlloc, nullptr) != VK_SUCCESS) return false;
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = outImg;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return vkCreateImageView(ctx.device, &ivci, nullptr, &outView) == VK_SUCCESS;
    };

    if (!createVidImg(codedW_, codedH_, VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT, srcFlags, srcFmt, videoSrcImage_, videoSrcView_, videoSrcAlloc_, true)) {
        if (err) *err = "Failed creating AV1 P010 VIDEO_ENCODE_SRC image";
        return false;
    }
    separateDpbImages_ = (vidCaps.flags & VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR) != 0u;
    if (separateDpbImages_) {
        for (uint32_t i = 0; i < kDpbCount; ++i) {
            if (!createVidImg(codedW_, codedH_, VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR, dpbFlags, dpbFmt, dpbImages_[i], dpbViews_[i], dpbAllocs_[i], false)) {
                if (err) *err = "Failed creating AV1 DPB image";
                return false;
            }
        }
    } else {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &profList};
        ici.flags = dpbFlags;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = dpbFmt;
        ici.extent = {codedW_, codedH_, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = kDpbCount;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(ctx.allocator, &ici, &aci, &dpbImages_[0], &dpbAllocs_[0], nullptr) != VK_SUCCESS) {
            if (err) *err = "Failed creating layered AV1 DPB image";
            return false;
        }
        for (uint32_t i = 0; i < kDpbCount; ++i) {
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = dpbImages_[0];
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            ivci.format = dpbFmt;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, i, 1};
            if (vkCreateImageView(ctx.device, &ivci, nullptr, &dpbViews_[i]) != VK_SUCCESS) {
                if (err) *err = "Failed creating layered AV1 DPB view";
                return false;
            }
        }
    }
    if (useQMap_) {
        VkDeviceSize packedBytes = VkDeviceSize(qMapRowStride_) * qMapH_;
        qMapPackedBuf_ = ctx.createBuffer(
            std::max<VkDeviceSize>(256u, packedBytes),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        if (!qMapPackedBuf_.buffer || !createVidImg(qMapW_, qMapH_,
                VK_IMAGE_USAGE_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                qMapImgFlags, VK_FORMAT_R8_SINT, qMapImage_, qMapView_, qMapAlloc_, true)) {
            useQMap_ = false;
            ctx.destroyBuffer(qMapPackedBuf_);
        }
    }

    // Host-cached bitstream output buffer chained with VkVideoProfileListInfoKHR (VUID-04814/08201)
    VkDeviceSize bsBytes = std::max<VkDeviceSize>(16u * 1024u * 1024u, alignUp(codedW_ * codedH_ * 2u, uint32_t(minBitstreamSizeAlign_)));
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &profList};
        bci.size = bsBytes;
        bci.usage = VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        if (ctx.caps.memTypeHostCached != UINT32_MAX) {
            aci.memoryTypeBits = (1u << ctx.caps.memTypeHostCached);
        }
        bitstreamBuf_ = {};
        if (vmaCreateBuffer(ctx.allocator, &bci, &aci, &bitstreamBuf_.buffer, &bitstreamBuf_.allocation, &bitstreamBuf_.allocInfo) != VK_SUCCESS ||
            !bitstreamBuf_.allocInfo.pMappedData) {
            if (err) *err = "Failed allocating AV1 bitstream buffer";
            return false;
        }
        bitstreamBuf_.size = bsBytes;
    }

    VkQueryPoolVideoEncodeFeedbackCreateInfoKHR fbInfo{VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR, &prof};
    fbInfo.encodeFeedbackFlags =
        VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
        VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, &fbInfo};
    qpci.queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR;
    qpci.queryCount = 1;
    if (vkCreateQueryPool(ctx.device, &qpci, nullptr, &encodeFeedbackPool_) != VK_SUCCESS) {
        if (err) *err = "vkCreateQueryPool(VIDEO_ENCODE_FEEDBACK) failed";
        return false;
    }

    // Command pools & sync
    VkCommandPoolCreateInfo gpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    gpci.queueFamilyIndex = ctx.graphicsFamily;
    gpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(ctx.device, &gpci, nullptr, &gfxPool_);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = gfxPool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vkAllocateCommandBuffers(ctx.device, &cbai, &gfxCmd_);

    VkCommandPoolCreateInfo epci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    epci.queueFamilyIndex = ctx.videoEncodeFamily;
    epci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(ctx.device, &epci, nullptr, &encPool_);
    cbai.commandPool = encPool_;
    vkAllocateCommandBuffers(ctx.device, &cbai, &encCmd_);

    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    vkCreateSemaphore(ctx.device, &sci, nullptr, &p010ReadySem_);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(ctx.device, &fci, nullptr, &encDoneFence_);

    // Transition imgY_, imgUV_ -> GENERAL
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkContext::cmdTransitionGeneral(cmd, imgY_.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT);
        VkContext::cmdTransitionGeneral(cmd, imgUV_.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT);
    });

    return openMuxer(seqObu, err);
}

bool Av1Exporter::openMuxer(const std::vector<uint8_t>& seqHdrObu, std::string* err) {
    auto* m = new MuxerCtx();
    if (avformat_alloc_output_context2(&m->fmt, nullptr, nullptr, cfg_.outputPath.c_str()) < 0 || !m->fmt) {
        delete m;
        if (err) *err = "avformat_alloc_output_context2 failed for: " + cfg_.outputPath;
        return false;
    }

    m->stream = avformat_new_stream(m->fmt, nullptr);
    if (!m->stream) {
        avformat_free_context(m->fmt);
        delete m;
        if (err) *err = "avformat_new_stream failed";
        return false;
    }

    AVCodecParameters* cp = m->stream->codecpar;
    cp->codec_type = AVMEDIA_TYPE_VIDEO;
    cp->codec_id = AV_CODEC_ID_AV1;
    cp->width = static_cast<int>(cfg_.width);
    cp->height = static_cast<int>(cfg_.height);
    cp->format = AV_PIX_FMT_P010LE;
    cp->color_range = AVCOL_RANGE_MPEG;
    cp->color_primaries = AVCOL_PRI_BT2020;
    cp->color_trc = AVCOL_TRC_SMPTE2084;
    cp->color_space = AVCOL_SPC_BT2020_NCL;
    cp->chroma_location = AVCHROMA_LOC_LEFT;

    m->srcTimeBase = AVRational{1, static_cast<int>(cfg_.fps)};
    m->stream->time_base = m->srcTimeBase;
    m->stream->avg_frame_rate = AVRational{static_cast<int>(cfg_.fps), 1};
    m->stream->r_frame_rate = AVRational{static_cast<int>(cfg_.fps), 1};

    // av1C 4-byte config record + hardware sequence header OBU
    const size_t extraSz = 4 + seqHdrObu.size();
    cp->extradata = static_cast<uint8_t*>(av_mallocz(extraSz + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!cp->extradata) {
        avformat_free_context(m->fmt);
        delete m;
        if (err) *err = "av_mallocz failed for av1C extradata";
        return false;
    }
    cp->extradata_size = static_cast<int>(extraSz);
    cp->extradata[0] = 0x81; // marker=1, version=1
    cp->extradata[1] = static_cast<uint8_t>(av1LevelIdx_ & 0x1F); // profile=0 Main
    cp->extradata[2] = 0x4D; // high_bitdepth=1, twelve_bit=0, mono=0, subsampling_x=1, subsampling_y=1, csp=1 (VERTICAL/LEFT)
    cp->extradata[3] = 0x00;
    if (!seqHdrObu.empty()) {
        std::memcpy(cp->extradata + 4, seqHdrObu.data(), seqHdrObu.size());
    }

    // HDR10 SMPTE 2086 Mastering Display + MaxCLL/MaxFALL side data
    AVMasteringDisplayMetadata* mdm = av_mastering_display_metadata_alloc();
    if (mdm) {
        // ITU-R BT.2020 primaries (0.708,0.292; 0.170,0.797; 0.131,0.046; D65 0.3127,0.3290)
        mdm->display_primaries[0][0] = {708, 1000}; mdm->display_primaries[0][1] = {292, 1000};
        mdm->display_primaries[1][0] = {170, 1000}; mdm->display_primaries[1][1] = {797, 1000};
        mdm->display_primaries[2][0] = {131, 1000}; mdm->display_primaries[2][1] = {46, 1000};
        mdm->white_point[0] = {3127, 10000}; mdm->white_point[1] = {3290, 10000};
        mdm->has_primaries = 1;
        mdm->min_luminance = {1, 10000};
        mdm->max_luminance = {static_cast<int>(cfg_.maxNits), 1};
        mdm->has_luminance = 1;
        auto* sd = av_packet_side_data_add(
            &cp->coded_side_data, &cp->nb_coded_side_data,
            AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
            reinterpret_cast<uint8_t*>(mdm), sizeof(*mdm), 0);
        if (!sd) av_free(mdm);
    }

    AVContentLightMetadata* cll = av_content_light_metadata_alloc(nullptr);
    if (cll) {
        cll->MaxCLL = static_cast<unsigned>(cfg_.maxNits);
        cll->MaxFALL = static_cast<unsigned>(std::max(100.0f, cfg_.maxNits * 0.4f));
        auto* sd = av_packet_side_data_add(
            &cp->coded_side_data, &cp->nb_coded_side_data,
            AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
            reinterpret_cast<uint8_t*>(cll), sizeof(*cll), 0);
        if (!sd) av_free(cll);
    }

    if (!(m->fmt->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&m->fmt->pb, cfg_.outputPath.c_str(), AVIO_FLAG_WRITE) < 0) {
            avformat_free_context(m->fmt);
            delete m;
            if (err) *err = "avio_open failed for: " + cfg_.outputPath;
            return false;
        }
    }
    if (avformat_write_header(m->fmt, nullptr) < 0) {
        if (m->fmt->pb) avio_closep(&m->fmt->pb);
        avformat_free_context(m->fmt);
        delete m;
        if (err) *err = "avformat_write_header failed";
        return false;
    }
    m->headerWritten = true;
    muxerState_ = m;
    return true;
}

bool Av1Exporter::open(
    const VkContext& ctx,
    const RnlGpuAssets& assets,
    const std::string& shaderDir,
    const Av1ExportConfig& cfg,
    std::string* err)
{
    if (isOpen_) close(ctx);
    cfg_ = cfg;
    cfg_.fps = std::max(1u, cfg_.fps);
    if (cfg_.width < 16u || cfg_.height < 16u) {
        if (err) *err = "Invalid AV1 export dimensions";
        return false;
    }
    frameIndex_ = 0;
    totalBytes_ = 0;
    dpbSlotPing_ = 0;
    dpbInitialized_ = false;
    separateDpbImages_ = true;
    boundHdrView_ = VK_NULL_HANDLE;
    useQMap_ = false;

    if (!createP010Pipeline(ctx, shaderDir, assets.creditsTex.width, assets.creditsTex.height, err)) {
        close(ctx);
        return false;
    }
    if (!initVulkanVideoSession(ctx, err)) {
        close(ctx);
        return false;
    }

    // Bind credits + Y + UV descriptors once (slot 0 src HDR updated per image if resized/swapped)
    VkDescriptorImageInfo iCr{VK_NULL_HANDLE, assets.creditsTex.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iY{VK_NULL_HANDLE, imgY_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo iUv{VK_NULL_HANDLE, imgUV_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3]{};
    w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p010Set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iCr, nullptr, nullptr};
    w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p010Set_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY, nullptr, nullptr};
    w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p010Set_, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iUv, nullptr, nullptr};
    vkUpdateDescriptorSets(ctx.device, 3, w, 0, nullptr);
    if (useQMap_ && qMapSet_) {
        VkDescriptorBufferInfo qBuf{qMapPackedBuf_.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet qw[2]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, qMapSet_, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iCr, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, qMapSet_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &qBuf, nullptr},
        };
        vkUpdateDescriptorSets(ctx.device, 2, qw, 0, nullptr);
    }

    isOpen_ = true;
    return true;
}

bool Av1Exporter::submitFrame(
    const VkContext& ctx,
    const AllocatedImage& hdrLinearImg,
    float creditsAlpha,
    std::string* err)
{
    if (!isOpen_) return false;
    if (hdrLinearImg.view != boundHdrView_) {
        VkDescriptorImageInfo iHdr{VK_NULL_HANDLE, hdrLinearImg.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p010Set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iHdr, nullptr, nullptr};
        uint32_t cnt = 1;
        if (useQMap_ && qMapSet_) {
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, qMapSet_, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iHdr, nullptr, nullptr};
            cnt = 2;
        }
        vkUpdateDescriptorSets(ctx.device, cnt, w, 0, nullptr);
        boundHdrView_ = hdrLinearImg.view;
    }

    // 1. Graphics Queue (Queue 0): Run p010_pack compute + plane copy -> videoSrcImage_ (VIDEO_ENCODE_SRC_KHR)
    vkResetCommandPool(ctx.device, gfxPool_, 0);
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(gfxCmd_, &cbbi);

    struct P010Push {
        uint32_t width, height;
        float paperWhiteNits, maxNits, exposureScale, creditsAlpha;
        uint32_t creditsW, creditsH;
    } push{cfg_.width, cfg_.height, cfg_.paperWhiteNits, cfg_.maxNits, cfg_.exposureScale, creditsAlpha, creditsW_, creditsH_};

    vkCmdBindPipeline(gfxCmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p010Pipeline_);
    vkCmdBindDescriptorSets(gfxCmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p010PipeLayout_, 0, 1, &p010Set_, 0, nullptr);
    vkCmdPushConstants(gfxCmd_, p010PipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    uint32_t qw = (cfg_.width + 1u) / 2u;
    uint32_t qh = (cfg_.height + 1u) / 2u;
    vkCmdDispatch(gfxCmd_, (qw + 15u) / 16u, (qh + 15u) / 16u, 1u);

    VkImageMemoryBarrier2 preCopy[3]{};
    auto setImgBar = [&](VkImageMemoryBarrier2& b, VkImage img, VkImageAspectFlags asp,
                         VkPipelineStageFlags2 sStg, VkAccessFlags2 sAcc, VkImageLayout oldL,
                         VkPipelineStageFlags2 dStg, VkAccessFlags2 dAcc, VkImageLayout newL) {
        b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = sStg; b.srcAccessMask = sAcc;
        b.dstStageMask = dStg; b.dstAccessMask = dAcc;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {asp, 0, 1, 0, 1};
    };
    setImgBar(preCopy[0], imgY_.image, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
    setImgBar(preCopy[1], imgUV_.image, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
    setImgBar(preCopy[2], videoSrcImage_, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, (frameIndex_ == 0) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkDependencyInfo preDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    preDep.imageMemoryBarrierCount = 3;
    preDep.pImageMemoryBarriers = preCopy;
    vkCmdPipelineBarrier2(gfxCmd_, &preDep);

    VkImageCopy copyY{};
    copyY.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copyY.dstSubresource = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1};
    copyY.extent = {cfg_.width, cfg_.height, 1};
    vkCmdCopyImage(gfxCmd_, imgY_.image, VK_IMAGE_LAYOUT_GENERAL, videoSrcImage_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyY);

    VkImageCopy copyUV{};
    copyUV.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copyUV.dstSubresource = {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1};
    copyUV.extent = {qw, qh, 1};
    vkCmdCopyImage(gfxCmd_, imgUV_.image, VK_IMAGE_LAYOUT_GENERAL, videoSrcImage_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyUV);

    if (useQMap_ && qMapPipeline_ && qMapSet_) {
        struct QMapPushCpu {
            uint32_t width, height, qMapW, qMapH, qMapRowStride, texelW, texelH;
            int32_t minDelta, maxDelta;
            float creditsAlpha;
            uint32_t creditsW, creditsH;
            float exposureScale;
        } qPush{
            cfg_.width, cfg_.height, qMapW_, qMapH_, qMapRowStride_, qMapTexelW_, qMapTexelH_,
            qMapMinDelta_, qMapMaxDelta_, creditsAlpha, creditsW_, creditsH_, cfg_.exposureScale
        };
        vkCmdBindPipeline(gfxCmd_, VK_PIPELINE_BIND_POINT_COMPUTE, qMapPipeline_);
        vkCmdBindDescriptorSets(gfxCmd_, VK_PIPELINE_BIND_POINT_COMPUTE, qMapPipeLayout_, 0, 1, &qMapSet_, 0, nullptr);
        vkCmdPushConstants(gfxCmd_, qMapPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qPush), &qPush);
        uint32_t qgx = ((qMapRowStride_ / 4u) + 7u) / 8u;
        uint32_t qgy = (qMapH_ + 7u) / 8u;
        vkCmdDispatch(gfxCmd_, qgx, qgy, 1u);

        VkMemoryBarrier2 bufBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bufBar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bufBar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bufBar.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        bufBar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkImageMemoryBarrier2 qPreBar{};
        setImgBar(qPreBar, qMapImage_, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, (frameIndex_ == 0) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_VIDEO_ENCODE_QUANTIZATION_MAP_KHR,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkDependencyInfo qPreDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        qPreDep.memoryBarrierCount = 1; qPreDep.pMemoryBarriers = &bufBar;
        qPreDep.imageMemoryBarrierCount = 1; qPreDep.pImageMemoryBarriers = &qPreBar;
        vkCmdPipelineBarrier2(gfxCmd_, &qPreDep);

        VkBufferImageCopy qCpy{};
        qCpy.bufferRowLength = qMapRowStride_;
        qCpy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        qCpy.imageExtent = {qMapW_, qMapH_, 1};
        vkCmdCopyBufferToImage(gfxCmd_, qMapPackedBuf_.buffer, qMapImage_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &qCpy);
    }

    VkImageMemoryBarrier2 postCopy[2]{};
    setImgBar(postCopy[0], videoSrcImage_, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR);
    uint32_t postCnt = 1;
    if (useQMap_) {
        setImgBar(postCopy[1], qMapImage_, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_VIDEO_ENCODE_QUANTIZATION_MAP_KHR);
        postCnt = 2;
    }
    VkDependencyInfo postDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    postDep.imageMemoryBarrierCount = postCnt;
    postDep.pImageMemoryBarriers = postCopy;
    vkCmdPipelineBarrier2(gfxCmd_, &postDep);
    vkEndCommandBuffer(gfxCmd_);

    VkCommandBufferSubmitInfo gCbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    gCbsi.commandBuffer = gfxCmd_;
    VkSemaphoreSubmitInfo gSig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    gSig.semaphore = p010ReadySem_;
    gSig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 gSi{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    gSi.commandBufferInfoCount = 1; gSi.pCommandBufferInfos = &gCbsi;
    gSi.signalSemaphoreInfoCount = 1; gSi.pSignalSemaphoreInfos = &gSig;
    VkResult gr = vkQueueSubmit2(ctx.graphicsQueue, 1, &gSi, VK_NULL_HANDLE);
    if (gr != VK_SUCCESS) {
        std::fprintf(stderr, "gfxQueue submit failed: %d\n", int(gr));
        return false;
    }

    // 2. Video Encode Queue (Queue 4): Record AV1 10-bit encode
    vkResetCommandPool(ctx.device, encPool_, 0);
    vkBeginCommandBuffer(encCmd_, &cbbi);

    if (!dpbInitialized_) {
        if (separateDpbImages_) {
            VkImageMemoryBarrier2 dpbBars[kDpbCount]{};
            for (uint32_t i = 0; i < kDpbCount; ++i) {
                setImgBar(dpbBars[i], dpbImages_[i], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR, VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR);
            }
            VkDependencyInfo dpbDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dpbDep.imageMemoryBarrierCount = kDpbCount;
            dpbDep.pImageMemoryBarriers = dpbBars;
            vkCmdPipelineBarrier2(encCmd_, &dpbDep);
        } else {
            VkImageMemoryBarrier2 dpbBar{};
            setImgBar(dpbBar, dpbImages_[0], VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR, VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR);
            dpbBar.subresourceRange.layerCount = kDpbCount;
            VkDependencyInfo dpbDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dpbDep.imageMemoryBarrierCount = 1;
            dpbDep.pImageMemoryBarriers = &dpbBar;
            vkCmdPipelineBarrier2(encCmd_, &dpbDep);
        }
        dpbInitialized_ = true;
    } else {
        // Inter-frame DPB synchronization barrier (VIDEO_ENCODE_WRITE -> VIDEO_ENCODE_READ | WRITE)
        VkMemoryBarrier2 dpbMemBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        dpbMemBar.srcStageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR;
        dpbMemBar.srcAccessMask = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR;
        dpbMemBar.dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR;
        dpbMemBar.dstAccessMask = VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR;
        VkDependencyInfo dpbDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dpbDep.memoryBarrierCount = 1;
        dpbDep.pMemoryBarriers = &dpbMemBar;
        vkCmdPipelineBarrier2(encCmd_, &dpbDep);
    }

    vkCmdResetQueryPool(encCmd_, encodeFeedbackPool_, 0, 1);

    const bool isKey = (frameIndex_ == 0) || (cfg_.gopLength > 0 && (frameIndex_ % cfg_.gopLength) == 0);
    const uint32_t setupSlot = dpbSlotPing_;
    const uint32_t refSlot = 1u - dpbSlotPing_;

    VkVideoPictureResourceInfoKHR dpbSetupRes{VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR};
    dpbSetupRes.codedOffset = {0, 0};
    dpbSetupRes.codedExtent = {cfg_.width, cfg_.height};
    dpbSetupRes.baseArrayLayer = 0u; // dpbViews_[setupSlot] already selects layer when !separateDpbImages_
    dpbSetupRes.imageViewBinding = dpbViews_[setupSlot];

    StdVideoEncodeAV1ReferenceInfo stdSetupRef{};
    stdSetupRef.frame_type = isKey ? STD_VIDEO_AV1_FRAME_TYPE_KEY : STD_VIDEO_AV1_FRAME_TYPE_INTER;
    stdSetupRef.RefFrameId = frameIndex_;
    stdSetupRef.OrderHint = static_cast<uint8_t>(frameIndex_ & 0xFFu);

    VkVideoEncodeAV1DpbSlotInfoKHR av1SetupDpb{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR};
    av1SetupDpb.pStdReferenceInfo = &stdSetupRef;

    VkVideoReferenceSlotInfoKHR setupSlotInfo{VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, &av1SetupDpb};
    setupSlotInfo.slotIndex = static_cast<int32_t>(setupSlot);
    setupSlotInfo.pPictureResource = &dpbSetupRes;

    VkVideoPictureResourceInfoKHR dpbRefRes{VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR};
    dpbRefRes.codedOffset = {0, 0};
    dpbRefRes.codedExtent = {cfg_.width, cfg_.height};
    dpbRefRes.baseArrayLayer = 0u;
    dpbRefRes.imageViewBinding = dpbViews_[refSlot];

    StdVideoEncodeAV1ReferenceInfo stdRefInfo{};
    stdRefInfo.frame_type = ((frameIndex_ - 1u) == 0u || ((frameIndex_ - 1u) % std::max(1u, cfg_.gopLength)) == 0u)
        ? STD_VIDEO_AV1_FRAME_TYPE_KEY : STD_VIDEO_AV1_FRAME_TYPE_INTER;
    stdRefInfo.RefFrameId = (frameIndex_ > 0) ? (frameIndex_ - 1u) : 0u;
    stdRefInfo.OrderHint = static_cast<uint8_t>((frameIndex_ > 0 ? frameIndex_ - 1u : 0u) & 0xFFu);

    VkVideoEncodeAV1DpbSlotInfoKHR av1RefDpb{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR};
    av1RefDpb.pStdReferenceInfo = &stdRefInfo;

    VkVideoReferenceSlotInfoKHR beginSlots[2]{};
    // Active reference slot first if inter-frame; reconstructed setup slot uses slotIndex = -1 in BeginCodingInfo
    uint32_t beginSlotCount = 0;
    VkVideoReferenceSlotInfoKHR setupSlotBegin = setupSlotInfo;
    setupSlotBegin.slotIndex = -1;
    if (!isKey && frameIndex_ > 0) {
        beginSlots[0] = {VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, &av1RefDpb, static_cast<int32_t>(refSlot), &dpbRefRes};
        beginSlots[1] = setupSlotBegin;
        beginSlotCount = 2;
    } else {
        beginSlots[0] = setupSlotBegin;
        beginSlotCount = 1;
    }

    VkVideoEncodeAV1RateControlInfoKHR av1Rc{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR};
    av1Rc.gopFrameCount = std::max(1u, cfg_.gopLength);
    av1Rc.keyFramePeriod = std::max(1u, cfg_.gopLength);
    av1Rc.temporalLayerCount = 1;

    VkVideoEncodeRateControlInfoKHR rcInfo{VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR, &av1Rc};
    rcInfo.rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR; // CQP master quality

    // VUID-vkCmdBeginVideoCodingKHR-pBeginInfo-08253: frames >= 1 must chain the current active rate control state
    VkVideoBeginCodingInfoKHR beginInfo{VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR, (frameIndex_ > 0) ? static_cast<const void*>(&rcInfo) : nullptr};
    beginInfo.videoSession = videoSession_;
    beginInfo.videoSessionParameters = videoParams_;
    beginInfo.referenceSlotCount = beginSlotCount;
    beginInfo.pReferenceSlots = beginSlots;
    vkCmdBeginVideoCodingKHR(encCmd_, &beginInfo);

    if (frameIndex_ == 0) {
        VkVideoCodingControlInfoKHR ctrlInfo{VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR, &rcInfo};
        ctrlInfo.flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR;
        vkCmdControlVideoCodingKHR(encCmd_, &ctrlInfo);
    }

    StdVideoAV1TileInfo tileInfo{};
    tileInfo.flags.uniform_tile_spacing_flag = 1;
    tileInfo.TileCols = 1;
    tileInfo.TileRows = 1;

    StdVideoAV1Quantization quant{};
    quant.base_q_idx = static_cast<uint8_t>(isKey ? qIndexIntra_ : qIndexInter_);

    StdVideoAV1CDEF cdef{};
    cdef.cdef_damping_minus_3 = 2;
    cdef.cdef_bits = 1;

    StdVideoAV1LoopFilter lf{};
    lf.loop_filter_level[0] = 6;
    lf.loop_filter_level[1] = 6;

    StdVideoEncodeAV1PictureInfo stdPic{};
    stdPic.flags.show_frame = 1;
    stdPic.flags.showable_frame = 0; // AV1 §6.8.2: shown keyframes/frames are not delayed show_existing_frame targets
    stdPic.flags.reduced_tx_set = 1;
    stdPic.frame_type = isKey ? STD_VIDEO_AV1_FRAME_TYPE_KEY : STD_VIDEO_AV1_FRAME_TYPE_INTER;
    stdPic.frame_presentation_time = frameIndex_;
    stdPic.current_frame_id = frameIndex_;
    stdPic.order_hint = static_cast<uint8_t>(frameIndex_ & 0xFFu);
    stdPic.primary_ref_frame = isKey ? STD_VIDEO_AV1_PRIMARY_REF_NONE : 0u;
    stdPic.refresh_frame_flags = isKey ? 0xFFu : (1u << setupSlot);
    stdPic.render_width_minus_1 = static_cast<uint16_t>(cfg_.width - 1u);
    stdPic.render_height_minus_1 = static_cast<uint16_t>(cfg_.height - 1u);
    stdPic.TxMode = STD_VIDEO_AV1_TX_MODE_SELECT;
    const int8_t validRefIdx = static_cast<int8_t>((!isKey && frameIndex_ > 0) ? refSlot : setupSlot);
    for (int r = 0; r < STD_VIDEO_AV1_REFS_PER_FRAME; ++r) {
        stdPic.ref_frame_idx[r] = validRefIdx; // Always valid 3-bit slot index [0..7]
    }
    stdPic.ref_order_hint[refSlot] = stdRefInfo.OrderHint;
    stdPic.pTileInfo = &tileInfo;
    stdPic.pQuantization = &quant;
    stdPic.pCDEF = &cdef;
    stdPic.pLoopFilter = &lf;

    VkVideoEncodeAV1PictureInfoKHR av1PicInfo{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR};
    av1PicInfo.predictionMode = isKey
        ? VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_INTRA_ONLY_KHR
        : VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_SINGLE_REFERENCE_KHR;
    av1PicInfo.rateControlGroup = isKey
        ? VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_INTRA_KHR
        : VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_PREDICTIVE_KHR;
    av1PicInfo.constantQIndex = quant.base_q_idx;
    av1PicInfo.pStdPictureInfo = &stdPic;
    for (int i = 0; i < VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR; ++i) {
        av1PicInfo.referenceNameSlotIndices[i] = -1;
    }
    if (!isKey && frameIndex_ > 0) {
        av1PicInfo.referenceNameSlotIndices[STD_VIDEO_AV1_REFERENCE_NAME_LAST_FRAME - STD_VIDEO_AV1_REFERENCE_NAME_LAST_FRAME] = static_cast<int32_t>(refSlot);
    }

    VkVideoReferenceSlotInfoKHR refSlotInfo{VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, &av1RefDpb};
    refSlotInfo.slotIndex = static_cast<int32_t>(refSlot);
    refSlotInfo.pPictureResource = &dpbRefRes;

    VkVideoPictureResourceInfoKHR srcRes{VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR};
    srcRes.codedOffset = {0, 0};
    srcRes.codedExtent = {cfg_.width, cfg_.height};
    srcRes.imageViewBinding = videoSrcView_;

    VkVideoEncodeQuantizationMapInfoKHR qMapInfo{VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_INFO_KHR, &av1PicInfo};
    qMapInfo.quantizationMap = qMapView_;
    qMapInfo.quantizationMapExtent = {qMapW_, qMapH_};

    VkVideoEncodeInfoKHR encInfo{VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR, useQMap_ ? static_cast<const void*>(&qMapInfo) : static_cast<const void*>(&av1PicInfo)};
    if (useQMap_) encInfo.flags = VK_VIDEO_ENCODE_WITH_QUANTIZATION_DELTA_MAP_BIT_KHR;
    encInfo.dstBuffer = bitstreamBuf_.buffer;
    encInfo.dstBufferOffset = 0;
    encInfo.dstBufferRange = bitstreamBuf_.size - (bitstreamBuf_.size % minBitstreamSizeAlign_);
    encInfo.srcPictureResource = srcRes;
    encInfo.pSetupReferenceSlot = &setupSlotInfo;
    encInfo.referenceSlotCount = (!isKey && frameIndex_ > 0) ? 1u : 0u;
    encInfo.pReferenceSlots = (!isKey && frameIndex_ > 0) ? &refSlotInfo : nullptr;

    vkCmdBeginQuery(encCmd_, encodeFeedbackPool_, 0, 0);
    vkCmdEncodeVideoKHR(encCmd_, &encInfo);
    vkCmdEndQuery(encCmd_, encodeFeedbackPool_, 0);

    VkVideoEndCodingInfoKHR endInfo{VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR};
    vkCmdEndVideoCodingKHR(encCmd_, &endInfo);
    vkEndCommandBuffer(encCmd_);

    vkResetFences(ctx.device, 1, &encDoneFence_);
    VkSemaphoreSubmitInfo eWait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    eWait.semaphore = p010ReadySem_;
    eWait.stageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR;
    VkCommandBufferSubmitInfo eCbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    eCbsi.commandBuffer = encCmd_;
    VkSubmitInfo2 eSi{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    eSi.waitSemaphoreInfoCount = 1; eSi.pWaitSemaphoreInfos = &eWait;
    eSi.commandBufferInfoCount = 1; eSi.pCommandBufferInfos = &eCbsi;
    VkResult er = vkQueueSubmit2(ctx.videoEncodeQueue, 1, &eSi, encDoneFence_);
    if (er != VK_SUCCESS) {
        std::fprintf(stderr, "encQueue submit failed frame=%u er=%d\n", frameIndex_, int(er));
        if (err) *err = "vkQueueSubmit2(videoEncodeQueue) failed";
        vkDeviceWaitIdle(ctx.device);
        return false;
    }
    VkResult wrF = vkWaitForFences(ctx.device, 1, &encDoneFence_, VK_TRUE, 10000000000ULL);
    if (wrF != VK_SUCCESS) {
        std::fprintf(stderr, "encQueue wait failed frame=%u wr=%d\n", frameIndex_, int(wrF));
        if (err) *err = "vkWaitForFences(encDoneFence) failed or timed out";
        return false;
    }

    // 3. Read feedback (offset, bytesWritten, status) and invalidate host-cached OBU buffer
    int32_t fb[3]{};
    VkResult qr = vkGetQueryPoolResults(
        ctx.device, encodeFeedbackPool_, 0, 1, sizeof(fb), fb, sizeof(fb),
        VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_STATUS_BIT_KHR);
    if (qr != VK_SUCCESS || fb[0] < 0 || fb[1] <= 0 || fb[2] <= 0 ||
        !bitstreamBuf_.allocInfo.pMappedData ||
        (uint64_t(fb[0]) + uint64_t(fb[1])) > bitstreamBuf_.size) {
        std::fprintf(stderr, "AV1 feedback frame=%u isKey=%d qr=%d off=%d bytes=%d status=%d\n",
            frameIndex_, isKey ? 1 : 0, int(qr), fb[0], fb[1], fb[2]);
        if (err) *err = "vkGetQueryPoolResults(VIDEO_ENCODE_FEEDBACK) failed or returned invalid range";
        return false;
    }

    vmaInvalidateAllocation(ctx.allocator, bitstreamBuf_.allocation, static_cast<VkDeviceSize>(fb[0]), static_cast<VkDeviceSize>(fb[1]));
    uint32_t obuOffset = static_cast<uint32_t>(fb[0]);
    uint32_t obuBytes = static_cast<uint32_t>(fb[1]);
    const uint8_t* obuPtr = static_cast<const uint8_t*>(bitstreamBuf_.allocInfo.pMappedData) + obuOffset;

    const size_t prefixBytes = isKey ? seqHdrObu_.size() : 0u;
    const size_t totalPktBytes = prefixBytes + size_t(obuBytes);

    auto* m = static_cast<MuxerCtx*>(muxerState_);
    AVPacket* pkt = av_packet_alloc();
    if (!pkt || av_new_packet(pkt, static_cast<int>(totalPktBytes)) < 0) {
        if (pkt) av_packet_free(&pkt);
        if (err) *err = "av_new_packet failed";
        return false;
    }
    if (prefixBytes > 0) {
        std::memcpy(pkt->data, seqHdrObu_.data(), prefixBytes);
    }
    std::memcpy(pkt->data + prefixBytes, obuPtr, obuBytes);
    pkt->stream_index = m->stream->index;
    pkt->pts = static_cast<int64_t>(frameIndex_);
    pkt->dts = static_cast<int64_t>(frameIndex_);
    pkt->duration = 1;
    av_packet_rescale_ts(pkt, m->srcTimeBase, m->stream->time_base);
    if (isKey) pkt->flags |= AV_PKT_FLAG_KEY;

    int wr = av_interleaved_write_frame(m->fmt, pkt);
    av_packet_free(&pkt);
    if (wr < 0) {
        if (err) *err = "av_interleaved_write_frame failed";
        return false;
    }

    totalBytes_ += totalPktBytes;
    frameIndex_++;
    dpbSlotPing_ = 1u - dpbSlotPing_;
    return true;
}

bool Av1Exporter::close(const VkContext& ctx, std::string* err) {
    bool ok = true;
    if (muxerState_) {
        auto* m = static_cast<MuxerCtx*>(muxerState_);
        if (m->headerWritten && m->fmt) {
            if (av_write_trailer(m->fmt) < 0) {
                if (err) *err = "av_write_trailer failed";
                ok = false;
            }
        }
        if (m->fmt) {
            if (!(m->fmt->oformat->flags & AVFMT_NOFILE) && m->fmt->pb) {
                avio_closep(&m->fmt->pb);
            }
            avformat_free_context(m->fmt);
        }
        delete m;
        muxerState_ = nullptr;
    }

    if (ctx.device) vkDeviceWaitIdle(ctx.device);

    if (encDoneFence_) { vkDestroyFence(ctx.device, encDoneFence_, nullptr); encDoneFence_ = VK_NULL_HANDLE; }
    if (p010ReadySem_) { vkDestroySemaphore(ctx.device, p010ReadySem_, nullptr); p010ReadySem_ = VK_NULL_HANDLE; }
    if (encPool_) { vkDestroyCommandPool(ctx.device, encPool_, nullptr); encPool_ = VK_NULL_HANDLE; }
    if (gfxPool_) { vkDestroyCommandPool(ctx.device, gfxPool_, nullptr); gfxPool_ = VK_NULL_HANDLE; }
    if (encodeFeedbackPool_) { vkDestroyQueryPool(ctx.device, encodeFeedbackPool_, nullptr); encodeFeedbackPool_ = VK_NULL_HANDLE; }

    ctx.destroyBuffer(bitstreamBuf_);
    for (uint32_t i = 0; i < kDpbCount; ++i) {
        if (dpbViews_[i]) { vkDestroyImageView(ctx.device, dpbViews_[i], nullptr); dpbViews_[i] = VK_NULL_HANDLE; }
        if (dpbImages_[i]) { vmaDestroyImage(ctx.allocator, dpbImages_[i], dpbAllocs_[i]); dpbImages_[i] = VK_NULL_HANDLE; dpbAllocs_[i] = VK_NULL_HANDLE; }
    }
    if (videoSrcView_) { vkDestroyImageView(ctx.device, videoSrcView_, nullptr); videoSrcView_ = VK_NULL_HANDLE; }
    if (videoSrcImage_) { vmaDestroyImage(ctx.allocator, videoSrcImage_, videoSrcAlloc_); videoSrcImage_ = VK_NULL_HANDLE; videoSrcAlloc_ = VK_NULL_HANDLE; }
    if (qMapView_) { vkDestroyImageView(ctx.device, qMapView_, nullptr); qMapView_ = VK_NULL_HANDLE; }
    if (qMapImage_) { vmaDestroyImage(ctx.allocator, qMapImage_, qMapAlloc_); qMapImage_ = VK_NULL_HANDLE; qMapAlloc_ = VK_NULL_HANDLE; }
    ctx.destroyBuffer(qMapPackedBuf_);
    ctx.destroyImage(imgUV_);
    ctx.destroyImage(imgY_);

    if (videoParams_) { vkDestroyVideoSessionParametersKHR(ctx.device, videoParams_, nullptr); videoParams_ = VK_NULL_HANDLE; }
    if (videoSession_) { vkDestroyVideoSessionKHR(ctx.device, videoSession_, nullptr); videoSession_ = VK_NULL_HANDLE; }
    for (auto mem : sessionMem_) {
        if (mem) vkFreeMemory(ctx.device, mem, nullptr);
    }
    sessionMem_.clear();

    if (qMapPipeline_) { vkDestroyPipeline(ctx.device, qMapPipeline_, nullptr); qMapPipeline_ = VK_NULL_HANDLE; }
    if (qMapPipeLayout_) { vkDestroyPipelineLayout(ctx.device, qMapPipeLayout_, nullptr); qMapPipeLayout_ = VK_NULL_HANDLE; }
    if (qMapDsl_) { vkDestroyDescriptorSetLayout(ctx.device, qMapDsl_, nullptr); qMapDsl_ = VK_NULL_HANDLE; }
    if (p010Pipeline_) { vkDestroyPipeline(ctx.device, p010Pipeline_, nullptr); p010Pipeline_ = VK_NULL_HANDLE; }
    if (p010PipeLayout_) { vkDestroyPipelineLayout(ctx.device, p010PipeLayout_, nullptr); p010PipeLayout_ = VK_NULL_HANDLE; }
    if (p010Dsl_) { vkDestroyDescriptorSetLayout(ctx.device, p010Dsl_, nullptr); p010Dsl_ = VK_NULL_HANDLE; }
    if (descPool_) { vkDestroyDescriptorPool(ctx.device, descPool_, nullptr); descPool_ = VK_NULL_HANDLE; }
    p010Set_ = VK_NULL_HANDLE;
    qMapSet_ = VK_NULL_HANDLE;
    boundHdrView_ = VK_NULL_HANDLE;
    useQMap_ = false;
    dpbInitialized_ = false;
    seqHdrObu_.clear();

    isOpen_ = false;
    return ok;
}

} // namespace rnl
