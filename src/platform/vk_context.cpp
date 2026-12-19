#define VOLK_IMPLEMENTATION
#include "platform/vk_context.h"

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#include <windows.h>
#include <dxgi1_6.h>

#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <sl.h>
#include <sl_consts.h>
#include <sl_dlss.h>
#include <sl_dlss_d.h>
#include <sl_dlss_g.h>
#include <sl_deepdvc.h>
#include <sl_reflex.h>
#include <sl_helpers_vk.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace rnl {

namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL vkDebugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* userData)
{
    auto* ctx = static_cast<VkContext*>(userData);
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT && ctx) {
        ctx->validationErrorCount++;
    }
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT && data && data->pMessage) {
        std::fprintf(stderr, "[VK_%s] %s\n",
            (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR" : "WARN",
            data->pMessage);
    }
    return VK_FALSE;
}

void slLogCallback(sl::LogType type, const char* msg) {
    if (type == sl::LogType::eError && msg) {
        std::fprintf(stderr, "[SL_ERR] %s", msg);
    }
}

GLFWmonitor* findBestMonitorForWindow(GLFWwindow* win) {
    int monCount = 0;
    GLFWmonitor** mons = glfwGetMonitors(&monCount);
    if (!mons || monCount <= 0) return glfwGetPrimaryMonitor();
    if (!win) return mons[0];

    int wx = 0, wy = 0, ww = 0, wh = 0;
    glfwGetWindowPos(win, &wx, &wy);
    glfwGetWindowSize(win, &ww, &wh);

    GLFWmonitor* best = mons[0];
    int bestOverlap = -1;
    for (int i = 0; i < monCount; ++i) {
        int mx = 0, my = 0;
        glfwGetMonitorPos(mons[i], &mx, &my);
        const GLFWvidmode* vm = glfwGetVideoMode(mons[i]);
        if (!vm) continue;
        int mw = vm->width;
        int mh = vm->height;
        int ox = std::max(0, std::min(wx + ww, mx + mw) - std::max(wx, mx));
        int oy = std::max(0, std::min(wy + wh, my + mh) - std::max(wy, my));
        int overlap = ox * oy;
        if (overlap > bestOverlap) {
            bestOverlap = overlap;
            best = mons[i];
        }
    }
    return best;
}

} // namespace

VkContext::~VkContext() {
    shutdown();
}

bool VkContext::init(const VkContextInitDesc& desc, std::string* err) {
    if (initialized_) return true;

    PFN_vkGetInstanceProcAddr slGipa = nullptr;

    // 1. Initialize Streamline before Vulkan instance/device creation (interposer mode on ARM64)
    if (desc.enableStreamline) {
        sl::Preferences slPref{};
        sl::Feature slFeats[] = {
            sl::kFeatureDLSS,
            sl::kFeatureDLSS_RR,
            sl::kFeatureDLSS_G,
            sl::kFeatureReflex,
            sl::kFeatureDeepDVC,
        };
        slPref.featuresToLoad = slFeats;
        slPref.numFeaturesToLoad = 5;
        slPref.renderAPI = sl::RenderAPI::eVulkan;
        slPref.logLevel = sl::LogLevel::eDefault;
        slPref.logMessageCallback = slLogCallback;
        slPref.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
        slPref.applicationId = 231313132;
        slPref.engine = sl::EngineType::eCustom;
        slPref.engineVersion = "1.0.0";
        slPref.projectId = "a0f57b54-1daf-4934-90ae-c4035c19df04";

        sl::Result slRes = slInit(slPref, sl::kSDKVersion);
        if (slRes == sl::Result::eOk) {
            HMODULE slMod = GetModuleHandleA("sl.interposer.dll");
            if (!slMod) {
                slMod = LoadLibraryA("sl.interposer.dll");
                slInterposerModOwned_ = slMod;
            }
            if (slMod) {
                slGipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(slMod, "vkGetInstanceProcAddr"));
                if (slGipa) {
                    volkInitializeCustom(slGipa);
                    streamlineActive_ = true;
                    caps.streamlineLoaded = true;
                }
            }
        }
    }

    if (!streamlineActive_) {
        if (volkInitialize() != VK_SUCCESS) {
            if (err) *err = "volkInitialize failed";
            return false;
        }
    }

    if (!desc.headless) {
        if (streamlineActive_ && slGipa) {
            // Ensure GLFW uses Streamline's interposer loader so vkCreateWin32SurfaceKHR is hooked.
            glfwInitVulkanLoader(slGipa);
        }
        if (!glfwInit()) {
            if (err) *err = "glfwInit failed";
            return false;
        }
        glfwInitialized_ = true;
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_AUTO_ICONIFY, GLFW_FALSE);
        windowedW_ = static_cast<int>(desc.windowWidth);
        windowedH_ = static_cast<int>(desc.windowHeight);
        window = glfwCreateWindow(
            windowedW_,
            windowedH_,
            desc.windowTitle,
            nullptr,
            nullptr);
        if (!window) {
            if (err) *err = "glfwCreateWindow failed";
            return false;
        }
        if (!glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {
            glfwGetWindowPos(window, &windowedX_, &windowedY_);
        }
        if (desc.fullscreen) {
            setFullscreen(true);
        }
    }

    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> layers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, layers.data());
    bool hasVal = false;
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) hasVal = true;
    }

    uint32_t instExtPropCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &instExtPropCount, nullptr);
    std::vector<VkExtensionProperties> instExtProps(instExtPropCount);
    if (instExtPropCount > 0) {
        vkEnumerateInstanceExtensionProperties(nullptr, &instExtPropCount, instExtProps.data());
    }
    auto hasInstExt = [&](const char* name) {
        for (const auto& ep : instExtProps) {
            if (std::strcmp(ep.extensionName, name) == 0) return true;
        }
        return false;
    };

    std::vector<const char*> instExts = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
        VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
        VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME,
    };
    if (hasInstExt(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) {
        instExts.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
        hasGetSurfaceCaps2_ = true;
    }
    if (!desc.headless) {
        uint32_t glfwExtCount = 0;
        const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwExtCount);
        for (uint32_t i = 0; i < glfwExtCount; ++i) {
            if (std::find_if(instExts.begin(), instExts.end(), [&](const char* e) {
                    return std::strcmp(e, glfwExts[i]) == 0;
                }) == instExts.end()) {
                instExts.push_back(glfwExts[i]);
            }
        }
    }

    if (streamlineActive_) {
        sl::Feature slReqs[] = {sl::kFeatureDLSS, sl::kFeatureDLSS_RR, sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeatureDeepDVC};
        for (sl::Feature feat : slReqs) {
            sl::FeatureRequirements req{};
            if (slGetFeatureRequirements(feat, req) == sl::Result::eOk) {
                for (uint32_t ei = 0; ei < req.vkNumInstanceExtensions; ++ei) {
                    const char* extName = req.vkInstanceExtensions[ei];
                    if (extName && std::find_if(instExts.begin(), instExts.end(), [&](const char* e) {
                            return std::strcmp(e, extName) == 0;
                        }) == instExts.end()) {
                        instExts.push_back(extName);
                    }
                }
            }
        }
    }

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "Debevec-RNL-RTX";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "Debevec-RNL-RTX-Blackwell";
    appInfo.apiVersion = VK_API_VERSION_1_4;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    ici.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
    ici.ppEnabledExtensionNames = instExts.data();
    const char* valLayerName = "VK_LAYER_KHRONOS_validation";
    if (desc.enableValidation && hasVal) {
        ici.enabledLayerCount = 1;
        ici.ppEnabledLayerNames = &valLayerName;
        validationActive = true;
    }

    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        if (err) *err = "vkCreateInstance failed";
        return false;
    }
    volkLoadInstance(instance);

    if (validationActive && vkCreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT dmci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        dmci.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dmci.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dmci.pfnUserCallback = vkDebugCallback;
        dmci.pUserData = this;
        vkCreateDebugUtilsMessengerEXT(instance, &dmci, nullptr, &debugMessenger_);
    }

    if (!desc.headless) {
        HWND hwnd = glfwGetWin32Window(window);
        if (vkCreateWin32SurfaceKHR && hwnd) {
            VkWin32SurfaceCreateInfoKHR wsci{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
            wsci.hinstance = GetModuleHandleW(nullptr);
            wsci.hwnd = hwnd;
            if (vkCreateWin32SurfaceKHR(instance, &wsci, nullptr, &surface) != VK_SUCCESS) {
                if (err) *err = "vkCreateWin32SurfaceKHR failed";
                return false;
            }
        } else if (glfwCreateWindowSurface(instance, window, nullptr, &surface) != VK_SUCCESS) {
            if (err) *err = "glfwCreateWindowSurface failed";
            return false;
        }
    }

    // 2. Select GPU0 strictly by NVIDIA proprietary driverID (exclude Mesa Dozen GPU1)
    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());

    for (auto pd : gpus) {
        VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
        vkGetPhysicalDeviceProperties2(pd, &p2);
        if (p2.properties.vendorID == 0x10DE && dp.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
            physicalDevice = pd;
            caps.gpuName = p2.properties.deviceName;
            caps.apiVersion = p2.properties.apiVersion;
            break;
        }
    }
    if (!physicalDevice) {
        if (err) *err = "Failed to find NVIDIA proprietary Vulkan GPU0";
        return false;
    }

    // 3. Query supported features & properties
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloatFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceRayTracingMotionBlurFeaturesNV motionBlurFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MOTION_BLUR_FEATURES_NV, &atomicFloatFeat};
    VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rtMaint1Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR, &motionBlurFeat};
    VkPhysicalDevicePresentMeteringFeaturesNV presentMeterFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_METERING_FEATURES_NV, &rtMaint1Feat};
    VkPhysicalDevicePresentWait2FeaturesKHR presentWait2Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR, &presentMeterFeat};
    VkPhysicalDevicePresentId2FeaturesKHR presentId2Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, &presentWait2Feat};
    VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR vidEncQMapFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUANTIZATION_MAP_FEATURES_KHR, &presentId2Feat};
    VkPhysicalDeviceVideoMaintenance1FeaturesKHR vidMaintFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR, &vidEncQMapFeat};
    VkPhysicalDeviceVideoEncodeAV1FeaturesKHR av1EncFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR, &vidMaintFeat};
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT repCompFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT, &av1EncFeat};
    VkPhysicalDevicePresentIdFeaturesKHR presentIdFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR, &repCompFeat};
    VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR uilFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR, &presentIdFeat};
    VkPhysicalDeviceOpticalFlowFeaturesNV ofFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV, &uilFeat};
    VkPhysicalDeviceCooperativeVectorFeaturesNV coopVecFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV, &ofFeat};
    VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV lssFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV, &coopVecFeat};
    VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clasFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV, &lssFeat};
    VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV ptlasFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV, &clasFeat};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV serNvFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV, &ptlasFeat};
    VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, &serNvFeat};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, &rqFeat};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rtFeat};
    VkPhysicalDeviceVulkan11Features v11Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &asFeat};
    VkPhysicalDeviceVulkan12Features v12Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v11Feat};
    VkPhysicalDeviceVulkan13Features v13Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &v12Feat};
    VkPhysicalDeviceVulkan14Features v14Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, &v13Feat};
    const bool hasApi14 = (caps.apiVersion >= VK_API_VERSION_1_4);
    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, hasApi14 ? static_cast<void*>(&v14Feat) : static_cast<void*>(&v13Feat)};
    vkGetPhysicalDeviceFeatures2(physicalDevice, &feat2);

    caps.hasLss = (lssFeat.linearSweptSpheres == VK_TRUE);
    caps.hasSpheres = (lssFeat.spheres == VK_TRUE);
    caps.hasClas = (clasFeat.clusterAccelerationStructure == VK_TRUE);
    caps.hasPtlas = (ptlasFeat.partitionedAccelerationStructure == VK_TRUE);
    caps.hasCoopVec = (coopVecFeat.cooperativeVector == VK_TRUE);
    caps.hasCoopVecTraining = (coopVecFeat.cooperativeVectorTraining == VK_TRUE);
    caps.hasSerNv = (serNvFeat.rayTracingInvocationReorder == VK_TRUE);
    caps.hasUnifiedImageLayouts = (uilFeat.unifiedImageLayouts == VK_TRUE);
    caps.hasOpticalFlow = (ofFeat.opticalFlow == VK_TRUE);

    caps.rtProps = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    caps.coopVecProps = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV, &caps.rtProps};
    caps.clasProps = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV, &caps.coopVecProps};
    caps.ptlasProps = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_PROPERTIES_NV, &caps.clasProps};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &caps.ptlasProps};
    vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

    if (caps.hasCoopVec && vkGetPhysicalDeviceCooperativeVectorPropertiesNV) {
        uint32_t cvCount = 0;
        vkGetPhysicalDeviceCooperativeVectorPropertiesNV(physicalDevice, &cvCount, nullptr);
        std::vector<VkCooperativeVectorPropertiesNV> cvProps(
            cvCount, VkCooperativeVectorPropertiesNV{VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV});
        if (cvCount > 0) {
            vkGetPhysicalDeviceCooperativeVectorPropertiesNV(physicalDevice, &cvCount, cvProps.data());
        }
        for (const auto& p : cvProps) {
            if (p.inputType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                p.inputInterpretation == VK_COMPONENT_TYPE_FLOAT_E4M3_NV &&
                p.matrixInterpretation == VK_COMPONENT_TYPE_FLOAT_E4M3_NV &&
                p.biasInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                p.resultType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
                caps.hasCoopVecFp8 = true;
                break;
            }
        }
    }

    // Check supported device extensions
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> devExtProps(extCount);
    vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, devExtProps.data());
    auto hasDevExt = [&](const char* name) {
        for (const auto& ep : devExtProps) {
            if (std::strcmp(ep.extensionName, name) == 0) return true;
        }
        return false;
    };

    std::vector<const char*> devExts = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
    };
    auto tryAddExt = [&](const char* name) {
        if (!hasDevExt(name)) return false;
        if (std::find_if(devExts.begin(), devExts.end(), [&](const char* e) {
                return std::strcmp(e, name) == 0;
            }) == devExts.end()) {
            devExts.push_back(name);
        }
        return true;
    };
    const bool enPresentId = tryAddExt(VK_KHR_PRESENT_ID_EXTENSION_NAME);
    const bool enRepComp = tryAddExt(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
    const bool enUil = caps.hasUnifiedImageLayouts && tryAddExt(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
    caps.hasUnifiedImageLayouts = enUil;
    tryAddExt(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    const bool enLss = (caps.hasLss || caps.hasSpheres) && tryAddExt(VK_NV_RAY_TRACING_LINEAR_SWEPT_SPHERES_EXTENSION_NAME);
    const bool enClas = caps.hasClas && tryAddExt(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    const bool enPtlas = caps.hasPtlas && tryAddExt(VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    const bool enSerNv = caps.hasSerNv && tryAddExt(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    const bool enCoopVec = caps.hasCoopVec && tryAddExt(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
    const bool enMotionBlur = (motionBlurFeat.rayTracingMotionBlur == VK_TRUE) && tryAddExt(VK_NV_RAY_TRACING_MOTION_BLUR_EXTENSION_NAME);
    caps.hasMotionBlur = enMotionBlur;
    const bool enRtMaint1 = (rtMaint1Feat.rayTracingMaintenance1 == VK_TRUE) && tryAddExt(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
    caps.hasRtMaint1 = enRtMaint1;
    caps.hasTraceRaysIndirect2 = enRtMaint1 && (rtMaint1Feat.rayTracingPipelineTraceRaysIndirect2 == VK_TRUE);
    const bool enAtomicFloat = (atomicFloatFeat.shaderBufferFloat32AtomicAdd == VK_TRUE || atomicFloatFeat.shaderImageFloat32AtomicAdd == VK_TRUE)
        && tryAddExt(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    caps.hasShaderAtomicFloat = enAtomicFloat &&
        (atomicFloatFeat.shaderBufferFloat32AtomicAdd == VK_TRUE) &&
        (atomicFloatFeat.shaderImageFloat32AtomicAdd == VK_TRUE);
    const bool enPresentWait2 = hasGetSurfaceCaps2_ &&
        (presentId2Feat.presentId2 == VK_TRUE) && (presentWait2Feat.presentWait2 == VK_TRUE)
        && hasDevExt(VK_KHR_PRESENT_ID_2_EXTENSION_NAME) && hasDevExt(VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME)
        && tryAddExt(VK_KHR_PRESENT_ID_2_EXTENSION_NAME) && tryAddExt(VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME);
    caps.hasPresentWait2 = enPresentWait2;
    const bool enPresentMeter = (presentMeterFeat.presentMetering == VK_TRUE) && tryAddExt(VK_NV_PRESENT_METERING_EXTENSION_NAME);
    caps.hasPresentMetering = enPresentMeter;

    tryAddExt(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    bool enAv1Enc = false;
    bool enVidMaint1 = false;
    bool enVidEncQMap = false;
    if (tryAddExt(VK_KHR_VIDEO_QUEUE_EXTENSION_NAME) &&
        tryAddExt(VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME) &&
        tryAddExt(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME)) {
        enAv1Enc = true;
        enVidMaint1 = tryAddExt(VK_KHR_VIDEO_MAINTENANCE_1_EXTENSION_NAME);
        caps.hasAv1Encode = (av1EncFeat.videoEncodeAV1 == VK_TRUE);
        if (caps.hasAv1Encode && enVidMaint1 && (vidEncQMapFeat.videoEncodeQuantizationMap == VK_TRUE)) {
            enVidEncQMap = tryAddExt(VK_KHR_VIDEO_ENCODE_QUANTIZATION_MAP_EXTENSION_NAME);
        }
        caps.hasAv1QuantMap = enVidEncQMap;
    }
    const bool enOf = caps.hasOpticalFlow && tryAddExt(VK_NV_OPTICAL_FLOW_EXTENSION_NAME);
    caps.hasLowLatency2 = tryAddExt(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
    caps.hasHdrMetadata = tryAddExt(VK_EXT_HDR_METADATA_EXTENSION_NAME);

    if (streamlineActive_) {
        sl::Feature slReqs[] = {sl::kFeatureDLSS, sl::kFeatureDLSS_RR, sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeatureDeepDVC};
        for (sl::Feature feat : slReqs) {
            sl::FeatureRequirements req{};
            if (slGetFeatureRequirements(feat, req) == sl::Result::eOk) {
                for (uint32_t ei = 0; ei < req.vkNumDeviceExtensions; ++ei) {
                    const char* extName = req.vkDeviceExtensions[ei];
                    if (!extName) continue;
                    // Vulkan 1.2 core bufferDeviceAddress conflicts with VK_EXT_buffer_device_address (VUID-04748)
                    if (std::strcmp(extName, VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) == 0 ||
                        std::strcmp(extName, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) == 0) {
                        continue;
                    }
                    if (std::find_if(devExts.begin(), devExts.end(), [&](const char* e) {
                            return std::strcmp(e, extName) == 0;
                        }) == devExts.end()) {
                        tryAddExt(extName);
                    }
                }
            }
        }
    }

    // 4. Discover Queue Families (Graphics, Transfer, Compute, VideoEncode, OpticalFlow)
    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qfCount, qfs.data());

    graphicsFamily = UINT32_MAX;
    for (uint32_t i = 0; i < qfCount; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            if (surface != VK_NULL_HANDLE) {
                VkBool32 surfSupported = VK_FALSE;
                if (vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, i, surface, &surfSupported) != VK_SUCCESS || !surfSupported) {
                    continue;
                }
            }
            graphicsFamily = i;
            break;
        }
    }
    if (graphicsFamily == UINT32_MAX) {
        if (err) *err = "No Vulkan graphics+compute queue family supporting surface presentation found";
        return false;
    }
    for (uint32_t i = 0; i < qfCount; ++i) {
        const auto fl = qfs[i].queueFlags;
        if (i != graphicsFamily &&
            transferFamily == UINT32_MAX &&
            (fl & VK_QUEUE_TRANSFER_BIT) &&
            !(fl & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR | VK_QUEUE_OPTICAL_FLOW_BIT_NV))) {
            transferFamily = i;
        } else if (i != graphicsFamily &&
                   computeFamily == UINT32_MAX &&
                   (fl & VK_QUEUE_COMPUTE_BIT) &&
                   !(fl & VK_QUEUE_GRAPHICS_BIT)) {
            computeFamily = i;
        } else if (videoEncodeFamily == UINT32_MAX && (fl & VK_QUEUE_VIDEO_ENCODE_BIT_KHR)) {
            videoEncodeFamily = i;
        } else if (opticalFlowFamily == UINT32_MAX && (fl & VK_QUEUE_OPTICAL_FLOW_BIT_NV)) {
            opticalFlowFamily = i;
        }
    }

    float qprio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qcis;
    auto pushQueue = [&](uint32_t fam) {
        if (fam == UINT32_MAX) return;
        for (const auto& q : qcis) {
            if (q.queueFamilyIndex == fam) return;
        }
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = fam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &qprio;
        qcis.push_back(qci);
    };
    pushQueue(graphicsFamily);
    pushQueue(transferFamily);
    pushQueue(computeFamily);
    pushQueue(videoEncodeFamily);
    // Note: when Streamline interposer is active (DLSS-G), sl.interposer appends the exclusive optical-flow queue itself.
    if (!streamlineActive_) {
        pushQueue(opticalFlowFamily);
    }

    // Disable unsupported optional features explicitly & chain ONLY enabled extensions
    asFeat.accelerationStructureIndirectBuild = VK_FALSE;
    asFeat.accelerationStructureHostCommands = VK_FALSE;
    v11Feat.storageBuffer16BitAccess = v11Feat.storageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
    v11Feat.uniformAndStorageBuffer16BitAccess = v11Feat.uniformAndStorageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
    v11Feat.shaderDrawParameters = v11Feat.shaderDrawParameters ? VK_TRUE : VK_FALSE;
    v12Feat.bufferDeviceAddress = VK_TRUE;
    v13Feat.synchronization2 = VK_TRUE;
    v13Feat.dynamicRendering = VK_TRUE;
    if (hasApi14) {
        v14Feat.pushDescriptor = v14Feat.pushDescriptor ? VK_TRUE : VK_FALSE;
    }

    void* devNext = nullptr;
    auto chainFeat = [&](void* s) {
        auto* hdr = reinterpret_cast<VkBaseOutStructure*>(s);
        hdr->pNext = reinterpret_cast<VkBaseOutStructure*>(devNext);
        devNext = s;
    };
    if (enVidEncQMap) chainFeat(&vidEncQMapFeat);
    if (enVidMaint1) chainFeat(&vidMaintFeat);
    if (enAv1Enc) chainFeat(&av1EncFeat);
    if (enOf) chainFeat(&ofFeat);
    if (enPresentMeter) chainFeat(&presentMeterFeat);
    if (enPresentWait2) {
        chainFeat(&presentWait2Feat);
        chainFeat(&presentId2Feat);
    }
    if (enAtomicFloat) chainFeat(&atomicFloatFeat);
    if (enMotionBlur) chainFeat(&motionBlurFeat);
    if (enRtMaint1) chainFeat(&rtMaint1Feat);
    if (enCoopVec) chainFeat(&coopVecFeat);
    if (enLss) chainFeat(&lssFeat);
    if (enClas) chainFeat(&clasFeat);
    if (enPtlas) chainFeat(&ptlasFeat);
    if (enSerNv) chainFeat(&serNvFeat);
    if (enRepComp) chainFeat(&repCompFeat);
    if (enPresentId) chainFeat(&presentIdFeat);
    if (enUil) chainFeat(&uilFeat);
    chainFeat(&rqFeat);
    chainFeat(&rtFeat);
    chainFeat(&asFeat);
    chainFeat(&v11Feat);
    chainFeat(&v12Feat);
    chainFeat(&v13Feat);
    if (hasApi14) chainFeat(&v14Feat);
    feat2.pNext = devNext;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feat2};
    dci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
    dci.pQueueCreateInfos = qcis.data();
    dci.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
    dci.ppEnabledExtensionNames = devExts.data();

    if (vkCreateDevice(physicalDevice, &dci, nullptr, &device) != VK_SUCCESS) {
        if (err) *err = "vkCreateDevice failed";
        return false;
    }
    volkLoadDevice(device);

    vkGetDeviceQueue(device, graphicsFamily, 0, &graphicsQueue);
    transferQueue = (transferFamily != UINT32_MAX) ? [&]() { VkQueue q = VK_NULL_HANDLE; vkGetDeviceQueue(device, transferFamily, 0, &q); return q; }() : graphicsQueue;
    computeQueue = (computeFamily != UINT32_MAX) ? [&]() { VkQueue q = VK_NULL_HANDLE; vkGetDeviceQueue(device, computeFamily, 0, &q); return q; }() : graphicsQueue;
    if (videoEncodeFamily != UINT32_MAX) vkGetDeviceQueue(device, videoEncodeFamily, 0, &videoEncodeQueue);

    // Probe AV1 10-bit quantization delta map properties when enabled
    if (caps.hasAv1QuantMap && vkGetPhysicalDeviceVideoCapabilitiesKHR && vkGetPhysicalDeviceVideoFormatPropertiesKHR) {
        VkVideoEncodeAV1ProfileInfoKHR av1Prof{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR};
        av1Prof.stdProfile = STD_VIDEO_AV1_PROFILE_MAIN;
        VkVideoEncodeUsageInfoKHR usageInfo{VK_STRUCTURE_TYPE_VIDEO_ENCODE_USAGE_INFO_KHR, &av1Prof};
        usageInfo.videoUsageHints = VK_VIDEO_ENCODE_USAGE_RECORDING_BIT_KHR;
        usageInfo.videoContentHints = VK_VIDEO_ENCODE_CONTENT_RENDERED_BIT_KHR;
        usageInfo.tuningMode = VK_VIDEO_ENCODE_TUNING_MODE_HIGH_QUALITY_KHR;
        VkVideoProfileInfoKHR prof{VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, &usageInfo};
        prof.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
        prof.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR;
        prof.lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
        prof.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;

        VkVideoEncodeAV1QuantizationMapCapabilitiesKHR av1QMapCaps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUANTIZATION_MAP_CAPABILITIES_KHR};
        VkVideoEncodeQuantizationMapCapabilitiesKHR qMapCaps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_CAPABILITIES_KHR, &av1QMapCaps};
        VkVideoEncodeAV1CapabilitiesKHR av1Caps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR, &qMapCaps};
        VkVideoEncodeCapabilitiesKHR encCaps{VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR, &av1Caps};
        VkVideoCapabilitiesKHR vidCaps{VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, &encCaps};
        if (vkGetPhysicalDeviceVideoCapabilitiesKHR(physicalDevice, &prof, &vidCaps) == VK_SUCCESS &&
            av1QMapCaps.minQIndexDelta < av1QMapCaps.maxQIndexDelta) {
            VkVideoProfileListInfoKHR profList{VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR};
            profList.profileCount = 1;
            profList.pProfiles = &prof;
            VkPhysicalDeviceVideoFormatInfoKHR vfi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, &profList};
            vfi.imageUsage = VK_IMAGE_USAGE_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR;
            uint32_t fmtCnt = 0;
            vkGetPhysicalDeviceVideoFormatPropertiesKHR(physicalDevice, &vfi, &fmtCnt, nullptr);
            if (fmtCnt > 0) {
                std::vector<VkVideoFormatPropertiesKHR> vfmts(fmtCnt, VkVideoFormatPropertiesKHR{VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
                std::vector<VkVideoFormatQuantizationMapPropertiesKHR> qprops(fmtCnt, VkVideoFormatQuantizationMapPropertiesKHR{VK_STRUCTURE_TYPE_VIDEO_FORMAT_QUANTIZATION_MAP_PROPERTIES_KHR});
                std::vector<VkVideoFormatAV1QuantizationMapPropertiesKHR> av1qprops(fmtCnt, VkVideoFormatAV1QuantizationMapPropertiesKHR{VK_STRUCTURE_TYPE_VIDEO_FORMAT_AV1_QUANTIZATION_MAP_PROPERTIES_KHR});
                for (uint32_t fi = 0; fi < fmtCnt; ++fi) {
                    qprops[fi].pNext = &av1qprops[fi];
                    vfmts[fi].pNext = &qprops[fi];
                }
                vkGetPhysicalDeviceVideoFormatPropertiesKHR(physicalDevice, &vfi, &fmtCnt, vfmts.data());
                for (uint32_t fi = 0; fi < fmtCnt; ++fi) {
                    if (vfmts[fi].format == VK_FORMAT_R8_SINT && qprops[fi].quantizationMapTexelSize.width > 0 && qprops[fi].quantizationMapTexelSize.height > 0) {
                        caps.av1QuantMapMinDelta = av1QMapCaps.minQIndexDelta;
                        caps.av1QuantMapMaxDelta = av1QMapCaps.maxQIndexDelta;
                        caps.av1QuantMapTexelW = qprops[fi].quantizationMapTexelSize.width;
                        caps.av1QuantMapTexelH = qprops[fi].quantizationMapTexelSize.height;
                        break;
                    }
                }
            }
        }
        if (caps.av1QuantMapTexelW == 0 || caps.av1QuantMapTexelH == 0) {
            caps.hasAv1QuantMap = false;
        }
    }

    // Check Streamline feature readiness
    if (streamlineActive_) {
        bool b = false;
        caps.dlssLoaded = (slIsFeatureLoaded(sl::kFeatureDLSS, b) == sl::Result::eOk && b);
        b = false;
        caps.dlssRrLoaded = (slIsFeatureLoaded(sl::kFeatureDLSS_RR, b) == sl::Result::eOk && b);
        b = false;
        caps.dlssGSupported = (slIsFeatureLoaded(sl::kFeatureDLSS_G, b) == sl::Result::eOk && b);
        caps.dlssGLoaded = caps.dlssGSupported;
        b = false;
        caps.reflexLoaded = (slIsFeatureLoaded(sl::kFeatureReflex, b) == sl::Result::eOk && b);
        b = false;
        caps.deepDvcLoaded = (slIsFeatureLoaded(sl::kFeatureDeepDVC, b) == sl::Result::eOk && b);

        if (caps.dlssGSupported) {
            sl::DLSSGState gs{};
            if (slDLSSGGetState(sl::ViewportHandle(0), gs, nullptr) == sl::Result::eOk && gs.numFramesToGenerateMax > 0) {
                caps.dlssGMaxFramesToGen = gs.numFramesToGenerateMax;
            }
            if (desc.headless || !desc.startWithDlssG) {
                slSetFeatureLoaded(sl::kFeatureDLSS_G, false);
                caps.dlssGLoaded = false;
            }
        }
    }

    // 5. Query explicit heap0 / heap1 memory types and initialize VMA
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        auto f = mp.memoryTypes[i].propertyFlags;
        if (caps.memTypeDeviceLocal == UINT32_MAX && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            caps.memTypeDeviceLocal = i;
        }
        if (caps.memTypeHostUpload == UINT32_MAX && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
            caps.memTypeHostUpload = i;
        }
        if (caps.memTypeHostCached == UINT32_MAX && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
            caps.memTypeHostCached = i;
        }
    }

    VmaVulkanFunctions vmaFns{};
    vmaFns.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vmaFns.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo aci{};
    aci.physicalDevice = physicalDevice;
    aci.device = device;
    aci.instance = instance;
    aci.vulkanApiVersion = VK_API_VERSION_1_4;
    aci.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (hasDevExt(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME)) {
        aci.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT;
    }
    aci.pVulkanFunctions = &vmaFns;

    if (vmaCreateAllocator(&aci, &allocator) != VK_SUCCESS) {
        if (err) *err = "vmaCreateAllocator failed";
        return false;
    }

    // 6. Immediate command pool & fence for synchronous uploads/AS builds
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = graphicsFamily;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(device, &cpci, nullptr, &immediatePool);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = immediatePool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vkAllocateCommandBuffers(device, &cbai, &immediateCmd);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(device, &fci, nullptr, &immediateFence);

    if (!desc.headless) {
        displayHdr_ = queryDisplayHdrInfo();
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW > 0 && fbH > 0) {
            if (!createOrRecreateSwapchain(static_cast<uint32_t>(fbW), static_cast<uint32_t>(fbH), desc.preferHdr, desc.preferHdr10Pq)) {
                if (err) *err = "createOrRecreateSwapchain failed";
                return false;
            }
        }
    }

    initialized_ = true;
    return true;
}

void VkContext::shutdown() {
    if (!initialized_ && !device && !instance && !window && !streamlineActive_ && !glfwInitialized_) return;
    if (device) vkDeviceWaitIdle(device);

    if (osHdrModified_) {
        restoreInitialWindowsHdr();
    }

    destroySwapchain();

    if (immediateFence && device) { vkDestroyFence(device, immediateFence, nullptr); immediateFence = VK_NULL_HANDLE; }
    if (immediatePool && device) { vkDestroyCommandPool(device, immediatePool, nullptr); immediatePool = VK_NULL_HANDLE; }
    if (allocator) { vmaDestroyAllocator(allocator); allocator = VK_NULL_HANDLE; }
    if (streamlineActive_) { slShutdown(); streamlineActive_ = false; }
    if (slInterposerModOwned_) {
        FreeLibrary(static_cast<HMODULE>(slInterposerModOwned_));
        slInterposerModOwned_ = nullptr;
    }
    if (device) { vkDestroyDevice(device, nullptr); device = VK_NULL_HANDLE; }
    if (surface && instance) { vkDestroySurfaceKHR(instance, surface, nullptr); surface = VK_NULL_HANDLE; }
    if (debugMessenger_ && instance && vkDestroyDebugUtilsMessengerEXT) {
        vkDestroyDebugUtilsMessengerEXT(instance, debugMessenger_, nullptr);
        debugMessenger_ = VK_NULL_HANDLE;
    }
    if (instance) { vkDestroyInstance(instance, nullptr); instance = VK_NULL_HANDLE; }
    if (window) { glfwDestroyWindow(window); window = nullptr; }
    if (glfwInitialized_) { glfwTerminate(); glfwInitialized_ = false; }
    initialized_ = false;
}

bool VkContext::createOrRecreateSwapchain(uint32_t width, uint32_t height, bool preferHdr, bool preferHdr10Pq) {
    if (!surface || width == 0 || height == 0) return false;
    vkDeviceWaitIdle(device);

    VkSurfaceCapabilitiesKHR surfCaps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, &surfCaps) != VK_SUCCESS) {
        return false;
    }

    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &fmtCount, nullptr);
    if (fmtCount == 0) return false;
    std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &fmtCount, fmts.data());

    // Build candidate surface formats in strict preference order:
    // - HDR on + !preferHdr10Pq: scRGB 16F -> HDR10 PQ 10-bit -> SDR 8-bit UNORM
    // - HDR on + preferHdr10Pq:  HDR10 PQ 10-bit -> scRGB 16F -> SDR 8-bit UNORM
    // - HDR off (preferHdr=false): strictly SDR B8G8R8A8_UNORM / R8G8B8A8_UNORM first!
    std::vector<VkSurfaceFormatKHR> candidates;
    auto pushUniqueFmt = [&](VkSurfaceFormatKHR f) {
        for (const auto& c : candidates) {
            if (c.format == f.format && c.colorSpace == f.colorSpace) return;
        }
        candidates.push_back(f);
    };
    auto pushMatching = [&](VkFormat fmt, VkColorSpaceKHR cs) {
        for (const auto& f : fmts) {
            if (f.format == fmt && f.colorSpace == cs) {
                pushUniqueFmt(f);
            }
        }
    };
    if (preferHdr) {
        if (preferHdr10Pq) {
            pushMatching(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT);
            pushMatching(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT);
        } else {
            pushMatching(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT);
            pushMatching(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT);
        }
    }
    pushMatching(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    pushMatching(VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    for (const auto& f : fmts) {
        if (f.format != VK_FORMAT_UNDEFINED) pushUniqueFmt(f);
    }
    if (candidates.empty()) return false;

    uint32_t pmCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &pmCount, nullptr);
    std::vector<VkPresentModeKHR> pms(pmCount);
    if (pmCount > 0) vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &pmCount, pms.data());
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    for (auto pm : pms) {
        if (pm == VK_PRESENT_MODE_MAILBOX_KHR) { presentMode = pm; break; }
    }

    VkExtent2D extent = surfCaps.currentExtent;
    if (extent.width == UINT32_MAX || extent.width == 0 || extent.height == 0) {
        extent.width = std::clamp(width, surfCaps.minImageExtent.width, surfCaps.maxImageExtent.width);
        extent.height = std::clamp(height, surfCaps.minImageExtent.height, surfCaps.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) return false;

    uint32_t imgCount = std::max(3u, surfCaps.minImageCount);
    if (surfCaps.maxImageCount > 0) imgCount = std::min(imgCount, surfCaps.maxImageCount);

    VkCompositeAlphaFlagBitsKHR compAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if ((surfCaps.supportedCompositeAlpha & compAlpha) == 0) {
        VkCompositeAlphaFlagBitsKHR choices[] = {
            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        };
        for (auto c : choices) {
            if (surfCaps.supportedCompositeAlpha & c) { compAlpha = c; break; }
        }
    }

    VkImageUsageFlags desiredUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (surfCaps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) {
        desiredUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    desiredUsage &= surfCaps.supportedUsageFlags;

    VkSwapchainKHR oldSwp = swapchain;
    bool oldSwpRetired = false;
    VkSurfaceFormatKHR chosen{};
    VkSwapchainKHR newSwp = VK_NULL_HANDLE;
    VkResult lastRes = VK_ERROR_INITIALIZATION_FAILED;
    bool pw2Used = false;

    bool surfaceSupportsPw2 = false;
    if (caps.hasPresentWait2 && !caps.dlssGLoaded && hasGetSurfaceCaps2_ && vkGetPhysicalDeviceSurfaceCapabilities2KHR) {
        VkSurfaceCapabilitiesPresentWait2KHR pw2Caps{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR};
        VkSurfaceCapabilitiesPresentId2KHR pid2Caps{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR, &pw2Caps};
        VkSurfaceCapabilities2KHR surfCaps2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, &pid2Caps};
        VkPhysicalDeviceSurfaceInfo2KHR surfInfo2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
        surfInfo2.surface = surface;
        if (vkGetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, &surfInfo2, &surfCaps2) == VK_SUCCESS) {
            surfaceSupportsPw2 = (pid2Caps.presentId2Supported == VK_TRUE) && (pw2Caps.presentWait2Supported == VK_TRUE);
        }
    }
    const VkSwapchainCreateFlagsKHR wantPw2Flags =
        surfaceSupportsPw2
        ? (VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR | VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR)
        : 0;

    for (const auto& cand : candidates) {
        VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        sci.flags = wantPw2Flags;
        sci.surface = surface;
        sci.minImageCount = imgCount;
        sci.imageFormat = cand.format;
        sci.imageColorSpace = cand.colorSpace;
        sci.imageExtent = extent;
        sci.imageArrayLayers = 1;
        sci.imageUsage = desiredUsage;
        sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sci.preTransform = surfCaps.currentTransform;
        sci.compositeAlpha = compAlpha;
        sci.presentMode = presentMode;
        sci.clipped = VK_TRUE;
        sci.oldSwapchain = oldSwpRetired ? VK_NULL_HANDLE : oldSwp;

        lastRes = vkCreateSwapchainKHR(device, &sci, nullptr, &newSwp);
        if (oldSwp != VK_NULL_HANDLE) oldSwpRetired = true;
        if (lastRes == VK_SUCCESS && newSwp != VK_NULL_HANDLE) {
            chosen = cand;
            pw2Used = (wantPw2Flags != 0);
            break;
        }
        if (wantPw2Flags != 0) {
            sci.flags = 0;
            sci.oldSwapchain = VK_NULL_HANDLE;
            lastRes = vkCreateSwapchainKHR(device, &sci, nullptr, &newSwp);
            if (lastRes == VK_SUCCESS && newSwp != VK_NULL_HANDLE) {
                chosen = cand;
                pw2Used = false;
                break;
            }
        }
        std::fprintf(stderr, "vkCreateSwapchainKHR candidate fmt=%d cs=%d failed (VkResult=%d), trying fallback\n",
            int(cand.format), int(cand.colorSpace), int(lastRes));
        newSwp = VK_NULL_HANDLE;
    }
    if (lastRes != VK_SUCCESS || newSwp == VK_NULL_HANDLE) {
        if (oldSwp && oldSwpRetired) {
            for (auto iv : swapchainViews) vkDestroyImageView(device, iv, nullptr);
            swapchainViews.clear();
            swapchainImages.clear();
            vkDestroySwapchainKHR(device, oldSwp, nullptr);
            swapchain = VK_NULL_HANDLE;
            swapchainPresentWait2Active = false;
        }
        return false;
    }
    swapchainPresentWait2Active = pw2Used;

    if (oldSwp) {
        for (auto iv : swapchainViews) vkDestroyImageView(device, iv, nullptr);
        swapchainViews.clear();
        vkDestroySwapchainKHR(device, oldSwp, nullptr);
    }
    swapchain = newSwp;
    swapchainFormat = chosen.format;
    swapchainColorSpace = chosen.colorSpace;
    swapchainExtent = extent;

    uint32_t actualCount = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &actualCount, nullptr);
    swapchainImages.resize(actualCount);
    vkGetSwapchainImagesKHR(device, swapchain, &actualCount, swapchainImages.data());

    swapchainViews.resize(actualCount);
    for (uint32_t i = 0; i < actualCount; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = swapchainImages[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = swapchainFormat;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &ivci, nullptr, &swapchainViews[i]);
    }
    return true;
}

void VkContext::destroySwapchain() {
    for (auto iv : swapchainViews) vkDestroyImageView(device, iv, nullptr);
    swapchainViews.clear();
    swapchainImages.clear();
    swapchainPresentWait2Active = false;
    if (swapchain && device) {
        vkDestroySwapchainKHR(device, swapchain, nullptr);
        swapchain = VK_NULL_HANDLE;
    }
}

bool VkContext::setDlssGFeatureLoaded(bool enable) {
    if (!streamlineActive_ || !caps.dlssGSupported) return false;
    if (caps.dlssGLoaded == enable && swapchain != VK_NULL_HANDLE) return true;
    if (device) vkDeviceWaitIdle(device);
    destroySwapchain();
    if (slSetFeatureLoaded(sl::kFeatureDLSS_G, enable) == sl::Result::eOk) {
        bool b = false;
        slIsFeatureLoaded(sl::kFeatureDLSS_G, b);
        caps.dlssGLoaded = b;
        return true;
    }
    return false;
}

void VkContext::waitForPresent2(uint64_t presentId, uint64_t timeoutNs) const {
    if (!swapchainPresentWait2Active || !swapchain || !vkWaitForPresent2KHR || presentId == 0) return;
    VkPresentWait2InfoKHR info{VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR};
    info.presentId = presentId;
    info.timeout = timeoutNs;
    vkWaitForPresent2KHR(device, swapchain, &info);
}

bool VkContext::setFullscreen(bool enable) {
    if (!window) return false;
    if (enable == fullscreen_) return true;
    if (device) vkDeviceWaitIdle(device);

    if (enable) {
        if (!glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {
            int wx = windowedX_, wy = windowedY_, ww = windowedW_, wh = windowedH_;
            glfwGetWindowPos(window, &wx, &wy);
            glfwGetWindowSize(window, &ww, &wh);
            if (ww >= 320 && wh >= 240 && wx > -16000 && wy > -16000) {
                windowedX_ = wx;
                windowedY_ = wy;
                windowedW_ = ww;
                windowedH_ = wh;
            }
        }
        GLFWmonitor* mon = findBestMonitorForWindow(window);
        const GLFWvidmode* vm = mon ? glfwGetVideoMode(mon) : nullptr;
        if (!mon || !vm) return false;
        glfwSetWindowMonitor(window, mon, 0, 0, vm->width, vm->height, vm->refreshRate);
        fullscreen_ = true;
    } else {
        int restoreW = std::max(320, windowedW_);
        int restoreH = std::max(240, windowedH_);
        int restoreX = (windowedX_ > -16000) ? windowedX_ : 100;
        int restoreY = (windowedY_ > -16000) ? windowedY_ : 100;
        glfwSetWindowMonitor(window, nullptr, restoreX, restoreY, restoreW, restoreH, GLFW_DONT_CARE);
        fullscreen_ = false;
    }
    return true;
}

namespace {

#if defined(NTDDI_WIN11_GA) && (NTDDI_VERSION >= NTDDI_WIN11_GA)
using RnlAdvColorInfo2 = DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2;
using RnlSetHdrState = DISPLAYCONFIG_SET_HDR_STATE;
#else
struct RnlAdvColorInfo2 {
    DISPLAYCONFIG_DEVICE_INFO_HEADER header;
    union {
        struct {
            UINT32 advancedColorSupported : 1;
            UINT32 advancedColorActive : 1;
            UINT32 reserved1 : 1;
            UINT32 advancedColorLimitedByPolicy : 1;
            UINT32 highDynamicRangeSupported : 1;
            UINT32 highDynamicRangeUserEnabled : 1;
            UINT32 wideColorSupported : 1;
            UINT32 wideColorUserEnabled : 1;
            UINT32 reserved : 24;
        };
        UINT32 value;
    };
    DISPLAYCONFIG_COLOR_ENCODING colorEncoding;
    UINT32 bitsPerColorChannel;
    UINT32 activeColorMode;
};
struct RnlSetHdrState {
    DISPLAYCONFIG_DEVICE_INFO_HEADER header;
    union {
        struct {
            UINT32 enableHdr : 1;
            UINT32 reserved : 31;
        };
        UINT32 value;
    };
};
#endif

bool findMonitorDisplayConfigTarget(HMONITOR hmon, const WCHAR* gdiDeviceName, LUID& outAdapterId, UINT32& outTargetId) {
    std::vector<DISPLAYCONFIG_PATH_INFO> paths;
    std::vector<DISPLAYCONFIG_MODE_INFO> modes;
    UINT32 numPaths = 0, numModes = 0;
    LONG qres = ERROR_INSUFFICIENT_BUFFER;
    for (int attempt = 0; attempt < 4 && qres == ERROR_INSUFFICIENT_BUFFER; ++attempt) {
        if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &numPaths, &numModes) != ERROR_SUCCESS || numPaths == 0) {
            return false;
        }
        paths.resize(numPaths);
        modes.resize(numModes);
        qres = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &numPaths, paths.data(), &numModes, modes.data(), nullptr);
    }
    if (qres != ERROR_SUCCESS) {
        return false;
    }
    for (UINT32 i = 0; i < numPaths; ++i) {
        const auto& path = paths[i];
        DISPLAYCONFIG_SOURCE_DEVICE_NAME srcName{};
        srcName.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        srcName.header.size = sizeof(srcName);
        srcName.header.adapterId = path.sourceInfo.adapterId;
        srcName.header.id = path.sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&srcName.header) == ERROR_SUCCESS) {
            if (_wcsicmp(srcName.viewGdiDeviceName, gdiDeviceName) == 0) {
                outAdapterId = path.targetInfo.adapterId;
                outTargetId = path.targetInfo.id;
                return true;
            }
        }
    }
    (void)hmon;
    return false;
}

bool setDisplayConfigHdrState(LUID adapterId, UINT32 targetId, bool enable) {
    RnlSetHdrState hdrState{};
    hdrState.header.type = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(16); // SET_HDR_STATE
    hdrState.header.size = sizeof(hdrState);
    hdrState.header.adapterId = adapterId;
    hdrState.header.id = targetId;
    hdrState.enableHdr = enable ? 1u : 0u;
    LONG res = DisplayConfigSetDeviceInfo(&hdrState.header);
    if (res == ERROR_SUCCESS) {
        return true;
    }
    // Only fall back to legacy SET_ADVANCED_COLOR_STATE on OS builds without SET_HDR_STATE (never toggle Win11 ACM)
    if (res == ERROR_NOT_SUPPORTED) {
        DISPLAYCONFIG_SET_ADVANCED_COLOR_STATE advState{};
        advState.header.type = DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE;
        advState.header.size = sizeof(advState);
        advState.header.adapterId = adapterId;
        advState.header.id = targetId;
        advState.enableAdvancedColor = enable ? 1u : 0u;
        return DisplayConfigSetDeviceInfo(&advState.header) == ERROR_SUCCESS;
    }
    return false;
}

} // namespace

DisplayHdrInfo VkContext::querySystemDisplayHdrInfo(void* hwndOpt) {
    DisplayHdrInfo info{};
    HWND hwnd = static_cast<HWND>(hwndOpt);
    HMONITOR hmon = hwnd ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
                         : MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!hmon || !GetMonitorInfoW(hmon, &mi)) {
        return info;
    }

    bool haveInfo2 = false;
    LUID adapterId{};
    UINT32 targetId = 0;
    if (findMonitorDisplayConfigTarget(hmon, mi.szDevice, adapterId, targetId)) {
        RnlAdvColorInfo2 info2{};
        info2.header.type = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(15); // GET_ADVANCED_COLOR_INFO_2
        info2.header.size = sizeof(info2);
        info2.header.adapterId = adapterId;
        info2.header.id = targetId;
        if (DisplayConfigGetDeviceInfo(&info2.header) == ERROR_SUCCESS) {
            haveInfo2 = true;
            info.osHdrSupported = (info2.highDynamicRangeSupported != 0) && (info2.advancedColorLimitedByPolicy == 0);
            info.osHdrEnabled = (info2.activeColorMode == 2u) ||
                                (info2.highDynamicRangeSupported != 0 && info2.highDynamicRangeUserEnabled != 0);
            info.osWcgEnabled = (info2.activeColorMode == 1u) || (info2.wideColorUserEnabled != 0);
        } else {
            DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO info1{};
            info1.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
            info1.header.size = sizeof(info1);
            info1.header.adapterId = adapterId;
            info1.header.id = targetId;
            if (DisplayConfigGetDeviceInfo(&info1.header) == ERROR_SUCCESS) {
                info.osWcgEnabled = (info1.wideColorEnforced != 0);
                info.osHdrSupported = (info1.advancedColorSupported != 0) && (info1.advancedColorForceDisabled == 0) && !info.osWcgEnabled;
                info.osHdrEnabled = (info1.advancedColorEnabled != 0) && !info.osWcgEnabled;
            }
        }

        DISPLAYCONFIG_SDR_WHITE_LEVEL whiteLvl{};
        whiteLvl.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
        whiteLvl.header.size = sizeof(whiteLvl);
        whiteLvl.header.adapterId = adapterId;
        whiteLvl.header.id = targetId;
        if (DisplayConfigGetDeviceInfo(&whiteLvl.header) == ERROR_SUCCESS && whiteLvl.SDRWhiteLevel >= 1000) {
            info.sdrWhiteNits = std::clamp((static_cast<float>(whiteLvl.SDRWhiteLevel) / 1000.0f) * 80.0f, 80.0f, 600.0f);
        }
    }

    IDXGIFactory1* factory = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
        IDXGIAdapter1* adapter = nullptr;
        for (UINT ai = 0; factory->EnumAdapters1(ai, &adapter) != DXGI_ERROR_NOT_FOUND; ++ai) {
            IDXGIOutput* out = nullptr;
            bool matched = false;
            for (UINT oi = 0; adapter->EnumOutputs(oi, &out) != DXGI_ERROR_NOT_FOUND; ++oi) {
                DXGI_OUTPUT_DESC od{};
                if (SUCCEEDED(out->GetDesc(&od)) && (od.Monitor == hmon || _wcsicmp(od.DeviceName, mi.szDevice) == 0)) {
                    IDXGIOutput6* out6 = nullptr;
                    if (SUCCEEDED(out->QueryInterface(__uuidof(IDXGIOutput6), reinterpret_cast<void**>(&out6))) && out6) {
                        DXGI_OUTPUT_DESC1 od1{};
                        if (SUCCEEDED(out6->GetDesc1(&od1))) {
                            if (od1.MinLuminance >= 0.0f && od1.MinLuminance < 10.0f) info.minLuminance = od1.MinLuminance;
                            if (od1.MaxLuminance > 50.0f) info.maxLuminance = od1.MaxLuminance;
                            if (od1.MaxFullFrameLuminance > 50.0f) info.maxFullFrameLuminance = od1.MaxFullFrameLuminance;
                            if (!haveInfo2 && od1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) {
                                info.osHdrEnabled = true;
                            }
                        }
                        out6->Release();
                    }
                    matched = true;
                    out->Release();
                    break;
                }
                out->Release();
            }
            adapter->Release();
            if (matched) break;
        }
        factory->Release();
    }
    return info;
}

DisplayHdrInfo VkContext::queryDisplayHdrInfo() const {
    void* hwnd = window ? static_cast<void*>(glfwGetWin32Window(window)) : nullptr;
    return querySystemDisplayHdrInfo(hwnd);
}

bool VkContext::setWindowsHdrEnabled(bool enable) {
    HWND hwnd = window ? glfwGetWin32Window(window) : nullptr;
    HMONITOR hmon = hwnd ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
                         : MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!hmon || !GetMonitorInfoW(hmon, &mi)) {
        return false;
    }

    DisplayHdrInfo before = queryDisplayHdrInfo();
    if (before.osHdrEnabled == enable) {
        displayHdr_ = before;
        return true;
    }
    if (enable && !before.osHdrSupported) {
        displayHdr_ = before;
        return false;
    }

    LUID adapterId{};
    UINT32 targetId = 0;
    if (!findMonitorDisplayConfigTarget(hmon, mi.szDevice, adapterId, targetId)) {
        return false;
    }

    bool ok = setDisplayConfigHdrState(adapterId, targetId, enable);
    if (ok) {
        if (!osHdrModified_) {
            initialOsHdrEnabled_ = before.osHdrEnabled;
            modifiedHdrAdapterLow_ = adapterId.LowPart;
            modifiedHdrAdapterHigh_ = adapterId.HighPart;
            modifiedHdrTargetId_ = targetId;
            osHdrModified_ = true;
        }
        for (int wait = 0; wait < 12; ++wait) {
            Sleep(50);
            displayHdr_ = queryDisplayHdrInfo();
            if (displayHdr_.osHdrEnabled == enable) break;
        }
    }
    return ok;
}

bool VkContext::restoreInitialWindowsHdr() {
    if (!osHdrModified_) return true;
    LUID adapterId{};
    adapterId.LowPart = modifiedHdrAdapterLow_;
    adapterId.HighPart = modifiedHdrAdapterHigh_;
    bool ok = setDisplayConfigHdrState(adapterId, modifiedHdrTargetId_, initialOsHdrEnabled_);
    osHdrModified_ = false;
    if (ok) {
        for (int wait = 0; wait < 12; ++wait) {
            Sleep(50);
            displayHdr_ = queryDisplayHdrInfo();
            if (displayHdr_.osHdrEnabled == initialOsHdrEnabled_) break;
        }
    }
    return ok;
}

void VkContext::applyHdrMetadata(float maxNits, float paperWhiteNits) {
    if (!caps.hasHdrMetadata || !vkSetHdrMetadataEXT || !swapchain || !hdrSwapchainActive()) {
        return;
    }
    VkHdrMetadataEXT meta{VK_STRUCTURE_TYPE_HDR_METADATA_EXT};
    if (swapchainColorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
        // Rec.2020 primaries
        meta.displayPrimaryRed = {0.708f, 0.292f};
        meta.displayPrimaryGreen = {0.170f, 0.797f};
        meta.displayPrimaryBlue = {0.131f, 0.046f};
    } else {
        // scRGB / sRGB / Rec.709 primaries
        meta.displayPrimaryRed = {0.640f, 0.330f};
        meta.displayPrimaryGreen = {0.300f, 0.600f};
        meta.displayPrimaryBlue = {0.150f, 0.060f};
    }
    meta.whitePoint = {0.3127f, 0.3290f};
    meta.maxLuminance = std::clamp(maxNits, 100.0f, 10000.0f);
    meta.minLuminance = std::clamp(displayHdr_.minLuminance, 0.0001f, 5.0f);
    meta.maxContentLightLevel = meta.maxLuminance;
    meta.maxFrameAverageLightLevel = std::min(meta.maxLuminance, std::max(paperWhiteNits, displayHdr_.maxFullFrameLuminance));
    vkSetHdrMetadataEXT(device, 1, &swapchain, &meta);
}

AllocatedBuffer VkContext::createBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VmaMemoryUsage memUsage,
    VmaAllocationCreateFlags flags,
    bool hostCached,
    VkDeviceSize minAlignment) const
{
    AllocatedBuffer out{};
    out.size = size;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = memUsage;
    aci.flags = flags;
    if (hostCached && caps.memTypeHostCached != UINT32_MAX) {
        aci.memoryTypeBits = (1u << caps.memTypeHostCached);
    }

    VkResult vr = VK_SUCCESS;
    if (minAlignment > 0) {
        vr = vmaCreateBufferWithAlignment(allocator, &bci, &aci, minAlignment, &out.buffer, &out.allocation, &out.allocInfo);
    } else {
        vr = vmaCreateBuffer(allocator, &bci, &aci, &out.buffer, &out.allocation, &out.allocInfo);
    }
    if (vr != VK_SUCCESS) return {};

    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = out.buffer;
        out.deviceAddress = vkGetBufferDeviceAddress(device, &bdai);
    }
    return out;
}

void VkContext::destroyBuffer(AllocatedBuffer& buf) const {
    if (buf.buffer && allocator) {
        vmaDestroyBuffer(allocator, buf.buffer, buf.allocation);
    }
    buf = {};
}

AllocatedImage VkContext::createImage(
    uint32_t width,
    uint32_t height,
    VkFormat format,
    VkImageUsageFlags usage,
    uint32_t mipLevels,
    VkImageAspectFlags aspect) const
{
    AllocatedImage out{};
    out.width = width;
    out.height = height;
    out.format = format;
    out.usage = usage;
    out.mipLevels = mipLevels;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = mipLevels;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(allocator, &ici, &aci, &out.image, &out.allocation, &out.allocInfo) != VK_SUCCESS) {
        return {};
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = out.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = format;
    ivci.subresourceRange = {aspect, 0, mipLevels, 0, 1};
    if (vkCreateImageView(device, &ivci, nullptr, &out.view) != VK_SUCCESS) {
        vmaDestroyImage(allocator, out.image, out.allocation);
        return {};
    }
    return out;
}

void VkContext::destroyImage(AllocatedImage& img) const {
    if (img.view && device) vkDestroyImageView(device, img.view, nullptr);
    if (img.image && allocator) vmaDestroyImage(allocator, img.image, img.allocation);
    img = {};
}

void VkContext::immediateSubmit(const std::function<void(VkCommandBuffer cmd)>& fn) const {
    vkResetFences(device, 1, &immediateFence);
    vkResetCommandBuffer(immediateCmd, 0);

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(immediateCmd, &cbbi);
    fn(immediateCmd);
    vkEndCommandBuffer(immediateCmd);

    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbsi.commandBuffer = immediateCmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    VkResult qr = vkQueueSubmit2(graphicsQueue, 1, &si, immediateFence);
    if (qr != VK_SUCCESS) {
        std::fprintf(stderr, "[VkContext] immediateSubmit vkQueueSubmit2 failed: %d\n", int(qr));
        return;
    }
    VkResult wr = vkWaitForFences(device, 1, &immediateFence, VK_TRUE, UINT64_MAX);
    if (wr != VK_SUCCESS) {
        std::fprintf(stderr, "[VkContext] immediateSubmit vkWaitForFences failed: %d (valErrors=%u)\n", int(wr), validationErrorCount);
    }
}

void VkContext::uploadBufferData(AllocatedBuffer& dst, const void* data, VkDeviceSize size) const {
    if (!dst.buffer || !data || size == 0) return;
    AllocatedBuffer stg = createBuffer(
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (!stg.buffer || !stg.allocInfo.pMappedData) {
        destroyBuffer(stg);
        return;
    }
    std::memcpy(stg.allocInfo.pMappedData, data, static_cast<size_t>(size));
    vmaFlushAllocation(allocator, stg.allocation, 0, size);
    immediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{0, 0, size};
        vkCmdCopyBuffer(cmd, stg.buffer, dst.buffer, 1, &copy);
    });
    destroyBuffer(stg);
}

void VkContext::uploadImageData(
    AllocatedImage& dst,
    const void* pixels,
    VkDeviceSize byteSize,
    bool generateMips) const
{
    if (!dst.image || !pixels || byteSize == 0) return;
    AllocatedBuffer stg = createBuffer(
        byteSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (!stg.buffer || !stg.allocInfo.pMappedData) {
        destroyBuffer(stg);
        return;
    }
    std::memcpy(stg.allocInfo.pMappedData, pixels, static_cast<size_t>(byteSize));
    vmaFlushAllocation(allocator, stg.allocation, 0, byteSize);

    immediateSubmit([&](VkCommandBuffer cmd) {
        cmdTransitionGeneral(cmd, dst.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {dst.width, dst.height, 1};
        vkCmdCopyBufferToImage(cmd, stg.buffer, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);

        if (generateMips && dst.mipLevels > 1) {
            int32_t mipW = static_cast<int32_t>(dst.width);
            int32_t mipH = static_cast<int32_t>(dst.height);
            for (uint32_t i = 1; i < dst.mipLevels; ++i) {
                cmdTransitionGeneral(cmd, dst.image, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, i - 1, 1);

                VkImageBlit blit{};
                blit.srcOffsets[1] = {mipW, mipH, 1};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i - 1, 0, 1};
                int32_t nextW = std::max(1, mipW / 2);
                int32_t nextH = std::max(1, mipH / 2);
                blit.dstOffsets[1] = {nextW, nextH, 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1};
                vkCmdBlitImage(cmd, dst.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
                mipW = nextW;
                mipH = nextH;
            }
        }

        cmdTransitionGeneral(cmd, dst.image, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    });
    destroyBuffer(stg);
}

void VkContext::readbackImageData(const AllocatedImage& src, void* outPixels, VkDeviceSize byteSize) const {
    if (!src.image || !outPixels || byteSize == 0) return;
    AllocatedBuffer stg = createBuffer(
        byteSize,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        true);
    if (!stg.buffer || !stg.allocInfo.pMappedData) {
        destroyBuffer(stg);
        return;
    }
    immediateSubmit([&](VkCommandBuffer cmd) {
        cmdTransitionGeneral(cmd, src.image, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {src.width, src.height, 1};
        vkCmdCopyImageToBuffer(cmd, src.image, VK_IMAGE_LAYOUT_GENERAL, stg.buffer, 1, &region);
    });
    vmaInvalidateAllocation(allocator, stg.allocation, 0, byteSize);
    std::memcpy(outPixels, stg.allocInfo.pMappedData, static_cast<size_t>(byteSize));
    destroyBuffer(stg);
}

void VkContext::cmdTransitionGeneral(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageLayout oldLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess,
    uint32_t baseMip,
    uint32_t levelCount)
{
    VkImageMemoryBarrier2 imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    imb.srcStageMask = srcStage;
    imb.srcAccessMask = srcAccess;
    imb.dstStageMask = dstStage;
    imb.dstAccessMask = dstAccess;
    imb.oldLayout = oldLayout;
    imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.image = image;
    imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, baseMip, levelCount, 0, 1};

    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &imb;
    vkCmdPipelineBarrier2(cmd, &di);
}

} // namespace rnl
