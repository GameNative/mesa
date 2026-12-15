#include <math.h>
#include <fcntl.h>
#include <link.h>

#include "wrapper_private.h"
#include "wrapper_bcdec.h"
#include "wrapper_log.h"
#include "wrapper_entrypoints.h"
#include "wrapper_trampolines.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_dispatch_table.h"
#include "vk_extensions.h"
#include "vk_physical_device.h"
#include "vk_util.h"
#include "wsi_common.h"
#include "util/os_misc.h"
#include "util/u_debug.h"

static uint32_t
parse_vk_version_from_env_named(const char *name)
{
   uint32_t apiVersion = 0, major = 0, minor = 0, patch = 0;

   const char *value = getenv(name);

   if (value) {
      sscanf(value, "%d.%d.%d", &major, &minor, &patch);
      apiVersion = VK_MAKE_VERSION(major, minor, patch);
   }

   return apiVersion;
}

static uint32_t
parse_vk_version_from_env()
{
   return parse_vk_version_from_env_named("WRAPPER_VK_VERSION");
}

static uint32_t
wrapper_effective_api_version(struct wrapper_physical_device *pdevice,
                              uint32_t base_api_version)
{
   uint32_t requested = parse_vk_version_from_env();
   const char *engine = pdevice->instance->vk.app_info.engine_name;

   /* A wrapper may need to expose a raised API version to one compatibility
    * layer while leaving another on the base driver's ABI. Select such an
    * override by the exact VkApplicationInfo engine name rather than a vendor,
    * device, or substring allowlist. Both variables are required, so the
    * default remains the global WRAPPER_VK_VERSION behavior. */
   const char *override_engine = getenv("WRAPPER_ENGINE_NAME");
   if (engine && override_engine && !strcmp(engine, override_engine)) {
      uint32_t engine_override =
         parse_vk_version_from_env_named("WRAPPER_ENGINE_VK_VERSION");
      if (engine_override) {
         WRAPPER_LOG(info,
            "Reporting Vulkan %u.%u to engine '%s' "
            "(WRAPPER_ENGINE_VK_VERSION)",
            VK_API_VERSION_MAJOR(engine_override),
            VK_API_VERSION_MINOR(engine_override), engine);
         return engine_override;
      }
   }

   if (requested > base_api_version && base_api_version < VK_API_VERSION_1_3 &&
       !pdevice->emulate_vulkan13 && engine && !strcmp(engine, "mesa zink")) {
      WRAPPER_LOG(info, "Reporting the base Vulkan %u.%u to zink",
                  VK_API_VERSION_MAJOR(base_api_version),
                  VK_API_VERSION_MINOR(base_api_version));
      return base_api_version;
   }

   return requested ? requested : base_api_version;
}

static char *
get_driver_version(const uint32_t driverVersion)
{
	char *driver_version;
	uint32_t major = 0, minor = 0, patch = 0;

	major = VK_API_VERSION_MAJOR(driverVersion);
	minor = VK_API_VERSION_MINOR(driverVersion);
	patch = VK_API_VERSION_PATCH(driverVersion);

	asprintf(&driver_version, "%d.%d.%d", major, minor, patch);

	return driver_version;
}

/* DXVK 2.5+ uploads textures on a family without graphics when one exists;
 * Xclipse 960 loses those uploads. Keep DXVK on the graphics queue. */
static void
wrapper_hide_compute_queue_families(struct wrapper_physical_device *pdevice)
{
   uint32_t count = 0;
   pdevice->dispatch_table.GetPhysicalDeviceQueueFamilyProperties(
      pdevice->dispatch_handle, &count, NULL);
   VkQueueFamilyProperties *families = calloc(count, sizeof(*families));
   if (!families)
      return;
   pdevice->dispatch_table.GetPhysicalDeviceQueueFamilyProperties(
      pdevice->dispatch_handle, &count, families);
   uint32_t visible = count;
   while (visible && !(families[visible - 1].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      visible--;
   free(families);
   if (!visible || visible == count)
      return;
   WRAPPER_LOG(info, "Reporting %u of %u queue families: DXVK uploads on the graphics queue",
               visible, count);
   pdevice->queue_family_count = visible;
}

static VkResult
wrapper_setup_device_extensions(struct wrapper_physical_device *pdevice) {
   struct vk_device_extension_table *exts = &pdevice->vk.supported_extensions;
   VkExtensionProperties pdevice_extensions[VK_DEVICE_EXTENSION_COUNT];
   uint32_t pdevice_extension_count = VK_DEVICE_EXTENSION_COUNT;
   VkResult result;

   result = pdevice->dispatch_table.EnumerateDeviceExtensionProperties(
      pdevice->dispatch_handle, NULL, &pdevice_extension_count, pdevice_extensions);

   if (result != VK_SUCCESS)
      return result;

   *exts = wrapper_device_extensions;

   for (int i = 0; i < pdevice_extension_count; i++) {
      int idx;
      for (idx = 0; idx < VK_DEVICE_EXTENSION_COUNT; idx++) {
         if (strcmp(vk_device_extensions[idx].extensionName,
                     pdevice_extensions[i].extensionName) == 0)
            break;
      }

      if (idx >= VK_DEVICE_EXTENSION_COUNT)
         continue;

      if (wrapper_filter_extensions.extensions[idx])
         continue;

      pdevice->base_supported_extensions.extensions[idx] =
         exts->extensions[idx] = true;
   }

   exts->KHR_present_wait = exts->KHR_timeline_semaphore;

   return VK_SUCCESS;
}

static void
wrapper_apply_device_extension_blacklist(struct wrapper_physical_device *physical_device) {
   char *blacklist = getenv("WRAPPER_EXTENSION_BLACKLIST");
   if (!blacklist)
      return;
   char *extension = strtok(blacklist, ",");
   while (extension != NULL) {
      for (int i = 0; i < VK_DEVICE_EXTENSION_COUNT; i++) {
         if (strstr(extension, vk_device_extensions[i].extensionName)) {
            WRAPPER_LOG(info, "Blacklisting extension %s", extension);
            physical_device->vk.supported_extensions.extensions[i] = false;
         }
      }
      extension = strtok(NULL, ",");
   }
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
wrapper_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(vk_physical_device, pdevice, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdevice->instance, pName);
}

static void
wrapper_setup_coherent_memory_types(struct wrapper_physical_device *pdevice)
{
   const VkPhysicalDeviceMemoryProperties *props = &pdevice->memory_properties;
   const char *engine = pdevice->instance->vk.app_info.engine_name;
   const VkMemoryPropertyFlags host =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   bool remap = engine && strstr(engine, "vkd3d") &&
      pdevice->instance->vk.app_info.engine_version < VK_MAKE_VERSION(3, 0, 0);

   for (uint32_t i = 0; i < VK_MAX_MEMORY_TYPES; i++)
      pdevice->coherent_memory_type[i] = i;

   if (!remap)
      return;

   for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
      VkMemoryPropertyFlags flags = props->memoryTypes[i].propertyFlags;
      if ((flags & host) != VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
         continue;
      for (uint32_t j = 0; j < props->memoryTypeCount; j++) {
         VkMemoryPropertyFlags other = props->memoryTypes[j].propertyFlags;
         if (props->memoryTypes[j].heapIndex == props->memoryTypes[i].heapIndex &&
             (other & host) == host &&
             (other & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ==
                (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
             !(other & VK_MEMORY_PROPERTY_PROTECTED_BIT)) {
            WRAPPER_LOG(info, "Backing non-coherent memory type %u with coherent type %u", i, j);
            pdevice->coherent_memory_type[i] = j;
            break;
         }
      }
   }
}

/* Auto mode: a BC format the base driver can sample and copy into in optimal
 * tiling is used natively even without textureCompressionBC (PowerVR exposes
 * BC1-BC5 that way); the rest are emulated, on every driver alike. */
static void
wrapper_probe_native_bcn(struct wrapper_physical_device *pdevice)
{
   const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
      VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
   char native[160] = "", emulated[160] = "", features[400] = "";

   pdevice->native_bcn_mask = 0;
   bcn_set_vendor(pdevice->properties2.properties.vendorID);
   for (VkFormat f = VK_FORMAT_BC1_RGB_UNORM_BLOCK; f <= VK_FORMAT_BC7_SRGB_BLOCK; f++) {
      uint32_t bit = 1u << (f - VK_FORMAT_BC1_RGB_UNORM_BLOCK);
      VkFormatProperties props = { 0 };
      VkImageFormatProperties ifp;
      pdevice->dispatch_table.GetPhysicalDeviceFormatProperties(
         pdevice->dispatch_handle, f, &props);
      bool ok = (props.optimalTilingFeatures & need) == need &&
         pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties(
            pdevice->dispatch_handle, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0,
            &ifp) == VK_SUCCESS;
      if (ok)
         pdevice->native_bcn_mask |= bit;
      char *list = ok ? native : emulated;
      size_t len = strlen(list);
      snprintf(list + len, sizeof(native) - len, "%s%d", len ? "," : "", f);
      len = strlen(features);
      snprintf(features + len, sizeof(features) - len, "%s%d=0x%x", len ? " " : "", f,
               props.optimalTilingFeatures);
   }

   WRAPPER_LOG(info, "BCn auto: native formats [%s], emulated [%s]", native, emulated);
   wrapper_diag_append("[BCN] auto: native formats [%s], emulated [%s]\n",
                       native, emulated);
   wrapper_diag_append("[BCN] optimal tiling features: %s\n", features);
}

static int
log_vulkan_module(struct dl_phdr_info *info, size_t size, void *data)
{
   (void)size;
   const char *custom = data;
   if (!info->dlpi_name)
      return 0;
   const char *slash = strrchr(info->dlpi_name, '/');
   const char *name = slash ? slash + 1 : info->dlpi_name;
   if (strstr(name, "vulkan") || (custom && !strcmp(name, custom)))
      fprintf(stderr, "[wrapper-probe:%d] mapped Vulkan module: %s%s\n",
              getpid(), name, custom && !strcmp(name, custom) ? " (selected)" : "");
   return 0;
}

VkResult enumerate_physical_device(struct vk_instance *_instance)
{
   struct wrapper_instance *instance = (struct wrapper_instance *)_instance;
   VkPhysicalDevice *physical_devices;
   uint32_t physical_device_count;
   static int wrapper_disable_placed = -1;
   static int wrapper_dmaheap_cached = -1;
   static int wrapper_disable_present_wait = -1;
   int wrapper_emulate_bcn;
   VkResult result;

   result = instance->dispatch_table.EnumeratePhysicalDevices(
      instance->dispatch_handle, &physical_device_count, NULL);
   fprintf(stderr, "[wrapper-probe:%d] backend GPU enumeration: result=%d count=%u\n",
           getpid(), result, result == VK_SUCCESS ? physical_device_count : 0);
   if (result == VK_SUCCESS && physical_device_count == 0)
      dl_iterate_phdr(log_vulkan_module, getenv("ADRENOTOOLS_DRIVER_NAME"));

   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to retrieve physical devices count, res %d", result);
      return result;
   }

   physical_devices = malloc(physical_device_count * sizeof(VkPhysicalDevice));

   result = instance->dispatch_table.EnumeratePhysicalDevices(
      instance->dispatch_handle, &physical_device_count, physical_devices);
      
   if (result!= VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to enumerate physical devices, res %d", result);	
      return result;
   }
   
   for (int i = 0; i < physical_device_count; i++) {
      PFN_vkGetInstanceProcAddr get_instance_proc_addr;
      struct wrapper_physical_device *pdevice;

      pdevice = vk_zalloc(&_instance->alloc, sizeof(*pdevice), 8,
                          VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!pdevice)
         return VK_ERROR_OUT_OF_HOST_MEMORY;

      struct vk_physical_device_dispatch_table dispatch_table;
      vk_physical_device_dispatch_table_from_entrypoints(
         &dispatch_table, &wrapper_physical_device_entrypoints, true);
      vk_physical_device_dispatch_table_from_entrypoints(
         &dispatch_table, &wsi_physical_device_entrypoints, false);
      vk_physical_device_dispatch_table_from_entrypoints(
         &dispatch_table, &wrapper_physical_device_trampolines, false);

      result = vk_physical_device_init(&pdevice->vk,
                                       &instance->vk,
                                       NULL, NULL, NULL,
                                       &dispatch_table);
      if (result != VK_SUCCESS) {
         vk_free(&_instance->alloc, pdevice);
         return result;
      }

      pdevice->instance = instance;
      pdevice->dispatch_handle = physical_devices[i];
      get_instance_proc_addr = instance->dispatch_table.GetInstanceProcAddr;

      vk_physical_device_dispatch_table_load(&pdevice->dispatch_table,
                                             get_instance_proc_addr,
                                             instance->dispatch_handle);

	  if (wrapper_disable_placed == -1)
          wrapper_disable_placed = getenv("WRAPPER_DISABLE_PLACED") ? atoi(getenv("WRAPPER_DISABLE_PLACED")) : 0;

      if (wrapper_disable_present_wait == -1)
         wrapper_disable_present_wait = getenv("WRAPPER_DISABLE_PRESENT_WAIT") && atoi(getenv("WRAPPER_DISABLE_PRESENT_WAIT"));

      wrapper_setup_device_extensions(pdevice);
      wrapper_apply_device_extension_blacklist(pdevice);
      wrapper_setup_device_features(pdevice);

      struct vk_features *supported_features = &pdevice->vk.supported_features;
      pdevice->base_supported_features = *supported_features;
      supported_features->presentId = true;
      supported_features->multiViewport = true;
      supported_features->depthClamp = true;
      supported_features->depthBiasClamp = true;
      if (!wrapper_disable_placed) {
        pdevice->vk.supported_extensions.EXT_map_memory_placed = true;
        pdevice->vk.supported_extensions.KHR_map_memory2 = true;
      	supported_features->memoryMapPlaced = true;
      	supported_features->memoryUnmapReserve = true;
      } else {
        WRAPPER_LOG(info, "Disabling VK_EXT_map_memory_placed");
      	pdevice->vk.supported_extensions.EXT_map_memory_placed = false;
        pdevice->vk.supported_extensions.KHR_map_memory2 = false;
      	supported_features->memoryMapPlaced = false;
      	supported_features->memoryUnmapReserve = false;
      }
      supported_features->textureCompressionBC = true;
      supported_features->fillModeNonSolid = true;
      supported_features->shaderClipDistance = true;
      supported_features->shaderCullDistance = true;
      /* Hidden capabilities cannot be inferred from a vendor ID, and exposing
       * a new extension can change client feature selection. Keep this generic
       * emulation opt-in and activate it only when the base driver lacks the
       * native extension. */
      pdevice->emulate_imageless_framebuffer =
         getenv("WRAPPER_EMULATE_IMAGELESS_FRAMEBUFFER") &&
         atoi(getenv("WRAPPER_EMULATE_IMAGELESS_FRAMEBUFFER")) &&
         !pdevice->base_supported_extensions.KHR_imageless_framebuffer;
      if (pdevice->emulate_imageless_framebuffer) {
         WRAPPER_LOG(info, "Emulating VK_KHR_imageless_framebuffer");
         pdevice->vk.supported_extensions.KHR_imageless_framebuffer = true;
         supported_features->imagelessFramebuffer = true;
      }
      if (wrapper_disable_present_wait) {
         WRAPPER_LOG(info, "Disabling present wait");
         supported_features->presentWait = false;
         pdevice->vk.supported_extensions.KHR_present_wait = false;
      } else {
         supported_features->presentWait = supported_features->timelineSemaphore;
      }
      supported_features->swapchainMaintenance1 = true;
      supported_features->imageCompressionControlSwapchain = false;
      
      result = wsi_device_init(&pdevice->wsi_device,
                               wrapper_physical_device_to_handle(pdevice),
                               wrapper_wsi_proc_addr, &_instance->alloc, -1,
                               NULL, &(struct wsi_device_options){});
      if (result != VK_SUCCESS) {
         vk_physical_device_finish(&pdevice->vk);
         vk_free(&_instance->alloc, pdevice);
         return result;
      }
      pdevice->vk.wsi_device = &pdevice->wsi_device;
      pdevice->wsi_device.force_bgra8_unorm_first = true;

      pdevice->driver_properties = (VkPhysicalDeviceDriverProperties) {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      pdevice->properties2 = (VkPhysicalDeviceProperties2) {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &pdevice->driver_properties,
      };
      pdevice->dispatch_table.GetPhysicalDeviceProperties2(
         pdevice->dispatch_handle, &pdevice->properties2);

      /* DXVK requires 256 bytes of push constants. vkd3d-proton sizes its root
       * signatures to the real limit, so it keeps that. Layouts that do not fit
       * the driver get their push constants from a uniform buffer the wrapper
       * owns (wrapper_push_ubo.c); with WRAPPER_EMULATE_PUSH_CONSTANTS=0 the
       * bytes past the driver limit are dropped instead. */
      const char *engine = pdevice->instance->vk.app_info.engine_name;
      const VkPhysicalDeviceLimits *pc_limits = &pdevice->properties2.properties.limits;
      pdevice->raises_push_constant_limit = pc_limits->maxPushConstantsSize < 256 &&
         !(engine && strstr(engine, "vkd3d"));
      pdevice->emulate_push_constants = pdevice->raises_push_constant_limit &&
         pc_limits->maxBoundDescriptorSets > 1 &&
         pc_limits->maxDescriptorSetUniformBuffersDynamic > 0 &&
         debug_get_bool_option("WRAPPER_EMULATE_PUSH_CONSTANTS", true);
      if (pdevice->raises_push_constant_limit) {
         /* Library pipelines and descriptor buffers cannot take the wrapper's
          * uniform buffer set. */
         if (pdevice->vk.supported_extensions.EXT_graphics_pipeline_library) {
            WRAPPER_LOG(info, "Hiding VK_EXT_graphics_pipeline_library: the driver stores only %u bytes of push constants",
                        pc_limits->maxPushConstantsSize);
            pdevice->vk.supported_extensions.EXT_graphics_pipeline_library = false;
         }
         if (pdevice->emulate_push_constants) {
            pdevice->vk.supported_extensions.EXT_descriptor_buffer = false;
            /* 8/16-bit members of a uniform block need other features. */
            supported_features->storagePushConstant8 = false;
            supported_features->storagePushConstant16 = false;
         }
      }

      /* Raising the reported core version above the base ICD requires
       * substantial lowering. Keep it opt-in and select it from the actual API
       * gap, not from a vendor ID. */
      pdevice->emulate_vulkan13 =
         wrapper_core13_wanted(pdevice, instance->vk.app_info.engine_name);
      if (pdevice->emulate_vulkan13)
         wrapper_core13_init_physical_device(pdevice);
      /* Without mutable descriptors vkd3d-proton binds six bindless sets, a
       * seventh for raw SSBOs when minStorageBufferOffsetAlignment <= 16, a
       * static sampler set and a root descriptor set. With mutable
       * descriptors it needs at most five, which every driver here has. */
      const VkPhysicalDeviceLimits *limits = &pdevice->properties2.properties.limits;
      pdevice->fold_target_sets = limits->minStorageBufferOffsetAlignment <= 16 ? 9 : 8;
      pdevice->fold_sets = engine && strstr(engine, "vkd3d") &&
         !pdevice->base_supported_extensions.EXT_mutable_descriptor_type &&
         !pdevice->base_supported_extensions.VALVE_mutable_descriptor_type &&
         limits->maxBoundDescriptorSets < pdevice->fold_target_sets &&
         debug_get_bool_option("WRAPPER_FOLD_DESCRIPTOR_SETS", true);
      if (pdevice->fold_sets) {
         if (!pdevice->emulate_vulkan13)
            wrapper_query_descriptor_indexing_limits(pdevice);
         WRAPPER_LOG(info, "Reporting %u descriptor sets (driver has %u); bindless sets are folded",
                     pdevice->fold_target_sets, limits->maxBoundDescriptorSets);
      }

      pdevice->dispatch_table.GetPhysicalDeviceMemoryProperties(
         pdevice->dispatch_handle, &pdevice->memory_properties);
      wrapper_setup_coherent_memory_types(pdevice);

     WRAPPER_LOG(info, "GPU Name: %s", pdevice->properties2.properties.deviceName);
     WRAPPER_LOG(info, "Driver Version: %s", get_driver_version(pdevice->properties2.properties.driverVersion));

      const char *app_name = instance->vk.app_info.app_name
         ? instance->vk.app_info.app_name : "wrapper";

      const char *engine_name = instance->vk.app_info.engine_name
         ? instance->vk.app_info.engine_name : "wrapper";
      pdevice->wsi_device.engine_name = engine_name;

      const uint32_t engine_version = instance->vk.app_info.engine_version;
      const uint32_t driver_version = pdevice->properties2.properties.driverVersion;

      /* DXVK forces hostQueryReset on from D3D_FEATURE_LEVEL_9_1 up, so a driver
       * without it gets no D3D11 device at any level.  Gated on the driver
       * rather than on the engine name: the base-lacks guard already limits
       * this to drivers that need it, and the default is on only for the driver
       * it was validated against.  WRAPPER_EMULATE_HOST_QUERY_RESET is the
       * tri-state override -- unset follows the driver default, true opts
       * another driver in, false is the kill switch. */
      const bool nvidia_proprietary =
         pdevice->driver_properties.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY;

      if (!pdevice->base_supported_features.hostQueryReset &&
          debug_get_bool_option("WRAPPER_EMULATE_HOST_QUERY_RESET",
                                nvidia_proprietary || pdevice->emulate_vulkan13)) {
         WRAPPER_LOG(info, "Emulating VK_EXT_host_query_reset "
                           "(base driver lacks it; resets go through a command buffer)");
         pdevice->vk.supported_extensions.EXT_host_query_reset = true;
         supported_features->hostQueryReset = true;
      }

      /* Subgroup operations used to be hidden from every client. Only the
       * Qualcomm proprietary driver keeps that; elsewhere the driver's own
       * subgroup support is reported. */
      pdevice->keep_subgroup_mask = debug_get_bool_option("WRAPPER_HIDE_SUBGROUP_OPS",
         pdevice->driver_properties.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY);
      if (pdevice->keep_subgroup_mask)
         WRAPPER_LOG(info, "Hiding subgroup operations");

      /* DXVK 3 requires both features but never sets the stage flags or
       * required-size structs that depend on them. No required size is
       * offered (requiredSubgroupSizeStages = 0). */
      if (pdevice->emulate_vulkan13 && strstr(engine_name, "DXVK") &&
          !pdevice->base_supported_extensions.EXT_subgroup_size_control &&
          pdevice->vk.properties.subgroupSize) {
         WRAPPER_LOG(info, "Reporting subgroupSizeControl and computeFullSubgroups for DXVK "
                     "(subgroup size %u to %u)", pdevice->vk.properties.minSubgroupSize,
                     pdevice->vk.properties.maxSubgroupSize);
         supported_features->subgroupSizeControl = true;
         supported_features->computeFullSubgroups = true;
         pdevice->vk.properties.requiredSubgroupSizeStages = 0;
      }

      /* HACK: Specific prop drivers workarounds for Adreno and Mali GPUs */
      
      if (pdevice->driver_properties.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
         if (strstr(engine_name, "DXVK")) {
            WRAPPER_LOG(info, "Disabling VK_EXT_line_rasterization");
            pdevice->vk.supported_extensions.EXT_line_rasterization = false;	
            if (engine_version >= VK_MAKE_VERSION(2, 7, 0)) {
               WRAPPER_LOG(info, "Faking VK_KHR_pipeline_library");
               pdevice->vk.supported_extensions.KHR_pipeline_library = true;
            }
         }
         
         if (driver_version > VK_MAKE_VERSION(512, 744, 0) &&
             strstr(app_name, "clvk")) {
            WRAPPER_LOG(info, "Disabling globalPriorityQueue feature");
            supported_features->globalPriorityQuery = false;    
         }

         WRAPPER_LOG(info, "Disabling VK_KHR_shader_float_controls");
         pdevice->vk.supported_extensions.KHR_shader_float_controls = false;
      }

      if (pdevice->driver_properties.driverID == VK_DRIVER_ID_ARM_PROPRIETARY) {
         bool is_dxvk = strstr(engine_name, "DXVK");
         bool is_vkd3d = strstr(engine_name, "vkd3d");
         bool is_d3d = is_dxvk || is_vkd3d;
         pdevice->is_vkd3d = is_vkd3d;
         if (is_d3d) {
            WRAPPER_LOG(info, "Faking VK_EXT_robustness2 for engine '%s'", engine_name);
            pdevice->vk.supported_extensions.EXT_robustness2 = true;
            supported_features->robustBufferAccess2 = true;
            supported_features->nullDescriptor = true;
            if (is_dxvk && engine_version >= VK_MAKE_VERSION(2, 7, 0)) {
               WRAPPER_LOG(info, "Faking VK_KHR_pipeline_library");
               pdevice->vk.supported_extensions.KHR_pipeline_library = true;
            }
            supported_features->extendedDynamicState = true;
            supported_features->extendedDynamicState2 = true;
            supported_features->dualSrcBlend = true;
            supported_features->multiDrawIndirect = true;
         }
         /* Heap-indexed reads return zero through vkd3d-proton's descriptor
          * buffer path on Mali r54; vkd3d's descriptor set path is fine.
          * DXVK never picks descriptor buffers on this driver. */
         if (is_vkd3d && pdevice->vk.supported_extensions.EXT_descriptor_buffer &&
             !debug_get_bool_option("WRAPPER_VKD3D_DESCRIPTOR_BUFFER", false)) {
            WRAPPER_LOG(info, "Hiding VK_EXT_descriptor_buffer from vkd3d-proton "
                        "(WRAPPER_VKD3D_DESCRIPTOR_BUFFER=1 exposes it)");
            pdevice->vk.supported_extensions.EXT_descriptor_buffer = false;
            supported_features->descriptorBuffer = false;
         }
         /* Spoof both vertex_attribute_divisor extensions as supported. Mali r51
          * exposes KHR (we forward that); r44 exposes neither, so we advertise
          * it purely to get vkd3d past its requirement check. Advertising BOTH
          * (rather than hiding KHR) is fine -- the device-side filter below
          * forwards whichever alias the base driver actually has, and
          * process_pnext_chain aliases the feature struct EXT<->KHR to match. */
         WRAPPER_LOG(info, "Spoofing VK_EXT/KHR_vertex_attribute_divisor as supported");
         pdevice->emulate_vertex_divisor =
            !pdevice->base_supported_extensions.EXT_vertex_attribute_divisor &&
            !pdevice->base_supported_extensions.KHR_vertex_attribute_divisor;
         pdevice->emulate_zero_divisor = !pdevice->emulate_vertex_divisor &&
            !pdevice->base_supported_features.vertexAttributeInstanceRateZeroDivisor;
         pdevice->vk.supported_extensions.EXT_vertex_attribute_divisor = true;
         pdevice->vk.supported_extensions.KHR_vertex_attribute_divisor = true;
         if (pdevice->emulate_vertex_divisor) {
            supported_features->vertexAttributeInstanceRateDivisor = true;
            supported_features->vertexAttributeInstanceRateZeroDivisor = true;
         }
         WRAPPER_LOG(info, "Disabling VK_EXT_calibrated_timestamps");
         pdevice->vk.supported_extensions.EXT_calibrated_timestamps = false;
         if (!is_d3d) {
            WRAPPER_LOG(info, "Disabling VK_EXT_extended_dynamic_state and VK_EXT_extended_dynamic_state2");
            pdevice->vk.supported_extensions.EXT_extended_dynamic_state = false;
            pdevice->vk.supported_extensions.EXT_extended_dynamic_state2 = false;
         }
      }

      if (pdevice->driver_properties.driverID == VK_DRIVER_ID_IMAGINATION_PROPRIETARY &&
          !strstr(engine_name, "DXVK") && !strstr(engine_name, "vkd3d")) {
         WRAPPER_LOG(info, "Disabling VK_EXT_extended_dynamic_state and VK_EXT_extended_dynamic_state3");
         pdevice->vk.supported_extensions.EXT_extended_dynamic_state = false;
         pdevice->vk.supported_extensions.EXT_extended_dynamic_state3 = false;
      }

      /* zink needs VK_EXT_depth_clip_enable for GL_ARB_depth_clamp (GL 3.2) and
       * DXVK 3 refuses adapters without it. vkd3d-proton maps D3D12 clip state
       * to depthClampEnable on its own without the extension, which is the same
       * mapping as this emulation. */
      if (!pdevice->base_supported_extensions.EXT_depth_clip_enable &&
          pdevice->base_supported_features.depthClamp &&
          debug_get_bool_option("WRAPPER_EMULATE_DEPTH_CLIP_ENABLE", true)) {
         WRAPPER_LOG(info, "Emulating VK_EXT_depth_clip_enable with depthClampEnable");
         pdevice->emulate_depth_clip_enable = true;
         pdevice->vk.supported_extensions.EXT_depth_clip_enable = true;
         supported_features->depthClipEnable = true;
         supported_features->extendedDynamicState3DepthClipEnable = false;
      }

      /* zink only knows the EXT name, which promoted the ARM one unchanged. The
       * feature struct shares its sType, so its bits already come from the driver. */
      if (pdevice->vk.supported_extensions.ARM_rasterization_order_attachment_access &&
          !pdevice->base_supported_extensions.EXT_rasterization_order_attachment_access) {
         WRAPPER_LOG(info, "Exposing VK_ARM_rasterization_order_attachment_access "
                           "as VK_EXT_rasterization_order_attachment_access");
         pdevice->vk.supported_extensions.EXT_rasterization_order_attachment_access = true;
      }

      /* Samsung Xclipse: vkd3d 3.x needs VK_EXT_dynamic_rendering_unused_attachments
       * for correct rendering (draws with unused/mismatched render targets get
       * dropped -> objects vanish, e.g. the player character), but Xclipse doesn't
       * expose it. Advertise it -- it is a validation relaxation the RDNA driver
       * tolerates; the feature is faked in Features2 and the struct is unlinked from
       * the real CreateDevice pNext. */
      if (pdevice->driver_properties.driverID == VK_DRIVER_ID_SAMSUNG_PROPRIETARY) {
         bool samsung_d3d = strstr(engine_name, "DXVK") || strstr(engine_name, "vkd3d");
         pdevice->is_vkd3d = strstr(engine_name, "vkd3d") != NULL;
         if (samsung_d3d &&
             !pdevice->base_supported_extensions.EXT_dynamic_rendering_unused_attachments) {
            WRAPPER_LOG(info, "Faking VK_EXT_dynamic_rendering_unused_attachments for Xclipse");
            pdevice->vk.supported_extensions.EXT_dynamic_rendering_unused_attachments = true;
         }
      }

      if (strstr(engine_name, "DXVK") &&
          debug_get_bool_option("WRAPPER_GRAPHICS_QUEUE_FAMILY_ONLY", true))
         wrapper_hide_compute_queue_families(pdevice);

      /* DXVK > 2.4.1 requires VK_KHR_maintenance5. Some drivers (e.g. Xclipse)
       * don't expose it. Emulate it for any D3D client whose base driver lacks
       * it (NOT Samsung-gated -- the base-lacks guard limits it to drivers that
       * actually need it). Feature faked in Features2, struct unlinked from the
       * real CreateDevice, entrypoints implemented in wrapper_device.c. */
      {
         bool is_d3d = strstr(engine_name, "DXVK") || strstr(engine_name, "vkd3d");
         if (is_d3d && !pdevice->base_supported_extensions.KHR_maintenance5) {
            WRAPPER_LOG(info, "Emulating VK_KHR_maintenance5 (base driver lacks it)");
            pdevice->vk.supported_extensions.KHR_maintenance5 = true;
            supported_features->maintenance5 = true;
         }

         /* vkd3d-proton 3.2 and DXVK 3 refuse devices without maintenance6.
          * Both only bind index buffers with VK_NULL_HANDLE and use the *2
          * command variants, which the wrapper implements on top of the
          * maintenance5 / 1.0 commands. */
         if (is_d3d && !pdevice->base_supported_extensions.KHR_maintenance6 &&
             pdevice->vk.supported_extensions.KHR_maintenance5 &&
             debug_get_bool_option("WRAPPER_EMULATE_MAINTENANCE6", true)) {
            WRAPPER_LOG(info, "Emulating VK_KHR_maintenance6 (base driver lacks it)");
            pdevice->emulate_maintenance6 = true;
            pdevice->vk.supported_extensions.KHR_maintenance6 = true;
            supported_features->maintenance6 = true;
         }
      }

      /* LOAD_OP_NONE and STORE_OP_NONE share their values across the KHR, EXT
       * and core names, so a driver with only the EXT extension handles the
       * KHR name once the EXT extension is enabled. Without either, NONE
       * becomes LOAD/STORE: the attachment keeps its contents, at the cost of
       * a load and a write-back the client asked to skip. */
      if (!pdevice->base_supported_extensions.KHR_load_store_op_none &&
          debug_get_bool_option("WRAPPER_EMULATE_LOAD_STORE_OP_NONE", true)) {
         pdevice->vk.supported_extensions.KHR_load_store_op_none = true;
         if (pdevice->base_supported_extensions.EXT_load_store_op_none) {
            WRAPPER_LOG(info, "Exposing VK_EXT_load_store_op_none as VK_KHR_load_store_op_none");
         } else {
            pdevice->lower_load_op_none = true;
            pdevice->lower_store_op_none =
               pdevice->properties2.properties.apiVersion < VK_API_VERSION_1_3 &&
               !pdevice->base_supported_extensions.QCOM_render_pass_store_ops;
            pdevice->vk.supported_extensions.EXT_load_store_op_none = true;
            WRAPPER_LOG(info, "Emulating VK_KHR_load_store_op_none: LOAD_OP_NONE becomes LOAD%s",
                        pdevice->lower_store_op_none ? ", STORE_OP_NONE becomes STORE" : "");
         }
      }

      if (strstr(engine_name, "DXVK") && engine_version >= VK_MAKE_VERSION(2, 7, 0)) {
         if (!pdevice->base_supported_extensions.KHR_pipeline_library) {
            WRAPPER_LOG(info, "Faking VK_KHR_pipeline_library (base driver lacks it)");
            pdevice->vk.supported_extensions.KHR_pipeline_library = true;
         }
         if (!pdevice->base_supported_features.shaderInt64) {
            WRAPPER_LOG(info, "Faking shaderInt64 (base driver lacks it)");
            supported_features->shaderInt64 = true;
         }
      }

      if (strstr(engine_name, "vkd3d") && pdevice->emulate_vulkan13 &&
          !pdevice->base_supported_features.shaderInt64 &&
          debug_get_bool_option("WRAPPER_FAKE_SHADER_INT64", false)) {
         WRAPPER_LOG(info, "Faking shaderInt64 for vkd3d; 64-bit widening before a float "
                     "conversion is lowered, other 64-bit integer shaders are refused");
         supported_features->shaderInt64 = true;
         pdevice->lower_int64 = true;
      }

      /* VK_KHR_push_descriptor: vkd3d/DXVK effectively require it, but some
       * drivers (e.g. Mali r44) don't expose it. Advertise + emulate it for D3D
       * clients whose base driver lacks it. maxPushDescriptors is reported in
       * wrapper_GetPhysicalDeviceProperties2; the entrypoints are emulated in
       * wrapper_device.c. */
      {
         bool is_d3d = strstr(engine_name, "DXVK") || strstr(engine_name, "vkd3d");
         if (is_d3d && !pdevice->base_supported_extensions.KHR_push_descriptor) {
            WRAPPER_LOG(info, "Faking VK_KHR_push_descriptor (base driver lacks it)");
            pdevice->vk.supported_extensions.KHR_push_descriptor = true;
         }
      }

      char *wrapper_emulate_bcn_env = getenv("WRAPPER_EMULATE_BCN");

      if (!wrapper_emulate_bcn_env) 
         wrapper_emulate_bcn = 3;
      else 
         wrapper_emulate_bcn = atoi(wrapper_emulate_bcn_env);

      if (wrapper_emulate_bcn >= 3)  {
         if (pdevice->driver_properties.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY &&
             driver_version >= VK_MAKE_VERSION(512, 530, 0)) {
            wrapper_emulate_bcn = (pdevice->base_supported_features.textureCompressionBC) ?
               0 : 1;
         } else if (pdevice->driver_properties.driverID == VK_DRIVER_ID_MESA_TURNIP) {
            wrapper_emulate_bcn = 0;
         } else if (pdevice->base_supported_features.textureCompressionBC &&
                    debug_get_bool_option("WRAPPER_NATIVE_BCN",
                       pdevice->driver_properties.driverID ==
                          VK_DRIVER_ID_NVIDIA_PROPRIETARY)) {
            wrapper_emulate_bcn = 0;
         }

         if (wrapper_emulate_bcn == 0)
            WRAPPER_LOG(info, "Using native BCn support in automatic mode");
      }

      pdevice->emulate_bcn = wrapper_emulate_bcn;
      if (wrapper_emulate_bcn == 3)
         wrapper_probe_native_bcn(pdevice);

      if (wrapper_dmaheap_cached == -1)
         wrapper_dmaheap_cached = getenv("WRAPPER_DMAHEAP_CACHED") && atoi(getenv("WRAPPER_DMAHEAP_CACHED"));

      if (wrapper_dmaheap_cached)
         pdevice->dma_heap_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
      else
         pdevice->dma_heap_fd = open("/dev/dma_heap/system-uncached", O_RDONLY | O_CLOEXEC);
         
      if (pdevice->dma_heap_fd < 0) {
         WRAPPER_LOG("info", "dmabuf heap not found, falling back to /dev/ion");
         pdevice->dma_heap_fd = open("/dev/ion", O_RDONLY);
      }

      char *wrapper_resource_type = getenv("WRAPPER_RESOURCE_TYPE");

      pdevice->resource_type = wrapper_resource_type ? wrapper_resource_type : "auto";

      list_addtail(&pdevice->vk.link, &_instance->physical_devices.list);
   }

   return VK_SUCCESS;
}

void destroy_physical_device(struct vk_physical_device *pdevice) {
   VK_FROM_HANDLE(wrapper_physical_device, wpdevice,
                  vk_physical_device_to_handle(pdevice));
   if (wpdevice->dma_heap_fd != -1)
      close(wpdevice->dma_heap_fd);
   wsi_device_finish(pdevice->wsi_device, &pdevice->instance->alloc);
   vk_physical_device_finish(pdevice);
   vk_free(&pdevice->instance->alloc, pdevice);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_EnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                           const char* pLayerName,
                                           uint32_t* pPropertyCount,
                                           VkExtensionProperties* pProperties)
{
   return vk_common_EnumerateDeviceExtensionProperties(physicalDevice,
                                                       pLayerName,
                                                       pPropertyCount,
                                                       pProperties);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice physicalDevice,
                                               uint32_t *pQueueFamilyPropertyCount,
                                               VkQueueFamilyProperties *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   uint32_t limit = pdevice->queue_family_count;
   if (limit && pQueueFamilyProperties && *pQueueFamilyPropertyCount > limit)
      *pQueueFamilyPropertyCount = limit;
   pdevice->dispatch_table.GetPhysicalDeviceQueueFamilyProperties(
      pdevice->dispatch_handle, pQueueFamilyPropertyCount, pQueueFamilyProperties);
   if (limit && *pQueueFamilyPropertyCount > limit)
      *pQueueFamilyPropertyCount = limit;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physicalDevice,
                                                uint32_t *pQueueFamilyPropertyCount,
                                                VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   uint32_t limit = pdevice->queue_family_count;
   if (limit && pQueueFamilyProperties && *pQueueFamilyPropertyCount > limit)
      *pQueueFamilyPropertyCount = limit;
   pdevice->dispatch_table.GetPhysicalDeviceQueueFamilyProperties2(
      pdevice->dispatch_handle, pQueueFamilyPropertyCount, pQueueFamilyProperties);
   if (limit && *pQueueFamilyPropertyCount > limit)
      *pQueueFamilyPropertyCount = limit;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice,
                                  VkPhysicalDeviceFeatures* pFeatures) 
{
   return vk_common_GetPhysicalDeviceFeatures(physicalDevice, pFeatures);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFeatures2(VkPhysicalDevice physicalDevice,
                                   VkPhysicalDeviceFeatures2* pFeatures) {
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   vk_common_GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);

   if (pdevice->driver_properties.driverID == VK_DRIVER_ID_ARM_PROPRIETARY &&
       pdevice->vk.supported_extensions.EXT_robustness2) {
      vk_foreach_struct(s, pFeatures->pNext) {
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT) {
            VkPhysicalDeviceRobustness2FeaturesEXT *r2 =
               (VkPhysicalDeviceRobustness2FeaturesEXT *)s;
            r2->robustBufferAccess2 = VK_TRUE;
            r2->nullDescriptor = VK_TRUE;
            if (pdevice->is_vkd3d)
               r2->robustImageAccess2 = VK_TRUE;
         }
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
            ((VkPhysicalDeviceExtendedDynamicStateFeaturesEXT *)s)->extendedDynamicState = VK_TRUE;
         }
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT) {
            ((VkPhysicalDeviceExtendedDynamicState2FeaturesEXT *)s)->extendedDynamicState2 = VK_TRUE;
         }
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT) {
            VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT *vad =
               (VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT *)s;
            vad->vertexAttributeInstanceRateDivisor = VK_TRUE;
            vad->vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
         }
      }
   }

   if (pdevice->driver_properties.driverID == VK_DRIVER_ID_SAMSUNG_PROPRIETARY) {
      vk_foreach_struct(s, pFeatures->pNext) {
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT &&
             pdevice->vk.supported_extensions.EXT_dynamic_rendering_unused_attachments)
            ((VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT *)s)
               ->dynamicRenderingUnusedAttachments = VK_TRUE;
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES &&
             pdevice->vk.supported_extensions.KHR_maintenance5)
            ((VkPhysicalDeviceMaintenance5Features *)s)->maintenance5 = VK_TRUE;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceProperties(VkPhysicalDevice physicalDevice,
                                    VkPhysicalDeviceProperties *pProperties)
{
   char *device_name;
   uint32_t device_id;
   uint32_t vendor_id;
   
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   pdevice->dispatch_table.GetPhysicalDeviceProperties(
      pdevice->dispatch_handle, pProperties);

   uint32_t api_version =
      wrapper_effective_api_version(pdevice, pProperties->apiVersion);

   char *device_name_env = getenv("WRAPPER_DEVICE_NAME");
   asprintf(&device_name, "Wrapper(%s)", (device_name_env) ? device_name_env : pProperties->deviceName);
   strcpy(pProperties->deviceName, device_name);

   device_id = getenv("WRAPPER_DEVICE_ID") ? atoi(getenv("WRAPPER_DEVICE_ID")) : 0;
   vendor_id = getenv("WRAPPER_VENDOR_ID") ? atoi(getenv("WRAPPER_VENDOR_ID")) : 0;

   if (device_id > 0)
      pProperties->deviceID = device_id;

   if (vendor_id > 0)
      pProperties->vendorID = vendor_id;

   if (api_version > 0)
      pProperties->apiVersion = api_version;
   if (pdevice->fold_sets)
      pProperties->limits.maxBoundDescriptorSets = pdevice->fold_target_sets;
   else if (pdevice->emulate_push_constants)
      pProperties->limits.maxBoundDescriptorSets--;

   /* See wrapper_GetPhysicalDeviceProperties2. */
   if (pdevice->raises_push_constant_limit)
      pProperties->limits.maxPushConstantsSize = 256;
}

/* vkd3d's bindless model needs large UpdateAfterBind descriptor limits (D3D12
 * shader-visible heaps hold up to ~1M descriptors). Some drivers (e.g. Mali
 * r44) report only ~500k, so vkd3d aborts at bindless_state_init with
 * "Insufficient descriptor indexing support". Spoof the limits up to the D3D12
 * heap size for D3D clients. NOTE: unlike a feature toggle this is a REAL
 * hardware limit -- if the game actually binds more descriptors than the driver
 * can back, it will fault later (VK_EXT_device_fault will report where) rather
 * than being cleanly rejected here. Only bumps values that are below target. */
#define WRAPPER_D3D_BINDLESS_LIMIT (1u << 20)   /* 1048576 */
#define BUMP_UAB(p, t) do { \
   uint32_t _t = (t); \
   if ((p)->maxUpdateAfterBindDescriptorsInAllPools < _t)           (p)->maxUpdateAfterBindDescriptorsInAllPools = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindSamplers < _t)      (p)->maxPerStageDescriptorUpdateAfterBindSamplers = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindUniformBuffers < _t)(p)->maxPerStageDescriptorUpdateAfterBindUniformBuffers = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindStorageBuffers < _t)(p)->maxPerStageDescriptorUpdateAfterBindStorageBuffers = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindSampledImages < _t) (p)->maxPerStageDescriptorUpdateAfterBindSampledImages = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindStorageImages < _t) (p)->maxPerStageDescriptorUpdateAfterBindStorageImages = _t; \
   if ((p)->maxPerStageUpdateAfterBindResources < _t)              (p)->maxPerStageUpdateAfterBindResources = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindSamplers < _t)          (p)->maxDescriptorSetUpdateAfterBindSamplers = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindUniformBuffers < _t)    (p)->maxDescriptorSetUpdateAfterBindUniformBuffers = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindStorageBuffers < _t)    (p)->maxDescriptorSetUpdateAfterBindStorageBuffers = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindSampledImages < _t)     (p)->maxDescriptorSetUpdateAfterBindSampledImages = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindStorageImages < _t)     (p)->maxDescriptorSetUpdateAfterBindStorageImages = _t; \
} while (0)

static void
wrapper_keep_real_ubo_limits(struct wrapper_physical_device *pdevice,
                             uint32_t *per_stage, uint32_t *per_set)
{
   static bool logged;
   if (!pdevice->fold_sets)
      return;
   *per_stage = pdevice->vk.properties.maxPerStageDescriptorUpdateAfterBindUniformBuffers;
   *per_set = pdevice->vk.properties.maxDescriptorSetUpdateAfterBindUniformBuffers;
   if (!logged) {
      logged = true;
      WRAPPER_LOG(info, "Reporting the driver's update-after-bind uniform buffer limits "
                  "(%u per stage, %u per set) so heap CBVs go to storage buffers",
                  *per_stage, *per_set);
   }
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceProperties2(VkPhysicalDevice physicalDevice,
                                     VkPhysicalDeviceProperties2* pProperties)
{
   uint32_t device_id;
   uint32_t vendor_id;
   char *device_name;
   char *driver_info;
   uint32_t driver_id;

   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   pdevice->dispatch_table.GetPhysicalDeviceProperties2(
      pdevice->dispatch_handle, pProperties);

   uint32_t api_version = wrapper_effective_api_version(
      pdevice, pProperties->properties.apiVersion);

   const char *eng = pdevice->instance->vk.app_info.engine_name;
   bool is_d3d = eng && (strstr(eng, "DXVK") || strstr(eng, "vkd3d"));

   char *device_name_env = getenv("WRAPPER_DEVICE_NAME");
   asprintf(&device_name, "Wrapper(%s)", (device_name_env) ? device_name_env : pProperties->properties.deviceName);   
   strcpy(pProperties->properties.deviceName, device_name);

   device_id = getenv("WRAPPER_DEVICE_ID") ? atoi(getenv("WRAPPER_DEVICE_ID")) : 0;
   vendor_id = getenv("WRAPPER_VENDOR_ID") ? atoi(getenv("WRAPPER_VENDOR_ID")) : 0;
   
   if (device_id > 0)
      pProperties->properties.deviceID = device_id;
   
   if (vendor_id > 0)
      pProperties->properties.vendorID = vendor_id;

   if (api_version > 0)
      pProperties->properties.apiVersion = api_version;
   if (pdevice->fold_sets)
      pProperties->properties.limits.maxBoundDescriptorSets = pdevice->fold_target_sets;
   else if (pdevice->emulate_push_constants)
      pProperties->properties.limits.maxBoundDescriptorSets--;

   /* DXVK 2.6+ requires maxPushConstantsSize >= 256 (its unified "push data"
    * model) and skips the adapter otherwise. Layouts past the driver's own
    * limit are emulated, see wrapper_push_ubo.c. */
   if (pdevice->raises_push_constant_limit)
      pProperties->properties.limits.maxPushConstantsSize = 256;

   if (pdevice->emulate_vulkan13)
      wrapper_core13_fill_properties(pdevice, pProperties);

   vk_foreach_struct(prop, pProperties->pNext) {
      switch (prop->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT:
      {
         if (pdevice->emulate_vertex_divisor) {
            ((VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT *)prop)->maxVertexAttribDivisor =
               UINT32_MAX;
            break;
         }
         /* A driver with only the EXT extension already filled this struct;
          * its KHR query would come back empty. */
         if (!pdevice->base_supported_extensions.KHR_vertex_attribute_divisor)
            break;
         VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR khr_vad = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR,
         };
         VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &khr_vad,
         };
         pdevice->dispatch_table.GetPhysicalDeviceProperties2(
            pdevice->dispatch_handle, &p2);
         ((VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT *)prop)->maxVertexAttribDivisor =
            khr_vad.maxVertexAttribDivisor;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR:
         if (pdevice->emulate_vertex_divisor) {
            VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR *vad = (void *)prop;
            vad->maxVertexAttribDivisor = UINT32_MAX;
            vad->supportsNonZeroFirstInstance = VK_TRUE;
         }
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT:
      {
         VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *placed_prop =
               (VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *)prop;
         uint64_t os_page_size;
         os_get_page_size(&os_page_size);
         placed_prop->minPlacedMemoryMapAlignment = os_page_size;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES_EXT:
      {
      	 VkPhysicalDeviceTexelBufferAlignmentPropertiesEXT *texel_prop =
      	      (VkPhysicalDeviceTexelBufferAlignmentPropertiesEXT *)prop;
      	 texel_prop->storageTexelBufferOffsetAlignmentBytes = 1;
      	 texel_prop->uniformTexelBufferOffsetAlignmentBytes = 1;
      	 break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES:
      {
         /* Only override when we're faking the extension; if the base driver has
          * it natively it already filled a real limit. */
         if (pdevice->vk.supported_extensions.KHR_push_descriptor &&
             !pdevice->base_supported_extensions.KHR_push_descriptor)
            ((VkPhysicalDevicePushDescriptorProperties *)prop)->maxPushDescriptors =
               WRAPPER_MAX_PUSH_DESCRIPTORS;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES_KHR:
      {
         if (pdevice->driver_properties.driverID != VK_DRIVER_ID_QUALCOMM_PROPRIETARY)
            break;
            
         VkPhysicalDeviceFloatControlsPropertiesKHR *float_prop =
              (VkPhysicalDeviceFloatControlsPropertiesKHR *)prop;
         
         float_prop->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
         float_prop->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;     
         float_prop->shaderDenormFlushToZeroFloat16 = false;
         float_prop->shaderDenormFlushToZeroFloat32 = false;
         float_prop->shaderRoundingModeRTEFloat16 = false;
         float_prop->shaderRoundingModeRTEFloat32 = false;
         float_prop->shaderSignedZeroInfNanPreserveFloat16 = false;
         float_prop->shaderSignedZeroInfNanPreserveFloat32 = false;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES:
      {
         VkPhysicalDeviceVulkan11Properties *vk11_prop =
              (VkPhysicalDeviceVulkan11Properties *)prop;
         if (pdevice->keep_subgroup_mask) {
            vk11_prop->subgroupSupportedOperations = 0;
            vk11_prop->subgroupSupportedStages = 0;
         }
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES:
      {
         if (!pdevice->emulate_maintenance6)
            break;
         VkPhysicalDeviceMaintenance6Properties *m6 = (void *)prop;
         m6->blockTexelViewCompatibleMultipleLayers = VK_FALSE;
         m6->maxCombinedImageSamplerDescriptorCount = 3;
         m6->fragmentShadingRateClampCombinerInputs = VK_FALSE;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES:
      {
         VkPhysicalDeviceVulkan12Properties *vk12_prop =
              (VkPhysicalDeviceVulkan12Properties *)prop;

         if (pdevice->driver_properties.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
            vk12_prop->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
            vk12_prop->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
            vk12_prop->shaderDenormFlushToZeroFloat16 = false;
            vk12_prop->shaderDenormFlushToZeroFloat32 = false;
            vk12_prop->shaderRoundingModeRTEFloat16 = false;
            vk12_prop->shaderRoundingModeRTEFloat32 = false;
            vk12_prop->shaderSignedZeroInfNanPreserveFloat16 = false;
            vk12_prop->shaderSignedZeroInfNanPreserveFloat32 = false;
         }

         driver_id = getenv("WRAPPER_DRIVER_ID") ? atoi(getenv("WRAPPER_DRIVER_ID")) : 0;

         if (driver_id > 0)
         	vk12_prop->driverID = driver_id;

         /* DXVK 3 keys only its tiler mode on this driver ID, and on the
          * Imagination driver that mode samples wrong texels in D3D9 draws
          * recorded into secondary command buffers. Venus is an ID DXVK never
          * matches. DXVK 2.x keeps the real ID; the switch overrides both. */
         if (eng && strstr(eng, "DXVK") &&
             vk12_prop->driverID == VK_DRIVER_ID_IMAGINATION_PROPRIETARY &&
             !debug_get_bool_option("WRAPPER_DXVK_IMAGINATION_TILER",
                pdevice->instance->vk.app_info.engine_version < VK_MAKE_VERSION(3, 0, 0))) {
            static bool logged;
            if (!logged) {
               logged = true;
               WRAPPER_LOG(info, "Hiding the Imagination driver ID from DXVK, so it leaves tiler mode off");
            }
            vk12_prop->driverID = VK_DRIVER_ID_MESA_VENUS;
         }

         asprintf(&driver_info, "%d.%d.%d", 
            VK_VERSION_MAJOR(pProperties->properties.driverVersion),
            VK_VERSION_MINOR(pProperties->properties.driverVersion),
            VK_VERSION_PATCH(pProperties->properties.driverVersion));
         
         strcpy(vk12_prop->driverInfo, driver_info);
         strcpy(vk12_prop->driverName, "Wrapper driver");

         /* Vulkan12Properties folds in the descriptor-indexing limits. */
         if (is_d3d) {
            BUMP_UAB(vk12_prop, WRAPPER_D3D_BINDLESS_LIMIT);
            wrapper_keep_real_ubo_limits(pdevice,
               &vk12_prop->maxPerStageDescriptorUpdateAfterBindUniformBuffers,
               &vk12_prop->maxDescriptorSetUpdateAfterBindUniformBuffers);
         }
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES:
      {
         if (is_d3d) {
            VkPhysicalDeviceDescriptorIndexingProperties *di =
               (VkPhysicalDeviceDescriptorIndexingProperties *)prop;
            BUMP_UAB(di, WRAPPER_D3D_BINDLESS_LIMIT);
            wrapper_keep_real_ubo_limits(pdevice,
               &di->maxPerStageDescriptorUpdateAfterBindUniformBuffers,
               &di->maxDescriptorSetUpdateAfterBindUniformBuffers);
         }
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES:
      {
         VkPhysicalDeviceVulkan13Properties *vk13_prop =
              (VkPhysicalDeviceVulkan13Properties *)prop;
         vk13_prop->storageTexelBufferOffsetAlignmentBytes = 1;
         vk13_prop->uniformTexelBufferOffsetAlignmentBytes = 1;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES:
      {
         VkPhysicalDeviceSubgroupProperties *subgroup_prop =
              (VkPhysicalDeviceSubgroupProperties *)prop;
         if (pdevice->keep_subgroup_mask) {
            subgroup_prop->supportedOperations = 0;
            subgroup_prop->supportedStages = 0;
         }
         break;
      }
      default:
         break;
      }
   }
}

static void
wrapper_diag_bcn_answer(int slot, const char *what, VkFormat format)
{
   static uint32_t seen[4];
   unsigned bit = (unsigned)format - VK_FORMAT_BC1_RGB_UNORM_BLOCK;
   if (!wrapper_diag_on() || bit >= 16)
      return;
   uint32_t m = 1u << bit;
   if (__atomic_fetch_or(&seen[slot], m, __ATOMIC_RELAXED) & m)
      return;
   wrapper_diag_append("[FMT] %s fmt=%d answered by BCn emulation\n", what, format);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_GetPhysicalDeviceImageFormatProperties(VkPhysicalDevice physicalDevice,
	                                           VkFormat format,
	                                           VkImageType type,
	                                           VkImageTiling tiling,
	                                           VkImageUsageFlags usage,
	                                           VkImageCreateFlags flags,
	                                           VkImageFormatProperties *pImageFormatProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
  
   switch(format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:                                    
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      if (bcn_is_native(pdevice, format))
         break;
             
      if (pdevice->emulate_bcn < 1)
         break;

      if (pdevice->emulate_bcn > 1 && tiling != VK_IMAGE_TILING_OPTIMAL)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      
      if (type & VK_IMAGE_TYPE_1D) {
         pImageFormatProperties->maxExtent.width = pdevice->properties2.properties.limits.maxImageDimension1D;
         pImageFormatProperties->maxExtent.height = 1;
         pImageFormatProperties->maxExtent.depth = 1;
      }
      if (type & VK_IMAGE_TYPE_2D) {
         if (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) {
            pImageFormatProperties->maxExtent.width = pdevice->properties2.properties.limits.maxImageDimensionCube;
            pImageFormatProperties->maxExtent.height = pdevice->properties2.properties.limits.maxImageDimensionCube;
         }
         else {
            pImageFormatProperties->maxExtent.width = pdevice->properties2.properties.limits.maxImageDimension2D;
            pImageFormatProperties->maxExtent.height = pdevice->properties2.properties.limits.maxImageDimension2D;
         }
         pImageFormatProperties->maxExtent.depth = 1;
      }
      if (type & VK_IMAGE_TYPE_3D) {
         pImageFormatProperties->maxExtent.width = pdevice->properties2.properties.limits.maxImageDimension3D;
         pImageFormatProperties->maxExtent.height = pdevice->properties2.properties.limits.maxImageDimension3D;
         pImageFormatProperties->maxExtent.depth = pdevice->properties2.properties.limits.maxImageDimension3D;
      }
      if (tiling & VK_IMAGE_TILING_LINEAR ||
             tiling & VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ||
             flags & VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)
             pImageFormatProperties->maxMipLevels = 1;
      else 
         pImageFormatProperties->maxMipLevels = log2(
            pImageFormatProperties->maxExtent.width > pImageFormatProperties->maxExtent.height ? pImageFormatProperties->maxExtent.width :  pImageFormatProperties->maxExtent.height 	
         );
    
      if (tiling & VK_IMAGE_TILING_LINEAR ||
            ((tiling & VK_IMAGE_TILING_OPTIMAL) && type & VK_IMAGE_TYPE_3D))
         pImageFormatProperties->maxArrayLayers = 1;
      else
         pImageFormatProperties->maxArrayLayers = pdevice->properties2.properties.limits.maxImageArrayLayers;
      // We do not handle any case here for now
      pImageFormatProperties->sampleCounts = VK_SAMPLE_COUNT_1_BIT;      
      pImageFormatProperties->maxResourceSize = 562949953421312;
      wrapper_diag_bcn_answer(0, "ImageFormatProperties", format);
      return VK_SUCCESS;
   default:
      break;
   }
  
   return pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties(pdevice->dispatch_handle, 
      format, type, tiling, usage, flags, pImageFormatProperties);  
}	                                           

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_GetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice physicalDevice,
                                                const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
                                                VkImageFormatProperties2* pImageFormatProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
  
   switch(pImageFormatInfo->format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:                                    
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      if (bcn_is_native(pdevice, pImageFormatInfo->format))
         break;
         
      if (pdevice->emulate_bcn < 1)
         break;

      if (pdevice->emulate_bcn > 1 && pImageFormatInfo->tiling != VK_IMAGE_TILING_OPTIMAL)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      
      if (pImageFormatInfo->type & VK_IMAGE_TYPE_1D) {
         pImageFormatProperties->imageFormatProperties.maxExtent.width = pdevice->properties2.properties.limits.maxImageDimension1D;
         pImageFormatProperties->imageFormatProperties.maxExtent.height = 1;
         pImageFormatProperties->imageFormatProperties.maxExtent.depth = 1;
      }
      if (pImageFormatInfo->type & VK_IMAGE_TYPE_2D) {
         if (pImageFormatInfo->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) {
            pImageFormatProperties->imageFormatProperties.maxExtent.width = pdevice->properties2.properties.limits.maxImageDimensionCube;
            pImageFormatProperties->imageFormatProperties.maxExtent.height = pdevice->properties2.properties.limits.maxImageDimensionCube;
         }
         else {
            pImageFormatProperties->imageFormatProperties.maxExtent.width = pdevice->properties2.properties.limits.maxImageDimension2D;
            pImageFormatProperties->imageFormatProperties.maxExtent.height = pdevice->properties2.properties.limits.maxImageDimension2D;
         }
         pImageFormatProperties->imageFormatProperties.maxExtent.depth = 1;
      }
      if (pImageFormatInfo->type & VK_IMAGE_TYPE_3D) {
         pImageFormatProperties->imageFormatProperties.maxExtent.width = pdevice->properties2.properties.limits.maxImageDimension3D;
         pImageFormatProperties->imageFormatProperties.maxExtent.height = pdevice->properties2.properties.limits.maxImageDimension3D;
         pImageFormatProperties->imageFormatProperties.maxExtent.depth = pdevice->properties2.properties.limits.maxImageDimension3D;
      }
      // We do not handle the case where vkPhysicalDeviceImageFormatInfo pNext has
      // a handleType which does not require mipMaps
      if (pImageFormatInfo->tiling & VK_IMAGE_TILING_LINEAR ||
             pImageFormatInfo->tiling & VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ||
             pImageFormatInfo->flags & VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)
             pImageFormatProperties->imageFormatProperties.maxMipLevels = 1;
      else 
         pImageFormatProperties->imageFormatProperties.maxMipLevels = log2(
            pImageFormatProperties->imageFormatProperties.maxExtent.width > pImageFormatProperties->imageFormatProperties.maxExtent.height ? pImageFormatProperties->imageFormatProperties.maxExtent.width :  pImageFormatProperties->imageFormatProperties.maxExtent.height 	
         );
    
      if (pImageFormatInfo->tiling & VK_IMAGE_TILING_LINEAR ||
            ((pImageFormatInfo->tiling & VK_IMAGE_TILING_OPTIMAL) && pImageFormatInfo->type & VK_IMAGE_TYPE_3D))
         pImageFormatProperties->imageFormatProperties.maxArrayLayers = 1;
      else
         pImageFormatProperties->imageFormatProperties.maxArrayLayers = pdevice->properties2.properties.limits.maxImageArrayLayers;
      // We do not handle any case here for now
      pImageFormatProperties->imageFormatProperties.sampleCounts = VK_SAMPLE_COUNT_1_BIT;      
      pImageFormatProperties->imageFormatProperties.maxResourceSize = 562949953421312;
      wrapper_diag_bcn_answer(1, "ImageFormatProperties2", pImageFormatInfo->format);
      return VK_SUCCESS;
   default:
      break;
   }
  
   return pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties2(pdevice->dispatch_handle,
      pImageFormatInfo, pImageFormatProperties);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFormatProperties(VkPhysicalDevice physicalDevice,
                                            VkFormat format,
                                            VkFormatProperties* pFormatProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   
   switch (format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      if (bcn_is_native(pdevice, format))
         break;
         
      if (pdevice->emulate_bcn > 0) {
         memset(pFormatProperties, 0, sizeof(*pFormatProperties));
         pFormatProperties->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
         wrapper_diag_bcn_answer(2, "FormatProperties", format);
         return;
      }
      break;
   default:
      break;   
   }
   
   pdevice->dispatch_table.GetPhysicalDeviceFormatProperties(pdevice->dispatch_handle,
      format, pFormatProperties);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                           VkFormat format,
                                           VkFormatProperties2* pFormatProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);

   pdevice->dispatch_table.GetPhysicalDeviceFormatProperties2(pdevice->dispatch_handle,
      format, pFormatProperties);
   if (pdevice->properties2.properties.apiVersion < VK_API_VERSION_1_3 &&
       !pdevice->base_supported_extensions.KHR_format_feature_flags2)
      wrapper_format_properties3_from_legacy(pdevice, format, pFormatProperties);

   switch (format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      if (bcn_is_native(pdevice, format))
         break;

      if (pdevice->emulate_bcn > 0) {
         VkFormatFeatureFlags bc = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
         pFormatProperties->formatProperties.optimalTilingFeatures |= bc;
         wrapper_diag_bcn_answer(3, "FormatProperties2", format);

         VkBaseOutStructure *s = (VkBaseOutStructure *)pFormatProperties->pNext;
         while (s) {
            if (s->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3)
               ((VkFormatProperties3 *)s)->optimalTilingFeatures |= bc;
            s = s->pNext;
         }
      }
      break;
   default:
      break;
   }
}

static void
wrapper_report_coherent_memory_types(struct wrapper_physical_device *pdevice,
                                     VkPhysicalDeviceMemoryProperties *props)
{
   for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
      if (pdevice->coherent_memory_type[i] != i)
         props->memoryTypes[i].propertyFlags |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   }
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice physicalDevice,
										  VkPhysicalDeviceMemoryProperties *pMemoryProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);

   static int wrapper_vmem_max_size = -1;
   
   pdevice->dispatch_table.GetPhysicalDeviceMemoryProperties(
      pdevice->dispatch_handle, pMemoryProperties);

   if (wrapper_vmem_max_size == -1)
      wrapper_vmem_max_size = getenv("WRAPPER_VMEM_MAX_SIZE") ? atoi(getenv("WRAPPER_VMEM_MAX_SIZE")) : 0;

   if (wrapper_vmem_max_size > 0)
      pMemoryProperties->memoryHeaps[0].size = (VkDeviceSize)wrapper_vmem_max_size * 1048576;   

   wrapper_report_coherent_memory_types(pdevice, pMemoryProperties);
}

VKAPI_ATTR void VKAPI_CALL                                                                                      
wrapper_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                           VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);

   static int wrapper_vmem_max_size = -1;

   pdevice->dispatch_table.GetPhysicalDeviceMemoryProperties2(
      pdevice->dispatch_handle, pMemoryProperties);

   if (wrapper_vmem_max_size == -1)
      wrapper_vmem_max_size = getenv("WRAPPER_VMEM_MAX_SIZE") ? atoi(getenv("WRAPPER_VMEM_MAX_SIZE")) : 0;

   if (wrapper_vmem_max_size > 0)
      pMemoryProperties->memoryProperties.memoryHeaps[0].size = (VkDeviceSize)wrapper_vmem_max_size * 1048576;

   wrapper_report_coherent_memory_types(pdevice, &pMemoryProperties->memoryProperties);
}
