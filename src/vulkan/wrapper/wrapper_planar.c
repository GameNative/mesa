#include "wrapper_private.h"
#include "wrapper_log.h"
#include "vk_util.h"
#include "util/u_math.h"

/* NV12 images on drivers that refuse them with
 * VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, which DXVK sets on all of them. The
 * flag only matters for usages the format itself lacks:
 *  - without such a usage the driver gets the image without the flag;
 *  - with one (color attachment, storage) the image is a luma image, whose
 *    handle the application holds, and a half-size chroma image in
 *    wrapper_image::chroma, both in the application's one allocation. */

static const struct {
   VkFormat format;
   VkFormat planes[2];
} planar_formats[] = {
   { VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
     { VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM } },
};

int wrapper_planar_images;

static int
planar_index(VkFormat format)
{
   for (unsigned i = 0; i < ARRAY_SIZE(planar_formats); i++)
      if (planar_formats[i].format == format)
         return i;
   return -1;
}

void
wrapper_planar_probe(struct wrapper_physical_device *pdevice)
{
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   pdevice->planar_no_extended_usage = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(planar_formats); i++) {
      VkImageFormatProperties props;
#define SUPPORTED(flags) \
   (pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties( \
      pdevice->dispatch_handle, planar_formats[i].format, VK_IMAGE_TYPE_2D, \
      VK_IMAGE_TILING_OPTIMAL, usage, flags, &props) == VK_SUCCESS)
      if (!SUPPORTED(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) &&
          SUPPORTED(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))
         pdevice->planar_no_extended_usage |= 1u << i;
#undef SUPPORTED
   }
   if (pdevice->planar_no_extended_usage)
      WRAPPER_LOG(info, "Lowering EXTENDED_USAGE on 2-plane formats, mask 0x%x",
                  pdevice->planar_no_extended_usage);
}

bool
wrapper_planar_wants(const struct wrapper_physical_device *pdevice, VkFormat format,
                     VkImageCreateFlags flags)
{
   if (!pdevice->planar_no_extended_usage || !(flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT))
      return false;
   int i = planar_index(format);
   return i >= 0 && (pdevice->planar_no_extended_usage & (1u << i));
}

static VkImageCreateFlags
planar_plane_flags(VkImageCreateFlags flags)
{
   return (flags & ~VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
}

static bool
planar_can_split(VkImageType type, VkImageCreateFlags flags)
{
   return type == VK_IMAGE_TYPE_2D &&
          !(flags & (VK_IMAGE_CREATE_DISJOINT_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                     VK_IMAGE_CREATE_PROTECTED_BIT));
}

VkResult
wrapper_planar_format_properties(struct wrapper_physical_device *pdevice,
                                 const VkPhysicalDeviceImageFormatInfo2 *info,
                                 VkImageFormatProperties2 *props)
{
   VkPhysicalDeviceImageFormatInfo2 plane = *info;
   plane.flags &= ~VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
   VkResult result = pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties2(
      pdevice->dispatch_handle, &plane, props);
   const VkPhysicalDeviceExternalImageFormatInfo *external =
      vk_find_struct_const(info->pNext, PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   if (result != VK_ERROR_FORMAT_NOT_SUPPORTED || (external && external->handleType) ||
       !planar_can_split(info->type, info->flags))
      return result;

   VkImageFormatProperties min = { 0 };
   plane.flags = planar_plane_flags(info->flags);
   plane.pNext = NULL;
   for (unsigned i = 0; i < 2; i++) {
      plane.format = planar_formats[planar_index(info->format)].planes[i];
      result = pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties2(
         pdevice->dispatch_handle, &plane, props);
      if (result != VK_SUCCESS)
         break;
      const VkImageFormatProperties *p = &props->imageFormatProperties;
      if (i == 0) {
         min = *p;
      } else {
         min.maxExtent.width = MIN2(min.maxExtent.width, p->maxExtent.width);
         min.maxExtent.height = MIN2(min.maxExtent.height, p->maxExtent.height);
         min.maxResourceSize = MIN2(min.maxResourceSize, p->maxResourceSize);
      }
   }
   if (result == VK_SUCCESS) {
      min.maxMipLevels = 1;
      min.maxArrayLayers = 1;
      min.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   } else {
      memset(&min, 0, sizeof(min));
   }
   props->imageFormatProperties = min;
   return result;
}

/* Whether the driver takes the image once EXTENDED_USAGE is dropped. Images
 * that cannot be split go to the driver as well, for its own error. */
bool
wrapper_planar_is_native(struct wrapper_physical_device *pdevice, const VkImageCreateInfo *info)
{
   VkImageFormatProperties props;
   const VkExternalMemoryImageCreateInfo *external =
      vk_find_struct_const(info->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
   if ((external && external->handleTypes) || info->mipLevels > 1 || info->arrayLayers > 1 ||
       info->samples != VK_SAMPLE_COUNT_1_BIT || !planar_can_split(info->imageType, info->flags))
      return true;
   return pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties(
      pdevice->dispatch_handle, info->format, info->imageType, info->tiling, info->usage,
      info->flags & ~VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, &props) == VK_SUCCESS;
}

VkResult
wrapper_planar_create(struct wrapper_device *device, const VkImageCreateInfo *info,
                      const VkAllocationCallbacks *alloc, VkImage planes[2],
                      VkDeviceSize *chroma_offset, VkMemoryRequirements *reqs)
{
   VkMemoryRequirements r[2];
   for (unsigned i = 0; i < 2; i++) {
      VkImageCreateInfo ci = *info;
      ci.pNext = NULL;
      ci.flags = planar_plane_flags(info->flags);
      ci.format = planar_formats[planar_index(info->format)].planes[i];
      if (i) {
         ci.extent.width = DIV_ROUND_UP(info->extent.width, 2);
         ci.extent.height = DIV_ROUND_UP(info->extent.height, 2);
      }
      VkResult result = device->dispatch_table.CreateImage(device->dispatch_handle, &ci, alloc,
                                                           &planes[i]);
      if (result != VK_SUCCESS) {
         if (i)
            device->dispatch_table.DestroyImage(device->dispatch_handle, planes[0], alloc);
         return result;
      }
      device->dispatch_table.GetImageMemoryRequirements(device->dispatch_handle, planes[i], &r[i]);
   }
   *chroma_offset = align64(r[0].size, r[1].alignment);
   reqs->size = *chroma_offset + r[1].size;
   reqs->alignment = MAX2(r[0].alignment, r[1].alignment);
   reqs->memoryTypeBits = r[0].memoryTypeBits & r[1].memoryTypeBits;
   return VK_SUCCESS;
}

struct wrapper_image *
wrapper_planar_image(struct wrapper_device *device, VkImage image)
{
   if (!__atomic_load_n(&wrapper_planar_images, __ATOMIC_RELAXED))
      return NULL;
   struct wrapper_image *wi = get_wrapper_image_from_handle(device, image);
   return wi && wi->chroma ? wi : NULL;
}

VkImage
wrapper_planar_select(const struct wrapper_image *wi, VkImageAspectFlags *aspect)
{
   bool chroma = *aspect & VK_IMAGE_ASPECT_PLANE_1_BIT;
   *aspect = VK_IMAGE_ASPECT_COLOR_BIT;
   return chroma ? wi->chroma : wi->dispatch_handle;
}

/* The barriers with one per plane for split images, or NULL when none of
 * them names one. Freed by the caller. */
#define PLANAR_BARRIERS(name, type) \
type * \
name(struct wrapper_device *device, const type *in, uint32_t *count) \
{ \
   uint32_t first = 0, n = 0; \
   while (first < *count && !wrapper_planar_image(device, in[first].image)) \
      first++; \
   if (first == *count) \
      return NULL; \
   type *out = malloc(2 * *count * sizeof(*out)); \
   if (!out) \
      return NULL; \
   for (uint32_t i = 0; i < *count; i++) { \
      struct wrapper_image *wi = wrapper_planar_image(device, in[i].image); \
      VkImageAspectFlags aspects = in[i].subresourceRange.aspectMask; \
      if (!wi) { \
         out[n++] = in[i]; \
         continue; \
      } \
      if (aspects & VK_IMAGE_ASPECT_COLOR_BIT) \
         aspects = VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT; \
      u_foreach_bit(b, aspects) { \
         VkImageAspectFlags aspect = 1u << b; \
         out[n] = in[i]; \
         out[n].image = wrapper_planar_select(wi, &aspect); \
         out[n++].subresourceRange.aspectMask = aspect; \
      } \
   } \
   *count = n; \
   return out; \
}

PLANAR_BARRIERS(wrapper_planar_barriers, VkImageMemoryBarrier)
PLANAR_BARRIERS(wrapper_planar_barriers2, VkImageMemoryBarrier2)

void
wrapper_planar_copy_image(struct wrapper_command_buffer *wcb, VkImage src,
                          VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout,
                          const VkImageCopy *region)
{
   struct wrapper_image *s = wrapper_planar_image(wcb->device, src);
   struct wrapper_image *d = wrapper_planar_image(wcb->device, dst);
   VkImageCopy r = *region;
   if (s)
      src = wrapper_planar_select(s, &r.srcSubresource.aspectMask);
   if (d)
      dst = wrapper_planar_select(d, &r.dstSubresource.aspectMask);
   wcb->device->dispatch_table.CmdCopyImage(wcb->dispatch_handle, src, src_layout, dst,
                                            dst_layout, 1, &r);
}

void
wrapper_planar_copy_buffer(struct wrapper_command_buffer *wcb, const struct wrapper_image *wi,
                           VkImageLayout layout, VkBuffer buffer,
                           const VkBufferImageCopy *region, bool to_image)
{
   VkBufferImageCopy r = *region;
   VkImage image = wrapper_planar_select(wi, &r.imageSubresource.aspectMask);
   if (to_image)
      wcb->device->dispatch_table.CmdCopyBufferToImage(wcb->dispatch_handle, buffer, image,
                                                       layout, 1, &r);
   else
      wcb->device->dispatch_table.CmdCopyImageToBuffer(wcb->dispatch_handle, image, layout,
                                                       buffer, 1, &r);
}
