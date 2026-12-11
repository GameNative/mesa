#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "wrapper_private.h"
#include "wrapper_log.h"
#include "vk_util.h"
#include "util/hash_table.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

bool wrapper_trace_rendering;
static int32_t trace_budget;

/* Trace lines go to stderr like the WRAPPER_DIAG lines, and to the stderr
 * saved before WRAPPER_DIAG moved it into a diag file, so a trace needs no
 * other logging switch. */
static void
trace_write(const char *line, bool last)
{
   char buf[512];
   int len = snprintf(buf, sizeof(buf), "[trace]: %s%s\n", line,
                      last ? " (trace limit reached)" : "");
   if (len <= 0)
      return;
   if (len >= (int)sizeof(buf))
      len = sizeof(buf) - 1;
   ssize_t r = write(STDERR_FILENO, buf, len);
   if (wrapper_log_saved_stderr >= 0)
      r = write(wrapper_log_saved_stderr, buf, len);
   (void)r;
}

void
wrapper_trace_init(void)
{
   static bool done;
   if (done)
      return;
   done = true;
   const char *t = getenv("WRAPPER_TRACE");
   wrapper_trace_rendering = t && strstr(t, "rendering");
   trace_budget = debug_get_num_option("WRAPPER_TRACE_LINES", 300);
   if (wrapper_trace_rendering) {
      char line[64];
      snprintf(line, sizeof(line), "rendering trace on, %d lines", trace_budget);
      trace_write(line, false);
   }
}

void
wrapper_trace(const char *fmt, ...)
{
   if (p_atomic_read(&trace_budget) <= 0)
      return;
   int32_t left = p_atomic_dec_return(&trace_budget);
   if (left < 0)
      return;
   char line[448];
   va_list va;
   va_start(va, fmt);
   vsnprintf(line, sizeof(line), fmt, va);
   va_end(va);
   trace_write(line, left == 0);
}

void
wrapper_trace_pipeline(struct wrapper_device *device, VkPipeline pipeline,
                       const VkGraphicsPipelineCreateInfo *info)
{
   const VkPipelineRenderingCreateInfo *r =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);
   uint32_t samples = info->pMultisampleState
      ? info->pMultisampleState->rasterizationSamples : 0;
   if (r)
      wrapper_trace("pipeline %p colors=%u fmt0=%u fmt1=%u depth=%u stencil=%u samples=%u",
                    (void *)(uintptr_t)pipeline, r->colorAttachmentCount,
                    r->colorAttachmentCount > 0 ? r->pColorAttachmentFormats[0] : 0,
                    r->colorAttachmentCount > 1 ? r->pColorAttachmentFormats[1] : 0,
                    r->depthAttachmentFormat, r->stencilAttachmentFormat, samples);
   else
      wrapper_trace("pipeline %p render_pass=%p subpass=%u samples=%u",
                    (void *)(uintptr_t)pipeline, (void *)(uintptr_t)info->renderPass,
                    info->subpass, samples);
}

static void
trace_image_barrier(VkCommandBuffer cb, const char *kind, VkImage image,
                    VkImageLayout old_layout, VkImageLayout new_layout,
                    uint64_t src_stage, uint64_t dst_stage,
                    uint64_t src_access, uint64_t dst_access,
                    const VkImageSubresourceRange *range)
{
   wrapper_trace("%s cb=%p image=%p layout %u->%u stage %llx->%llx access %llx->%llx "
                 "aspect=%x mip=%u+%u layer=%u+%u",
                 kind, (void *)cb, (void *)(uintptr_t)image, old_layout, new_layout,
                 (unsigned long long)src_stage, (unsigned long long)dst_stage,
                 (unsigned long long)src_access, (unsigned long long)dst_access,
                 range->aspectMask, range->baseMipLevel, range->levelCount,
                 range->baseArrayLayer, range->layerCount);
}

void
wrapper_trace_barrier(VkCommandBuffer cb, VkPipelineStageFlags src_stage,
                      VkPipelineStageFlags dst_stage, uint32_t memory_count,
                      uint32_t buffer_count, uint32_t image_count,
                      const VkImageMemoryBarrier *images)
{
   wrapper_trace("barrier cb=%p stage %x->%x memory=%u buffer=%u image=%u",
                 (void *)cb, src_stage, dst_stage, memory_count, buffer_count, image_count);
   for (uint32_t i = 0; i < image_count; i++)
      trace_image_barrier(cb, "  image", images[i].image, images[i].oldLayout,
                          images[i].newLayout, src_stage, dst_stage,
                          images[i].srcAccessMask, images[i].dstAccessMask,
                          &images[i].subresourceRange);
}

void
wrapper_trace_barrier2(VkCommandBuffer cb, const VkDependencyInfo *dep)
{
   wrapper_trace("barrier2 cb=%p memory=%u buffer=%u image=%u flags=%x",
                 (void *)cb, dep->memoryBarrierCount, dep->bufferMemoryBarrierCount,
                 dep->imageMemoryBarrierCount, dep->dependencyFlags);
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      trace_image_barrier(cb, "  image", b->image, b->oldLayout, b->newLayout,
                          b->srcStageMask, b->dstStageMask, b->srcAccessMask,
                          b->dstAccessMask, &b->subresourceRange);
   }
}

static void
trace_attachment(struct wrapper_device *device, VkCommandBuffer cb, const char *name,
                 uint32_t index, const VkRenderingAttachmentInfo *a)
{
   if (!a)
      return;
   struct wrapper_image_view view = {0};
   simple_mtx_lock(&device->resource_mutex);
   struct wrapper_image_view *v =
      _mesa_hash_table_u64_search(device->image_view_table, (uint64_t)a->imageView);
   if (v)
      view = *v;
   simple_mtx_unlock(&device->resource_mutex);
   wrapper_trace("  %s%u cb=%p view=%p image=%p fmt=%u samples=%u layout=%u load=%d store=%d "
                 "clear=%08x,%08x,%08x,%08x resolve=%x view=%p layout=%u",
                 name, index, (void *)cb, (void *)(uintptr_t)a->imageView,
                 (void *)(uintptr_t)view.image, view.format, view.samples, a->imageLayout,
                 a->loadOp, a->storeOp, a->clearValue.color.uint32[0],
                 a->clearValue.color.uint32[1], a->clearValue.color.uint32[2],
                 a->clearValue.color.uint32[3], a->resolveMode,
                 (void *)(uintptr_t)a->resolveImageView, a->resolveImageLayout);
}

void
wrapper_trace_rendering_info(struct wrapper_device *device, VkCommandBuffer cb,
                             const VkRenderingInfo *info)
{
   wrapper_trace("rendering cb=%p flags=%x%s%s%s area=%d,%d %ux%u layers=%u view_mask=%x "
                 "colors=%u depth=%d stencil=%d driver=%s",
                 (void *)cb, info->flags,
                 info->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT ? " secondary" : "",
                 info->flags & VK_RENDERING_SUSPENDING_BIT ? " suspending" : "",
                 info->flags & VK_RENDERING_RESUMING_BIT ? " resuming" : "",
                 info->renderArea.offset.x, info->renderArea.offset.y,
                 info->renderArea.extent.width, info->renderArea.extent.height,
                 info->layerCount, info->viewMask, info->colorAttachmentCount,
                 info->pDepthAttachment != NULL, info->pStencilAttachment != NULL,
                 device->dispatch_table.CmdBeginRendering ? "native" : "lowered");
   for (uint32_t i = 0; i < info->colorAttachmentCount; i++)
      trace_attachment(device, cb, "color", i, &info->pColorAttachments[i]);
   trace_attachment(device, cb, "depth", 0, info->pDepthAttachment);
   trace_attachment(device, cb, "stencil", 0, info->pStencilAttachment);
}
