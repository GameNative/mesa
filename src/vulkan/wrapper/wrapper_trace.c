#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include "wrapper_private.h"
#include "wrapper_log.h"
#include "vk_util.h"
#include "util/hash_table.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

bool wrapper_trace_rendering;
bool wrapper_trace_pipelines;
static bool trace_all_pipelines;
static const char *dump_spirv_dir;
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
   wrapper_trace_pipelines = t && strstr(t, "pipelines");
   trace_all_pipelines = t && strstr(t, "pipelines-all");
   dump_spirv_dir = getenv("WRAPPER_DUMP_SPIRV");
   if (dump_spirv_dir && !*dump_spirv_dir)
      dump_spirv_dir = NULL;
   trace_budget = debug_get_num_option("WRAPPER_TRACE_LINES", 300);
   if (wrapper_trace_pipelines) {
      char line[64];
      snprintf(line, sizeof(line), "pipeline trace on, %d lines", trace_budget);
      trace_write(line, false);
   }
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

/* Appends to a fixed buffer, keeping it terminated when it runs out. */
static void
cat(char *buf, size_t size, const char *fmt, ...)
{
   size_t len = strlen(buf);
   if (len + 1 >= size)
      return;
   va_list va;
   va_start(va, fmt);
   vsnprintf(buf + len, size - len, fmt, va);
   va_end(va);
}

static const char *
stage_name(VkShaderStageFlagBits stage)
{
   switch (stage) {
   case VK_SHADER_STAGE_VERTEX_BIT: return "vs";
   case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: return "tcs";
   case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: return "tes";
   case VK_SHADER_STAGE_GEOMETRY_BIT: return "gs";
   case VK_SHADER_STAGE_FRAGMENT_BIT: return "fs";
   default: return "other";
   }
}

static const char *
builtin_name(uint32_t b)
{
   switch (b) {
   case 0: return "Position";
   case 1: return "PointSize";
   case 3: return "Clip";
   case 4: return "Cull";
   case 7: return "PrimId";
   case 8: return "InvocId";
   case 9: return "Layer";
   case 10: return "ViewportIdx";
   case 11: return "TessOuter";
   case 12: return "TessInner";
   case 13: return "TessCoord";
   case 14: return "PatchVerts";
   case 15: return "FragCoord";
   case 42: return "VertexIdx";
   case 43: return "InstanceIdx";
   case 4424: return "BaseVertex";
   case 4425: return "BaseInstance";
   default: return NULL;
   }
}

static const char *
storage_name(uint32_t sc)
{
   switch (sc) {
   case 1: return "in";
   case 3: return "out";
   case 9: return "push";
   default: return "other";
   }
}

/* Two lines per stage: header (size, hash, version, capabilities, execution
 * modes) and interface (built-ins with storage class and shape). */
static void
trace_spirv(const char *stage, const uint32_t *code, size_t size)
{
   size_t words = size / 4;
   if (words < 5) {
      wrapper_trace("  %s: %zu bytes, not SPIR-V", stage, size);
      return;
   }
   uint64_t hash = 0xcbf29ce484222325ull;
   for (size_t i = 0; i < words; i++)
      hash = (hash ^ code[i]) * 0x100000001b3ull;

   char head[400] = "", io[400] = "";
   cat(head, sizeof(head), "  %s: %zu bytes hash %016llx spirv 1.%u caps", stage, size,
       (unsigned long long)hash, (code[1] >> 8) & 0xff);
   cat(io, sizeof(io), "  %s io:", stage);

   /* id -> (storage class, pointee) and array ids, for the built-in shapes */
   uint32_t bound = code[3] < (1u << 22) ? code[3] : 0;
   uint32_t *ptr_sc = calloc(bound + 1, sizeof(uint32_t));
   uint32_t *ptr_to = calloc(bound + 1, sizeof(uint32_t));
   uint32_t *var_type = calloc(bound + 1, sizeof(uint32_t));
   uint8_t *is_array = calloc(bound + 1, 1);
   if (!ptr_sc || !ptr_to || !var_type || !is_array)
      bound = 0;

   for (int pass = 0; pass < 2; pass++) {
      for (size_t i = 5; i < words;) {
         uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
         if (!len || i + len > words)
            break;
         const uint32_t *w = &code[i];
         if (pass == 0) {
            if (op == 17 && len >= 2)
               cat(head, sizeof(head), " %u", w[1]);
            if (op == 32 && len == 4 && w[1] < bound) {
               ptr_sc[w[1]] = w[2];
               ptr_to[w[1]] = w[3];
            }
            if ((op == 28 || op == 29) && len >= 3 && w[1] < bound)
               is_array[w[1]] = 1;
            if (op == 59 && len >= 4 && w[2] < bound)
               var_type[w[2]] = w[1];
            if (op == 59 && len >= 4 && w[3] == 9)
               cat(io, sizeof(io), " push-constant-block");
         } else {
            if (op == 15 && len >= 3)
               cat(head, sizeof(head), " model %u modes", w[1]);
            if (op == 16 && len >= 3)
               cat(head, sizeof(head), len > 3 ? " %u=%u" : " %u", w[2], len > 3 ? w[3] : 0);
            if (op == 71 && len == 4 && w[2] == 11 && w[1] < bound) {
               uint32_t t = var_type[w[1]];
               const char *n = builtin_name(w[3]);
               if (n)
                  cat(io, sizeof(io), " %s:%s%s", storage_name(t < bound ? ptr_sc[t] : 0), n,
                      t < bound && ptr_to[t] < bound && is_array[ptr_to[t]] ? "[]" : "");
               else
                  cat(io, sizeof(io), " %s:%u", storage_name(t < bound ? ptr_sc[t] : 0), w[3]);
            }
            if (op == 72 && len >= 5 && w[3] == 11) {
               const char *n = builtin_name(w[4]);
               if (n)
                  cat(io, sizeof(io), " block%u.%s", w[1], n);
               else
                  cat(io, sizeof(io), " block%u.%u", w[1], w[4]);
            }
         }
         i += len;
      }
   }
   free(ptr_sc);
   free(ptr_to);
   free(var_type);
   free(is_array);
   wrapper_trace("%s", head);
   wrapper_trace("%s", io);

   if (dump_spirv_dir) {
      char path[512];
      snprintf(path, sizeof(path), "%s/%s-%016llx.spv", dump_spirv_dir, stage,
               (unsigned long long)hash);
      int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
      if (fd >= 0) {
         ssize_t r = write(fd, code, size);
         (void)r;
         close(fd);
      }
   }
}

void
wrapper_trace_pipeline_create(struct wrapper_device *device,
                              const VkGraphicsPipelineCreateInfo *info, bool variants)
{
   bool interesting = trace_all_pipelines;
   for (uint32_t i = 0; i < info->stageCount; i++)
      interesting |= (info->pStages[i].stage & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                                                VK_SHADER_STAGE_GEOMETRY_BIT)) != 0;
   if (!interesting)
      return;

   char line[400] = "";
   cat(line, sizeof(line), "create pipeline stages");
   for (uint32_t i = 0; i < info->stageCount; i++)
      cat(line, sizeof(line), " %s", stage_name(info->pStages[i].stage));
   cat(line, sizeof(line), " flags 0x%x layout %p%s next", info->flags,
       (void *)(uintptr_t)info->layout, variants ? " (state variants)" : "");
   vk_foreach_struct_const(ext, info->pNext)
      cat(line, sizeof(line), " %d", ext->sType);
   wrapper_trace("%s", line);

   line[0] = 0;
   cat(line, sizeof(line), "  state topology %d",
       info->pInputAssemblyState ? (int)info->pInputAssemblyState->topology : -1);
   if (info->pTessellationState) {
      cat(line, sizeof(line), " patch %u", info->pTessellationState->patchControlPoints);
      const VkPipelineTessellationDomainOriginStateCreateInfo *origin =
         vk_find_struct_const(info->pTessellationState->pNext,
                              PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO);
      if (origin)
         cat(line, sizeof(line), " origin %d", origin->domainOrigin);
   }
   if (info->pRasterizationState) {
      cat(line, sizeof(line), " clamp %u discard %u", info->pRasterizationState->depthClampEnable,
          info->pRasterizationState->rasterizerDiscardEnable);
      vk_foreach_struct_const(ext, info->pRasterizationState->pNext)
         cat(line, sizeof(line), " rs-next %d", ext->sType);
   }
   cat(line, sizeof(line), " dynamic");
   if (info->pDynamicState)
      for (uint32_t i = 0; i < info->pDynamicState->dynamicStateCount; i++)
         cat(line, sizeof(line), " %d", info->pDynamicState->pDynamicStates[i]);
   wrapper_trace("%s", line);

   for (uint32_t i = 0; i < info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *st = &info->pStages[i];
      const char *name = stage_name(st->stage);
      line[0] = 0;
      cat(line, sizeof(line), "  %s entry %s", name, st->pName ? st->pName : "?");
      vk_foreach_struct_const(ext, st->pNext)
         cat(line, sizeof(line), " next %d", ext->sType);
      if (st->pSpecializationInfo)
         cat(line, sizeof(line), " spec %u", st->pSpecializationInfo->mapEntryCount);
      wrapper_trace("%s", line);

      const VkShaderModuleCreateInfo *inline_info =
         vk_find_struct_const(st->pNext, SHADER_MODULE_CREATE_INFO);
      size_t size = 0;
      uint32_t *code = st->module != VK_NULL_HANDLE
         ? wrapper_stride_module_code(device, st->module, &size) : NULL;
      if (code)
         trace_spirv(name, code, size);
      else if (inline_info)
         trace_spirv(name, inline_info->pCode, inline_info->codeSize);
      else
         wrapper_trace("  %s: no code recorded", name);
      free(code);
   }
}

/* The rendering trace budget is exhausted during startup. Keep just these
 * paired records independent of it, including when buffers are reused. */
uint32_t
wrapper_trace_end_enter(VkCommandBuffer cb, const struct wrapper_command_buffer *wcb)
{
   static uint32_t serial;
   uint32_t id = p_atomic_inc_return(&serial);
   char line[192];
   snprintf(line, sizeof(line),
            "EndCB enter id=%u cb=%p driver=%p secondary=%d renderingScopes=%u dispatches=%u",
            id, (void *)cb, (void *)wcb->dispatch_handle, wcb->secondary,
            wcb->trace_render_passes, wcb->trace_dispatches);
   trace_write(line, false);
   return id;
}

void
wrapper_trace_end_return(uint32_t id, VkCommandBuffer cb, VkResult result)
{
   char line[112];
   snprintf(line, sizeof(line), "EndCB return id=%u cb=%p result=%d",
            id, (void *)cb, (int)result);
   trace_write(line, false);
}
