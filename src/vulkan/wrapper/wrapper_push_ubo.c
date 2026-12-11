/* Push constants past the driver's maxPushConstantsSize.
 *
 * A pipeline layout whose push constant ranges fit the driver stays native.
 * Otherwise the driver gets the layout without push constant ranges and with
 * an extra set 0 holding one dynamic uniform buffer; the application's sets
 * move up by one. Shaders of such pipelines read the push constant block from
 * that uniform buffer (same member offsets), and every draw or dispatch with
 * new push constant data uploads the 256 bytes to a per-command-buffer host
 * buffer and binds it with a dynamic offset.
 *
 * All emulated layouts share the set 0 layout and have no push constant
 * ranges, so they are compatible for set 0: rebinding set 0 over a set 0
 * bound with any emulated layout disturbs nothing. Binding it over a set 0
 * bound with a native layout disturbs every higher set, so set 0 is bound
 * before the application binds or pushes sets with an emulated layout, and
 * only rebound later while it is still ours. Uniform block member offsets
 * are the push constant ones, which needs scalarBlockLayout or
 * uniformBufferStandardLayout; DXVK enables both. */

#include <string.h>

#include "wrapper_private.h"
#include "wrapper_log.h"
#include "vk_util.h"
#include "util/hash_table.h"
#include "util/u_math.h"

#define PC_SIZE 256
#define PC_CHUNK_SIZE (256 * 1024)
/* Free chunks the device keeps for reuse past what is in use. */
#define PC_FREE_MAX 16

struct wrapper_pc_chunk {
   VkBuffer buffer;
   VkDeviceMemory memory;
   uint8_t *map;
   VkDescriptorPool pool;
   VkDescriptorSet set;
};

static int pc_marker;

void
wrapper_push_ubo_init(struct wrapper_device *device)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   if (dt->CreateDescriptorSetLayout(device->dispatch_handle, &info, NULL,
                                     &device->pc_set_layout) != VK_SUCCESS) {
      WRAPPER_LOG(error, "Push constant emulation off: no set layout");
      device->emulate_push_constants = false;
      return;
   }
   simple_mtx_init(&device->pc_mutex, mtx_plain);
   device->pc_layout_table = _mesa_hash_table_u64_create(NULL);
   device->pc_pipeline_table = _mesa_hash_table_u64_create(NULL);
}

static void pc_chunk_destroy(struct wrapper_device *device, struct wrapper_pc_chunk *c);

void
wrapper_push_ubo_finish(struct wrapper_device *device)
{
   if (!device->pc_layout_table)
      return;
   for (uint32_t i = 0; i < device->pc_free_count; i++) {
      pc_chunk_destroy(device, device->pc_free[i]);
      free(device->pc_free[i]);
   }
   free(device->pc_free);
   device->dispatch_table.DestroyDescriptorSetLayout(device->dispatch_handle,
                                                     device->pc_set_layout, NULL);
   _mesa_hash_table_u64_destroy(device->pc_layout_table);
   _mesa_hash_table_u64_destroy(device->pc_pipeline_table);
   simple_mtx_destroy(&device->pc_mutex);
   device->pc_layout_table = NULL;
}

bool
wrapper_push_ubo_create_pipeline_layout(struct wrapper_device *device,
                                        const VkPipelineLayoutCreateInfo *info,
                                        const VkAllocationCallbacks *alloc,
                                        VkPipelineLayout *out, VkResult *result)
{
   const VkPhysicalDeviceLimits *limits = &device->physical->properties2.properties.limits;
   uint32_t end = 0;
   for (uint32_t i = 0; i < info->pushConstantRangeCount; i++)
      end = MAX2(end, info->pPushConstantRanges[i].offset + info->pPushConstantRanges[i].size);
   if (end <= limits->maxPushConstantsSize)
      return false;

   VkDescriptorSetLayout sets[32];
   if (info->setLayoutCount + 1 > ARRAY_SIZE(sets) ||
       (!device->fold_sets && info->setLayoutCount + 1 > limits->maxBoundDescriptorSets)) {
      static bool logged;
      if (!logged) {
         logged = true;
         WRAPPER_LOG(error, "Push constants: no free descriptor set for a %u-set layout, "
                     "bytes past %u are dropped", info->setLayoutCount,
                     limits->maxPushConstantsSize);
      }
      return false;
   }
   sets[0] = device->pc_set_layout;
   if (info->setLayoutCount)
      memcpy(&sets[1], info->pSetLayouts, info->setLayoutCount * sizeof(sets[0]));

   VkPipelineLayoutCreateInfo ci = *info;
   ci.setLayoutCount = info->setLayoutCount + 1;
   ci.pSetLayouts = sets;
   ci.pushConstantRangeCount = 0;
   ci.pPushConstantRanges = NULL;
   if (!device->fold_sets ||
       !wrapper_fold_create_pipeline_layout(device, &ci, alloc, out, result))
      *result = device->dispatch_table.CreatePipelineLayout(device->dispatch_handle, &ci,
                                                            alloc, out);
   if (*result == VK_SUCCESS) {
      simple_mtx_lock(&device->pc_mutex);
      _mesa_hash_table_u64_insert(device->pc_layout_table, (uint64_t)*out, &pc_marker);
      simple_mtx_unlock(&device->pc_mutex);
   }
   return true;
}

void
wrapper_push_ubo_destroy_pipeline_layout(struct wrapper_device *device, VkPipelineLayout layout)
{
   simple_mtx_lock(&device->pc_mutex);
   _mesa_hash_table_u64_remove(device->pc_layout_table, (uint64_t)layout);
   simple_mtx_unlock(&device->pc_mutex);
}

bool
wrapper_push_ubo_layout(struct wrapper_device *device, VkPipelineLayout layout)
{
   if (!device->emulate_push_constants || !layout)
      return false;
   simple_mtx_lock(&device->pc_mutex);
   bool found = _mesa_hash_table_u64_search(device->pc_layout_table, (uint64_t)layout);
   simple_mtx_unlock(&device->pc_mutex);
   return found;
}

uint32_t
wrapper_layout_set_index(struct wrapper_device *device, VkPipelineLayout layout, uint32_t set)
{
   if (wrapper_push_ubo_layout(device, layout))
      set++;
   if (device->fold_sets)
      set = wrapper_fold_set_index(device, layout, set);
   return set;
}

void
wrapper_push_ubo_note_pipeline(struct wrapper_device *device, VkPipeline pipeline,
                               VkPipelineLayout layout)
{
   if (!pipeline || !wrapper_push_ubo_layout(device, layout))
      return;
   simple_mtx_lock(&device->pc_mutex);
   _mesa_hash_table_u64_insert(device->pc_pipeline_table, (uint64_t)pipeline,
                               (void *)(uintptr_t)layout);
   simple_mtx_unlock(&device->pc_mutex);
}

void
wrapper_push_ubo_forget_pipeline(struct wrapper_device *device, VkPipeline pipeline)
{
   if (!device->emulate_push_constants || !pipeline)
      return;
   simple_mtx_lock(&device->pc_mutex);
   _mesa_hash_table_u64_remove(device->pc_pipeline_table, (uint64_t)pipeline);
   simple_mtx_unlock(&device->pc_mutex);
}

/* SPIR-V: the PushConstant storage class becomes Uniform, push constant
 * variables get DescriptorSet 0 / Binding 0 and every other DescriptorSet
 * decoration moves up by one. Returns a new module (it grows by the added
 * decorations). */
uint32_t *
wrapper_push_ubo_rewrite_spirv(const uint32_t *code, size_t words, size_t *out_words)
{
   enum {
      OP_TYPE_FORWARD_POINTER = 39, OP_TYPE_POINTER = 32, OP_VARIABLE = 59,
      OP_DECORATE = 71, SC_UNIFORM = 2, SC_PUSH_CONSTANT = 9, DEC_BINDING = 33,
      DEC_DESCRIPTOR_SET = 34,
   };
   if (words < 5 || code[0] != 0x07230203)
      return NULL;

   uint32_t vars[8];
   uint32_t var_count = 0;
   size_t insert_at = 0;
   for (size_t i = 5; i < words;) {
      uint32_t op = code[i] & 0xffff, n = code[i] >> 16;
      if (!n || i + n > words)
         return NULL;
      if (op == OP_VARIABLE && n >= 4 && code[i + 3] == SC_PUSH_CONSTANT) {
         if (var_count == ARRAY_SIZE(vars))
            return NULL;
         vars[var_count++] = code[i + 2];
      }
      /* Preamble, debug and annotation instructions come first; the added
       * decorations go right before the first type declaration. */
      bool head = op <= 8 || (op >= 10 && op <= 17) || (op >= 71 && op <= 75) ||
                  op == 330 || op == 331 || op == 332 || op == 5632 || op == 5633;
      if (!insert_at && !head)
         insert_at = i;
      i += n;
   }
   if (!insert_at)
      return NULL;

   size_t extra = (size_t)var_count * 8;
   uint32_t *out = malloc((words + extra) * sizeof(uint32_t));
   if (!out)
      return NULL;
   size_t o = 0;
   memcpy(out, code, 5 * sizeof(uint32_t));
   o = 5;
   for (size_t i = 5; i < words;) {
      uint32_t op = code[i] & 0xffff, n = code[i] >> 16;
      if (i == insert_at) {
         for (uint32_t v = 0; v < var_count; v++) {
            const uint32_t dec[8] = {
               (4u << 16) | OP_DECORATE, vars[v], DEC_DESCRIPTOR_SET, 0,
               (4u << 16) | OP_DECORATE, vars[v], DEC_BINDING, 0,
            };
            memcpy(&out[o], dec, sizeof(dec));
            o += 8;
         }
      }
      memcpy(&out[o], &code[i], n * sizeof(uint32_t));
      if (op == OP_DECORATE && n >= 4 && code[i + 2] == DEC_DESCRIPTOR_SET)
         out[o + 3]++;
      else if (op == OP_TYPE_POINTER && n >= 4 && code[i + 2] == SC_PUSH_CONSTANT)
         out[o + 2] = SC_UNIFORM;
      else if (op == OP_TYPE_FORWARD_POINTER && n >= 3 && code[i + 2] == SC_PUSH_CONSTANT)
         out[o + 2] = SC_UNIFORM;
      else if (op == OP_VARIABLE && n >= 4 && code[i + 3] == SC_PUSH_CONSTANT)
         out[o + 3] = SC_UNIFORM;
      o += n;
      i += n;
   }
   *out_words = o;
   return out;
}

void
wrapper_push_ubo_bind_pipeline(struct wrapper_command_buffer *wcb,
                               VkPipelineBindPoint bind_point, VkPipeline pipeline)
{
   struct wrapper_device *device = wcb->device;
   if (bind_point > VK_PIPELINE_BIND_POINT_COMPUTE)
      return;
   simple_mtx_lock(&device->pc_mutex);
   void *layout = _mesa_hash_table_u64_search(device->pc_pipeline_table, (uint64_t)pipeline);
   simple_mtx_unlock(&device->pc_mutex);
   wcb->pc_layout[bind_point] = (VkPipelineLayout)(uintptr_t)layout;
}

bool
wrapper_push_ubo_push(struct wrapper_command_buffer *wcb, VkPipelineLayout layout,
                      uint32_t offset, uint32_t size, const void *values)
{
   if (offset < PC_SIZE)
      memcpy(&wcb->pc_data[offset], values, MIN2(size, PC_SIZE - offset));
   wcb->pc_dirty = true;
   return wrapper_push_ubo_layout(wcb->device, layout);
}

static void
pc_chunk_destroy(struct wrapper_device *device, struct wrapper_pc_chunk *c)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   if (c->pool)
      dt->DestroyDescriptorPool(device->dispatch_handle, c->pool, NULL);
   if (c->buffer)
      dt->DestroyBuffer(device->dispatch_handle, c->buffer, NULL);
   if (c->memory)
      dt->FreeMemory(device->dispatch_handle, c->memory, NULL);
   memset(c, 0, sizeof(*c));
}

static bool
pc_chunk_create(struct wrapper_device *device, struct wrapper_pc_chunk *c)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   VkDevice dev = device->dispatch_handle;
   const VkPhysicalDeviceMemoryProperties *mp = &device->physical->memory_properties;
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

   memset(c, 0, sizeof(*c));
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = PC_CHUNK_SIZE,
      .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   if (dt->CreateBuffer(dev, &bci, NULL, &c->buffer) != VK_SUCCESS)
      goto fail;
   VkMemoryRequirements mr;
   dt->GetBufferMemoryRequirements(dev, c->buffer, &mr);
   uint32_t mt = UINT32_MAX;
   for (uint32_t i = 0; i < mp->memoryTypeCount && mt == UINT32_MAX; i++)
      if ((mr.memoryTypeBits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & want) == want)
         mt = i;
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mt,
   };
   void *map = NULL;
   if (mt == UINT32_MAX ||
       dt->AllocateMemory(dev, &mai, NULL, &c->memory) != VK_SUCCESS ||
       dt->BindBufferMemory(dev, c->buffer, c->memory, 0) != VK_SUCCESS ||
       dt->MapMemory(dev, c->memory, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS)
      goto fail;
   c->map = map;

   VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 };
   VkDescriptorPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &size,
   };
   if (dt->CreateDescriptorPool(dev, &pci, NULL, &c->pool) != VK_SUCCESS)
      goto fail;
   VkDescriptorSetAllocateInfo sai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = c->pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &device->pc_set_layout,
   };
   if (dt->AllocateDescriptorSets(dev, &sai, &c->set) != VK_SUCCESS)
      goto fail;
   VkDescriptorBufferInfo bi = { c->buffer, 0, PC_SIZE };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = c->set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = &bi,
   };
   dt->UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   return true;

fail:
   pc_chunk_destroy(device, c);
   return false;
}

/* A free chunk from the device, or a new one. */
static struct wrapper_pc_chunk *
pc_chunk_get(struct wrapper_device *device)
{
   struct wrapper_pc_chunk *c = NULL;
   simple_mtx_lock(&device->pc_mutex);
   if (device->pc_free_count)
      c = device->pc_free[--device->pc_free_count];
   simple_mtx_unlock(&device->pc_mutex);
   if (c)
      return c;
   c = malloc(sizeof(*c));
   if (c && !pc_chunk_create(device, c)) {
      free(c);
      c = NULL;
   }
   return c;
}

/* Gives the chunks of a command buffer that is not pending back to the
 * device. Only what is past PC_FREE_MAX is freed, so a steady stream of
 * command buffers reuses the same chunks. */
static void
pc_chunks_release(struct wrapper_command_buffer *wcb)
{
   struct wrapper_device *device = wcb->device;
   if (!wcb->pc_chunk_count)
      return;
   uint32_t kept = 0;
   simple_mtx_lock(&device->pc_mutex);
   uint32_t room = device->pc_free_count < PC_FREE_MAX ? PC_FREE_MAX - device->pc_free_count : 0;
   if (room) {
      struct wrapper_pc_chunk **list =
         realloc(device->pc_free, PC_FREE_MAX * sizeof(*list));
      if (list) {
         device->pc_free = list;
         kept = MIN2(room, wcb->pc_chunk_count);
         memcpy(&list[device->pc_free_count], wcb->pc_chunks, kept * sizeof(*list));
         device->pc_free_count += kept;
      }
   }
   simple_mtx_unlock(&device->pc_mutex);
   for (uint32_t i = kept; i < wcb->pc_chunk_count; i++) {
      pc_chunk_destroy(device, wcb->pc_chunks[i]);
      free(wcb->pc_chunks[i]);
   }
   wcb->pc_chunk_count = 0;
}

static bool
pc_alloc(struct wrapper_command_buffer *wcb, VkDescriptorSet *set, uint32_t *offset,
         uint8_t **ptr)
{
   struct wrapper_device *device = wcb->device;
   uint32_t align = MAX2(device->physical->properties2.properties.limits.minUniformBufferOffsetAlignment, 1);
   uint32_t stride = align_uintptr(PC_SIZE, align);

   if (!wcb->pc_chunk_count || wcb->pc_used + stride > PC_CHUNK_SIZE) {
      struct wrapper_pc_chunk **chunks =
         realloc(wcb->pc_chunks, (wcb->pc_chunk_count + 1) * sizeof(*chunks));
      if (!chunks)
         return false;
      wcb->pc_chunks = chunks;
      struct wrapper_pc_chunk *c = pc_chunk_get(device);
      if (!c)
         return false;
      chunks[wcb->pc_chunk_count++] = c;
      wcb->pc_used = 0;
   }
   struct wrapper_pc_chunk *c = wcb->pc_chunks[wcb->pc_chunk_count - 1];
   *set = c->set;
   *offset = wcb->pc_used;
   *ptr = c->map + wcb->pc_used;
   wcb->pc_used += stride;
   return true;
}

/* Uploads the push constants if they changed. On failure the previous upload,
 * if any, stays in wcb->pc_set. */
static bool
pc_upload(struct wrapper_command_buffer *wcb)
{
   if (!wcb->pc_dirty && wcb->pc_set)
      return true;
   uint8_t *ptr;
   VkDescriptorSet set;
   uint32_t offset;
   if (!pc_alloc(wcb, &set, &offset, &ptr)) {
      static bool logged;
      if (!logged) {
         logged = true;
         WRAPPER_LOG(error, "Push constants: out of upload memory, draws keep the previous "
                     "values or are skipped when there are none");
      }
      return false;
   }
   memcpy(ptr, wcb->pc_data, PC_SIZE);
   wcb->pc_set = set;
   wcb->pc_offset = offset;
   wcb->pc_dirty = false;
   wcb->pc_current = 0;
   return true;
}

/* Binds the latest upload as set 0. False when there has been none. */
static bool
pc_bind_set0(struct wrapper_command_buffer *wcb, unsigned bind_point, VkPipelineLayout layout)
{
   if (!pc_upload(wcb) && !wcb->pc_set)
      return false;
   wcb->device->dispatch_table.CmdBindDescriptorSets(wcb->dispatch_handle,
      (VkPipelineBindPoint)bind_point, layout, 0, 1, &wcb->pc_set, 1, &wcb->pc_offset);
   wcb->pc_owned |= 1u << bind_point;
   wcb->pc_current |= 1u << bind_point;
   return true;
}

/* Called before the application binds or pushes descriptor sets with
 * `layout` (bind_point -1: either). Returns whether the layout is emulated. */
bool
wrapper_push_ubo_bind_sets(struct wrapper_command_buffer *wcb, int bind_point,
                           VkPipelineLayout layout)
{
   bool emulated = wrapper_push_ubo_layout(wcb->device, layout);
   for (unsigned bp = 0; bp < 2; bp++) {
      if (bind_point >= 0 && bp != (unsigned)bind_point)
         continue;
      if (!emulated)
         wcb->pc_owned &= ~(1u << bp);
      else if (!(wcb->pc_owned & (1u << bp)))
         pc_bind_set0(wcb, bp, layout);
   }
   return emulated;
}

/* Before a draw or dispatch with an emulated layout. False when set 0 has
 * no valid binding, and the draw must be skipped. */
bool
wrapper_push_ubo_flush(struct wrapper_command_buffer *wcb, unsigned bind_point)
{
   VkPipelineLayout layout = wcb->pc_layout[bind_point];
   uint8_t bit = 1u << bind_point;
   if (!layout)
      return true;
   bool uploaded = pc_upload(wcb);
   if ((wcb->pc_owned & wcb->pc_current & bit) ||
       ((uploaded || wcb->pc_set) && pc_bind_set0(wcb, bind_point, layout)))
      return true;
   static bool logged;
   if (!logged) {
      logged = true;
      WRAPPER_LOG(error, "Push constants: no upload to bind, skipping the draw");
   }
   return false;
}

/* The command buffer is not pending: its chunks can go to other ones. */
void
wrapper_push_ubo_reset(struct wrapper_command_buffer *wcb)
{
   pc_chunks_release(wcb);
   wcb->pc_layout[0] = wcb->pc_layout[1] = VK_NULL_HANDLE;
   wcb->pc_set = VK_NULL_HANDLE;
   wcb->pc_dirty = true;
   wcb->pc_owned = 0;
   wcb->pc_current = 0;
   wcb->pc_used = 0;
}

void
wrapper_push_ubo_free(struct wrapper_command_buffer *wcb)
{
   wrapper_push_ubo_reset(wcb);
   free(wcb->pc_chunks);
   wcb->pc_chunks = NULL;
}
