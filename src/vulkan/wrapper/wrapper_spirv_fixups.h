#ifndef WRAPPER_SPIRV_FIXUPS_H
#define WRAPPER_SPIRV_FIXUPS_H

#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan_core.h>

/* Returns a copy of the module with every specialization constant that the
 * info maps turned into a plain constant, or NULL when nothing changed. */
uint32_t *wrapper_spirv_freeze_spec_constants(const uint32_t *code, size_t words,
                                              const VkSpecializationInfo *info,
                                              size_t *out_words);

/* Returns a copy of the module with subgroup adds of 32-bit scalar constants
 * computed from a ballot bit count, or NULL when there are none. */
uint32_t *wrapper_spirv_lower_constant_subgroup_add(const uint32_t *code, size_t words,
                                                    size_t *out_words, unsigned *rewritten);

#endif
