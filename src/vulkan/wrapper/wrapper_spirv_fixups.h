#ifndef WRAPPER_SPIRV_FIXUPS_H
#define WRAPPER_SPIRV_FIXUPS_H

#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan_core.h>

/* Returns a copy of the module with subgroup adds of 32-bit scalar constants
 * computed from a ballot bit count, or NULL when there are none. */
uint32_t *wrapper_spirv_lower_constant_subgroup_add(const uint32_t *code, size_t words,
                                                    size_t *out_words, unsigned *rewritten);

#endif
