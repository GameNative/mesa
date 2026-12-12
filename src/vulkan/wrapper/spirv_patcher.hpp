#ifndef __SPIRV_PATCHER_HPP
#define __SPIRV_PATCHER_HPP

#ifdef __cplusplus
extern "C" {
#endif

/* Returns a malloc'ed copy without clip distance writes, or NULL. */
uint32_t *
remove_ClipDistance(const uint32_t *pCode, size_t *codeSize);

/* Returns a malloc'ed copy with arrayed per-vertex built-ins of a geometry or
 * tessellation shader moved into a gl_PerVertex block, or NULL; *reason says
 * why when it gave up on the shader's shape. */
uint32_t *
wrap_PerVertex_builtins(const uint32_t *pCode, size_t *codeSize, const char **reason);

void
patch_OpConstantComposite_to_OpSpecConstantComposite(uint32_t *pCode, uint32_t codeSize);

#ifdef __cplusplus
}
#endif

#endif
