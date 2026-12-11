#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "wrapper_spirv_fixups.h"

enum {
   OP_CAPABILITY = 17,
   OP_TYPE_BOOL = 20,
   OP_TYPE_INT = 21,
   OP_TYPE_FLOAT = 22,
   OP_TYPE_VECTOR = 23,
   OP_CONSTANT_TRUE = 41,
   OP_CONSTANT_FALSE = 42,
   OP_CONSTANT = 43,
   OP_SPEC_CONSTANT_TRUE = 48,
   OP_SPEC_CONSTANT_FALSE = 49,
   OP_SPEC_CONSTANT = 50,
   OP_FUNCTION = 54,
   OP_DECORATE = 71,
   OP_CONVERT_U_TO_F = 112,
   OP_IMUL = 132,
   OP_FMUL = 133,
   OP_GROUP_NON_UNIFORM_BALLOT = 339,
   OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT = 342,
   OP_GROUP_NON_UNIFORM_IADD = 349,
   OP_GROUP_NON_UNIFORM_FADD = 350,
};

#define DECORATION_SPEC_ID 1
#define CAPABILITY_GROUP_NON_UNIFORM_BALLOT 64
#define GROUP_OPERATION_EXCLUSIVE_SCAN 2

struct spv_buf {
   uint32_t *w;
   size_t n, cap;
   bool oom;
};

static void
buf_push(struct spv_buf *b, const uint32_t *words, size_t count)
{
   if (b->n + count > b->cap) {
      size_t cap = (b->cap ? b->cap * 2 : 1024) + count;
      uint32_t *w = realloc(b->w, cap * sizeof(*w));
      if (!w) {
         b->oom = true;
         return;
      }
      b->w = w;
      b->cap = cap;
   }
   memcpy(b->w + b->n, words, count * sizeof(*words));
   b->n += count;
}

static bool
spv_valid(const uint32_t *code, size_t words)
{
   return code && words >= 5 && code[0] == 0x07230203u;
}

uint32_t *
wrapper_spirv_freeze_spec_constants(const uint32_t *code, size_t words,
                                    const VkSpecializationInfo *info, size_t *out_words)
{
   if (!spv_valid(code, words) || !info || !info->mapEntryCount || !info->pData)
      return NULL;

   uint32_t bound = code[3];
   uint32_t *spec_id = calloc(bound, sizeof(*spec_id));
   uint8_t *type_kind = calloc(bound, 1); /* 1 int, 2 signed int, 3 float */
   uint8_t *type_width = calloc(bound, 1);
   if (!spec_id || !type_kind || !type_width) {
      free(spec_id);
      free(type_kind);
      free(type_width);
      return NULL;
   }
   for (uint32_t i = 0; i < bound; i++)
      spec_id[i] = UINT32_MAX;

   for (size_t i = 5; i < words;) {
      uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
      if (!len || i + len > words)
         goto fail;
      if (op == OP_DECORATE && len == 4 && code[i + 2] == DECORATION_SPEC_ID &&
          code[i + 1] < bound)
         spec_id[code[i + 1]] = code[i + 3];
      else if (op == OP_TYPE_INT && len == 4 && code[i + 1] < bound) {
         type_kind[code[i + 1]] = code[i + 3] ? 2 : 1;
         type_width[code[i + 1]] = code[i + 2];
      } else if (op == OP_TYPE_FLOAT && len >= 3 && code[i + 1] < bound) {
         type_kind[code[i + 1]] = 3;
         type_width[code[i + 1]] = code[i + 2];
      }
      i += len;
   }

   struct spv_buf out = { 0 };
   uint8_t *frozen = calloc(bound, 1);
   if (!frozen)
      goto fail;
   unsigned count = 0;
   buf_push(&out, code, 5);
   for (size_t i = 5; i < words;) {
      uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
      const VkSpecializationMapEntry *entry = NULL;
      if ((op == OP_SPEC_CONSTANT || op == OP_SPEC_CONSTANT_TRUE ||
           op == OP_SPEC_CONSTANT_FALSE) && len >= 3 && code[i + 2] < bound &&
          spec_id[code[i + 2]] != UINT32_MAX) {
         for (uint32_t e = 0; e < info->mapEntryCount; e++)
            if (info->pMapEntries[e].constantID == spec_id[code[i + 2]]) {
               entry = &info->pMapEntries[e];
               break;
            }
         if (entry && entry->offset + entry->size > info->dataSize)
            entry = NULL;
      }
      if (!entry) {
         buf_push(&out, &code[i], len);
         i += len;
         continue;
      }

      const uint8_t *data = (const uint8_t *)info->pData + entry->offset;
      uint32_t type = code[i + 1], id = code[i + 2];
      if (op == OP_SPEC_CONSTANT) {
         uint32_t width = type < bound ? type_width[type] : 0;
         if (!width || (width == 64 ? len != 5 : len != 4) ||
             entry->size != (width == 64 ? 8 : width / 8)) {
            buf_push(&out, &code[i], len);
            i += len;
            continue;
         }
         uint32_t lit[2] = { 0, 0 };
         if (width == 64) {
            memcpy(lit, data, 8);
         } else if (width == 32) {
            memcpy(lit, data, 4);
         } else {
            uint32_t v = 0;
            memcpy(&v, data, entry->size);
            if (type_kind[type] == 2 && (v >> (width - 1)) & 1)
               v |= ~0u << width;
            else if (type_kind[type] != 3)
               v &= (1u << width) - 1;
            lit[0] = v;
         }
         uint32_t inst[5] = { (len << 16) | OP_CONSTANT, type, id, lit[0], lit[1] };
         buf_push(&out, inst, len);
      } else {
         uint32_t v = 0;
         memcpy(&v, data, entry->size < 4 ? entry->size : 4);
         uint32_t inst[3] = { (3u << 16) | (v ? OP_CONSTANT_TRUE : OP_CONSTANT_FALSE), type, id };
         buf_push(&out, inst, 3);
      }
      frozen[id] = 1;
      count++;
      i += len;
   }

   free(spec_id);
   free(type_kind);
   free(type_width);
   if (!count || out.oom) {
      free(frozen);
      free(out.w);
      return NULL;
   }

   /* An OpConstant must not keep its SpecId decoration. */
   size_t keep = 5;
   for (size_t i = 5; i < out.n;) {
      uint32_t op = out.w[i] & 0xffff, len = out.w[i] >> 16;
      bool drop = op == OP_DECORATE && len == 4 && out.w[i + 2] == DECORATION_SPEC_ID &&
                  out.w[i + 1] < bound && frozen[out.w[i + 1]];
      if (!drop) {
         memmove(&out.w[keep], &out.w[i], len * sizeof(uint32_t));
         keep += len;
      }
      i += len;
   }
   free(frozen);
   *out_words = keep;
   return out.w;

fail:
   free(spec_id);
   free(type_kind);
   free(type_width);
   return NULL;
}

static bool
is_constant_add(const uint32_t *w, uint32_t bound, const uint8_t *kind, const uint8_t *is_const)
{
   uint32_t op = w[0] & 0xffff, len = w[0] >> 16;
   if ((op != OP_GROUP_NON_UNIFORM_IADD && op != OP_GROUP_NON_UNIFORM_FADD) || len != 6 ||
       w[4] > GROUP_OPERATION_EXCLUSIVE_SCAN || w[1] >= bound || w[5] >= bound ||
       !is_const[w[5]])
      return false;
   return op == OP_GROUP_NON_UNIFORM_FADD ? kind[w[1]] == 3 : (kind[w[1]] == 1 || kind[w[1]] == 2);
}

/* Rewrites a subgroup add of a 32-bit scalar constant c (reduce, inclusive or
 * exclusive scan) as c times the ballot bit count of the same operation. */
uint32_t *
wrapper_spirv_lower_constant_subgroup_add(const uint32_t *code, size_t words, size_t *out_words,
                                          unsigned *rewritten)
{
   *rewritten = 0;
   if (!spv_valid(code, words))
      return NULL;

   uint32_t bound = code[3];
   uint8_t *kind = calloc(bound, 1); /* 1 uint32, 2 sint32, 3 float32, 4 bool */
   uint8_t *is_const = calloc(bound, 1);
   uint32_t uint_type = 0, bool_type = 0, uvec4_type = 0, true_const = 0;
   bool has_ballot_cap = false, any = false;
   size_t first_function = 0, first_capability = 0;
   if (!kind || !is_const)
      goto out_none;

   for (size_t i = 5; i < words;) {
      uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
      if (!len || i + len > words)
         goto out_none;
      switch (op) {
      case OP_CAPABILITY:
         if (!first_capability)
            first_capability = i;
         has_ballot_cap |= code[i + 1] == CAPABILITY_GROUP_NON_UNIFORM_BALLOT;
         break;
      case OP_TYPE_INT:
         if (len == 4 && code[i + 2] == 32 && code[i + 1] < bound) {
            kind[code[i + 1]] = code[i + 3] ? 2 : 1;
            if (!code[i + 3] && !uint_type)
               uint_type = code[i + 1];
         }
         break;
      case OP_TYPE_FLOAT:
         if (len >= 3 && code[i + 2] == 32 && code[i + 1] < bound)
            kind[code[i + 1]] = 3;
         break;
      case OP_TYPE_BOOL:
         if (code[i + 1] < bound) {
            kind[code[i + 1]] = 4;
            if (!bool_type)
               bool_type = code[i + 1];
         }
         break;
      case OP_TYPE_VECTOR:
         if (len == 4 && uint_type && code[i + 2] == uint_type && code[i + 3] == 4 &&
             !uvec4_type)
            uvec4_type = code[i + 1];
         break;
      case OP_CONSTANT:
         if (len == 4 && code[i + 2] < bound && code[i + 1] < bound && kind[code[i + 1]])
            is_const[code[i + 2]] = 1;
         break;
      case OP_CONSTANT_TRUE:
         if (bool_type && code[i + 1] == bool_type && !true_const)
            true_const = code[i + 2];
         break;
      case OP_FUNCTION:
         if (!first_function)
            first_function = i;
         break;
      case OP_GROUP_NON_UNIFORM_IADD:
      case OP_GROUP_NON_UNIFORM_FADD:
         any |= is_constant_add(&code[i], bound, kind, is_const);
         break;
      default:
         break;
      }
      i += len;
   }
   if (!any || !first_function || !first_capability)
      goto out_none;

   uint32_t next_id = bound;
   struct spv_buf decl = { 0 };
   if (!uint_type) {
      uint_type = next_id++;
      uint32_t inst[4] = { (4u << 16) | OP_TYPE_INT, uint_type, 32, 0 };
      buf_push(&decl, inst, 4);
   }
   if (!uvec4_type) {
      uvec4_type = next_id++;
      uint32_t inst[4] = { (4u << 16) | OP_TYPE_VECTOR, uvec4_type, uint_type, 4 };
      buf_push(&decl, inst, 4);
   }
   if (!bool_type) {
      bool_type = next_id++;
      uint32_t inst[2] = { (2u << 16) | OP_TYPE_BOOL, bool_type };
      buf_push(&decl, inst, 2);
   }
   if (!true_const) {
      true_const = next_id++;
      uint32_t inst[3] = { (3u << 16) | OP_CONSTANT_TRUE, bool_type, true_const };
      buf_push(&decl, inst, 3);
   }

   struct spv_buf out = { 0 };
   buf_push(&out, code, 5);
   for (size_t i = 5; i < words;) {
      uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
      if (i == first_capability && !has_ballot_cap) {
         uint32_t cap[2] = { (2u << 16) | OP_CAPABILITY, CAPABILITY_GROUP_NON_UNIFORM_BALLOT };
         buf_push(&out, cap, 2);
      }
      if (i == first_function && decl.n)
         buf_push(&out, decl.w, decl.n);
      bool match = is_constant_add(&code[i], bound, kind, is_const);
      if (!match) {
         buf_push(&out, &code[i], len);
         i += len;
         continue;
      }
      uint32_t type = code[i + 1], result = code[i + 2], scope = code[i + 3];
      uint32_t group_op = code[i + 4], value = code[i + 5];
      uint32_t ballot = next_id++, count = next_id++;
      uint32_t b[5] = { (5u << 16) | OP_GROUP_NON_UNIFORM_BALLOT, uvec4_type, ballot, scope,
                        true_const };
      uint32_t c[6] = { (6u << 16) | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, uint_type, count,
                        scope, group_op, ballot };
      buf_push(&out, b, 5);
      buf_push(&out, c, 6);
      if (op == OP_GROUP_NON_UNIFORM_FADD) {
         uint32_t fcount = next_id++;
         uint32_t cv[4] = { (4u << 16) | OP_CONVERT_U_TO_F, type, fcount, count };
         uint32_t m[5] = { (5u << 16) | OP_FMUL, type, result, fcount, value };
         buf_push(&out, cv, 4);
         buf_push(&out, m, 5);
      } else {
         uint32_t m[5] = { (5u << 16) | OP_IMUL, type, result, count, value };
         buf_push(&out, m, 5);
      }
      (*rewritten)++;
      i += len;
   }
   free(decl.w);
   free(kind);
   free(is_const);
   if (out.oom || !*rewritten) {
      free(out.w);
      *rewritten = 0;
      return NULL;
   }
   out.w[3] = next_id;
   *out_words = out.n;
   return out.w;

out_none:
   free(kind);
   free(is_const);
   return NULL;
}
