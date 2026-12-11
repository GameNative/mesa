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
   OP_CONSTANT = 43,
   OP_FUNCTION = 54,
   OP_CONVERT_U_TO_F = 112,
   OP_IMUL = 132,
   OP_FMUL = 133,
   OP_GROUP_NON_UNIFORM_BALLOT = 339,
   OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT = 342,
   OP_GROUP_NON_UNIFORM_IADD = 349,
   OP_GROUP_NON_UNIFORM_FADD = 350,
};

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
