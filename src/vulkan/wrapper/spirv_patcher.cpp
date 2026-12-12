#include <vector>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <cstdlib>
#include <cstring>

#include "spirv_patcher.hpp"
#include "wrapper_log.h"

namespace Decoration {
   static const uint32_t Builtin = 11;

   namespace Literals {
      static const uint32_t ClipDistance = 3;
   }
}

namespace Capability {
   static const uint32_t ClipDistance = 32;
}

namespace OpCode {
   static const uint32_t OpCapability = 17;
   static const uint32_t OpConstantComposite = 44;
   static const uint32_t OpSpecConstantTrue = 48;
   static const uint32_t OpSpecConstantFalse = 49;
   static const uint32_t OpSpecConstant = 50;
   static const uint32_t OpSpecConstantComposite = 51;
   static const uint32_t OpDecorate = 71;
}

namespace OpType {
	static const uint32_t OpTypeBool = 20;
	static const uint32_t OpTypeVector = 23;
}

struct spirv_insn {
   size_t offset;
   uint32_t opcode, length;
};

static std::vector<spirv_insn>
parse_instructions(const std::vector<uint32_t> &code)
{
   std::vector<spirv_insn> insns;
   size_t offset = 5;
   while (offset < code.size()) {
      uint32_t length = code[offset] >> 16;
      if (length == 0 || offset + length > code.size())
         break;
      insns.push_back({offset, code[offset] & 0xffffu, length});
      offset += length;
   }
   return insns;
}

/* glslang declares gl_ClipDistance as a member of the gl_PerVertex output
 * block, which removing decorations cannot neutralize: stores through the
 * block still write the built-in. Point every access chain into that member
 * at a Private array instead, leaving a block that declares but never writes
 * the member, as glslang emits for shaders that do not use clip distances.
 * Returns false and leaves the code untouched for shapes it does not handle. */
static bool
redirect_ClipDistance_members(std::vector<uint32_t> &code)
{
   const uint32_t OpEntryPoint = 15, OpTypeStruct = 30, OpTypePointer = 32,
                  OpConstant = 43, OpFunction = 54, OpVariable = 59, OpLoad = 61,
                  OpStore = 62, OpCopyMemory = 63, OpAccessChain = 65,
                  OpInBoundsAccessChain = 66, OpMemberDecorate = 72, OpName = 5,
                  OpMemberName = 6, OpDecorate = 71;
   const uint32_t StorageOutput = 3, StoragePrivate = 6;

   std::vector<spirv_insn> insns = parse_instructions(code);
   std::map<uint32_t, uint32_t> clip_member; /* block struct -> member index */
   for (const spirv_insn &in : insns) {
      if (in.opcode == OpMemberDecorate && in.length >= 5 &&
          code[in.offset + 3] == Decoration::Builtin &&
          code[in.offset + 4] == Decoration::Literals::ClipDistance)
         clip_member[code[in.offset + 1]] = code[in.offset + 2];
   }
   if (clip_member.empty())
      return true;

   std::map<uint32_t, std::pair<uint32_t, uint32_t>> pointers; /* id -> storage, pointee */
   std::map<uint32_t, uint32_t> struct_member_type; /* clip block struct -> member type */
   std::map<uint32_t, uint32_t> constants;
   std::map<uint32_t, uint32_t> block_vars; /* Output variable -> clip block struct */
   size_t first_function = 0;
   for (const spirv_insn &in : insns) {
      const uint32_t *w = &code[in.offset];
      if (in.opcode == OpFunction && !first_function)
         first_function = in.offset;
      if (in.opcode == OpTypePointer && in.length == 4)
         pointers[w[1]] = {w[2], w[3]};
      if (in.opcode == OpConstant && in.length == 4)
         constants[w[2]] = w[3];
      if (in.opcode == OpTypeStruct && clip_member.count(w[1])) {
         uint32_t m = clip_member[w[1]];
         if (m + 2 >= in.length)
            return false;
         struct_member_type[w[1]] = w[2 + m];
      }
      if (in.opcode == OpVariable && in.length >= 4 && pointers.count(w[1])) {
         auto ptr = pointers[w[1]];
         if (ptr.second && clip_member.count(ptr.second)) {
            /* Arrayed or non-output blocks are left alone. */
            if (ptr.first != StorageOutput)
               return false;
            block_vars[w[2]] = ptr.second;
         }
      }
   }
   if (!first_function)
      return false;
   if (block_vars.empty())
      return true;

   uint32_t bound = code[3];
   std::map<uint32_t, uint32_t> private_pointer; /* pointee -> new Private pointer */
   std::vector<uint32_t> declarations;
   auto private_pointer_to = [&](uint32_t pointee) {
      auto it = private_pointer.find(pointee);
      if (it != private_pointer.end())
         return it->second;
      uint32_t id = bound++;
      declarations.insert(declarations.end(),
                          {(4u << 16) | OpTypePointer, id, StoragePrivate, pointee});
      private_pointer[pointee] = id;
      return id;
   };
   std::map<uint32_t, uint32_t> private_var; /* clip block struct -> Private array */
   std::vector<uint32_t> new_vars;
   std::unordered_set<uint32_t> redirected;

   std::vector<uint32_t> out(code.begin(), code.begin() + 5);
   size_t declarations_at = 0;
   for (const spirv_insn &in : insns) {
      const uint32_t *w = &code[in.offset];
      if (in.offset == first_function)
         declarations_at = out.size();
      bool chain = in.opcode == OpAccessChain || in.opcode == OpInBoundsAccessChain;
      if (chain && in.length >= 4 && block_vars.count(w[3])) {
         uint32_t block = block_vars[w[3]];
         if (in.length < 5 || !constants.count(w[4]))
            return false;
         if (constants[w[4]] == clip_member[block]) {
            if (!private_var.count(block)) {
               uint32_t var = bound++;
               uint32_t type = private_pointer_to(struct_member_type[block]);
               declarations.insert(declarations.end(),
                                   {(4u << 16) | OpVariable, type, var, StoragePrivate});
               private_var[block] = var;
               new_vars.push_back(var);
            }
            if (!pointers.count(w[1]))
               return false;
            uint32_t type = private_pointer_to(pointers[w[1]].second);
            out.push_back(((in.length - 1) << 16) | in.opcode);
            out.insert(out.end(), {type, w[2], private_var[block]});
            out.insert(out.end(), w + 5, w + in.length);
            redirected.insert(w[2]);
            continue;
         }
      } else if (chain && in.length >= 4 && redirected.count(w[3])) {
         if (!pointers.count(w[1]))
            return false;
         uint32_t type = private_pointer_to(pointers[w[1]].second);
         out.push_back(w[0]);
         out.insert(out.end(), {type, w[2]});
         out.insert(out.end(), w + 3, w + in.length);
         redirected.insert(w[2]);
         continue;
      } else if ((in.opcode == OpLoad || in.opcode == OpStore || in.opcode == OpCopyMemory) &&
                 in.length >= 3) {
         /* Whole-block copies would still carry the member. */
         uint32_t ptr = in.opcode == OpLoad ? w[3] : w[1];
         if (block_vars.count(ptr) ||
             (in.opcode == OpCopyMemory && block_vars.count(w[2])))
            return false;
      } else if (in.opcode != OpEntryPoint && in.opcode != OpName &&
                 in.opcode != OpMemberName && in.opcode != OpDecorate) {
         /* Any other use of a redirected pointer (a function argument, say)
          * would mix storage classes. Literal collisions only cost the pass. */
         for (uint32_t i = 1; i < in.length; i++)
            if (redirected.count(w[i]))
               return false;
      }
      out.insert(out.end(), w, w + in.length);
   }
   out.insert(out.begin() + declarations_at, declarations.begin(), declarations.end());

   /* From SPIR-V 1.4 on, entry points list every global they use. */
   if (code[1] >= 0x00010400 && !new_vars.empty()) {
      std::vector<uint32_t> fixed(out.begin(), out.begin() + 5);
      for (const spirv_insn &in : parse_instructions(out)) {
         if (in.opcode != OpEntryPoint) {
            fixed.insert(fixed.end(), out.begin() + in.offset,
                         out.begin() + in.offset + in.length);
            continue;
         }
         uint32_t length = in.length + new_vars.size();
         fixed.push_back((length << 16) | OpEntryPoint);
         fixed.insert(fixed.end(), out.begin() + in.offset + 1,
                      out.begin() + in.offset + in.length);
         fixed.insert(fixed.end(), new_vars.begin(), new_vars.end());
      }
      out.swap(fixed);
   }
   out[3] = bound;
   code.swap(out);
   return true;
}

uint32_t *
remove_ClipDistance(const uint32_t *pCode, size_t *codeSize)
{
   std::vector<uint32_t> code(pCode, pCode + (*codeSize / sizeof(uint32_t)));
   if (code.size() < 5)
      return NULL;
   if (!redirect_ClipDistance_members(code))
      WRAPPER_LOG(error, "Clip distance block member in an unhandled shape; "
                  "the shader keeps writing it");

   std::vector<uint32_t> stripped(code.begin(), code.begin() + 5);
   for (const spirv_insn &in : parse_instructions(code)) {
      const uint32_t *w = &code[in.offset];
      if (in.opcode == OpCode::OpCapability && w[1] == Capability::ClipDistance)
         continue;
      if (in.opcode == OpCode::OpDecorate && in.length >= 4 &&
          w[2] == Decoration::Builtin && w[3] == Decoration::Literals::ClipDistance)
         continue;
      stripped.insert(stripped.end(), w, w + in.length);
   }

   uint32_t *out = (uint32_t *)malloc(stripped.size() * sizeof(uint32_t));
   if (!out)
      return NULL;
   memcpy(out, stripped.data(), stripped.size() * sizeof(uint32_t));
   *codeSize = stripped.size() * sizeof(uint32_t);
   return out;
}

/* DXVK and vkd3d-proton declare gl_in[].gl_Position and the like as loose
 * arrayed variables; GLSL always has them in a gl_PerVertex block, and Mali
 * r36/r38 crash compiling the loose form. Move each storage class's set into
 * one block and index the block member in every access chain. Returns NULL
 * when there is nothing to move, or when giving up, with *reason set. */
uint32_t *
wrap_PerVertex_builtins(const uint32_t *pCode, size_t *codeSize, const char **reason)
{
   const uint32_t OpName = 5, OpEntryPoint = 15, OpTypeInt = 21, OpTypeArray = 28,
                  OpTypeStruct = 30, OpTypePointer = 32, OpConstant = 43, OpFunction = 54,
                  OpVariable = 59, OpAccessChain = 65, OpInBoundsAccessChain = 66,
                  OpMemberDecorate = 72, DecorationBlock = 2;
   const uint32_t StorageInput = 1, StorageOutput = 3;

   *reason = NULL;
   std::vector<uint32_t> code(pCode, pCode + (*codeSize / sizeof(uint32_t)));
   if (code.size() < 5)
      return NULL;
   std::vector<spirv_insn> insns = parse_instructions(code);

   const uint32_t OpDecorateId = 332, OpDecorateString = 5632;
   std::unordered_set<uint32_t> builtin_structs; /* structs with built-in members */
   unsigned entry_points = 0;
   bool stage_ok = false, tcs = false;
   std::map<uint32_t, uint32_t> builtin; /* variable -> BuiltIn */
   std::map<uint32_t, std::pair<uint32_t, uint32_t>> pointers, arrays;
   std::map<uint32_t, uint32_t> constants;
   uint32_t int_type = 0;
   size_t first_function = 0, first_annotation = 0;
   for (const spirv_insn &in : insns) {
      const uint32_t *w = &code[in.offset];
      if (in.opcode == OpEntryPoint) {
         entry_points++;
         /* TessellationControl, TessellationEvaluation, Geometry */
         stage_ok = w[1] >= 1 && w[1] <= 3;
         tcs = w[1] == 1;
      }
      if (!first_annotation && (in.opcode == OpCode::OpDecorate || in.opcode == OpMemberDecorate))
         first_annotation = in.offset;
      if (in.opcode == OpMemberDecorate && in.length >= 4 && w[3] == Decoration::Builtin)
         builtin_structs.insert(w[1]);
      if (in.opcode == OpCode::OpDecorate && in.length == 4 && w[2] == Decoration::Builtin &&
          (w[3] == 0 || w[3] == 1 || w[3] == 3 || w[3] == 4)) /* Position PointSize Clip Cull */
         builtin[w[1]] = w[3];
      if (in.opcode == OpTypeInt && in.length == 4 && w[2] == 32 && !int_type)
         int_type = w[1];
      if (in.opcode == OpTypePointer && in.length == 4)
         pointers[w[1]] = {w[2], w[3]};
      if (in.opcode == OpTypeArray && in.length == 4)
         arrays[w[1]] = {w[2], w[3]};
      if (in.opcode == OpConstant && in.length == 4)
         constants[w[2]] = w[3];
      if (in.opcode == OpFunction && !first_function)
         first_function = in.offset;
   }
   if (entry_points != 1 || !stage_ok || builtin.empty() || !first_function || !first_annotation)
      return NULL;

   /* A storage class that already has a built-in block keeps its loose
    * variables: an interface may hold only one such block. */
   std::unordered_set<uint32_t> has_block;
   for (const spirv_insn &in : insns) {
      const uint32_t *w = &code[in.offset];
      if (in.opcode != OpVariable || in.length < 4 || !pointers.count(w[1]))
         continue;
      uint32_t t = pointers[w[1]].second;
      if (arrays.count(t))
         t = arrays[t].first;
      if (builtin_structs.count(t))
         has_block.insert(w[3]);
   }

   struct group {
      std::vector<uint32_t> vars, elems;
      uint32_t length_id = 0, length = 0, var = 0;
   };
   std::map<uint32_t, group> groups; /* storage class -> group */
   std::map<uint32_t, std::pair<uint32_t, uint32_t>> moved; /* old var -> storage, member */
   for (const spirv_insn &in : insns) {
      const uint32_t *w = &code[in.offset];
      if (in.opcode != OpVariable || in.length < 4 || !builtin.count(w[2]) || !pointers.count(w[1]))
         continue;
      uint32_t sc = w[3];
      auto arr = arrays.find(pointers[w[1]].second);
      /* Only tessellation control outputs are per vertex: a clip distance
       * output elsewhere is an array of its own. */
      if ((sc != StorageInput && !(sc == StorageOutput && tcs)) || arr == arrays.end() ||
          has_block.count(sc))
         continue;
      if (!constants.count(arr->second.second)) {
         *reason = "an array length that is not a plain constant";
         return NULL;
      }
      group &g = groups[sc];
      uint32_t length = constants[arr->second.second];
      if (!g.vars.empty() && g.length != length) {
         *reason = "per-vertex arrays of different lengths";
         return NULL;
      }
      g.length = length;
      g.length_id = arr->second.second;
      moved[w[2]] = {sc, (uint32_t)g.vars.size()};
      g.vars.push_back(w[2]);
      g.elems.push_back(arr->second.first);
   }
   if (moved.empty())
      return NULL;

   uint32_t bound = code[3];
   std::vector<uint32_t> types, annotations;
   if (!int_type) {
      int_type = bound++;
      types.insert(types.end(), {(4u << 16) | OpTypeInt, int_type, 32, 0});
   }
   std::vector<uint32_t> member_const;
   size_t members = 0;
   for (auto &kv : groups)
      members = std::max(members, kv.second.vars.size());
   for (uint32_t m = 0; m < members; m++) {
      member_const.push_back(bound++);
      types.insert(types.end(), {(4u << 16) | OpConstant, int_type, member_const.back(), m});
   }
   for (auto &kv : groups) {
      group &g = kv.second;
      uint32_t strct = bound++, arr = bound++, ptr = bound++;
      g.var = bound++;
      types.push_back(((2u + g.vars.size()) << 16) | OpTypeStruct);
      types.push_back(strct);
      types.insert(types.end(), g.elems.begin(), g.elems.end());
      for (size_t m = 0; m < g.vars.size(); m++) {
         annotations.insert(annotations.end(), {(5u << 16) | OpMemberDecorate, strct, (uint32_t)m,
                                                Decoration::Builtin, builtin[g.vars[m]]});
         /* Other decorations (Invariant on a hull shader output) move to
          * the member. */
         for (const spirv_insn &in : insns) {
            const uint32_t *w = &code[in.offset];
            if (in.opcode != OpCode::OpDecorate || in.length < 3 || w[1] != g.vars[m] ||
                (in.length == 4 && w[2] == Decoration::Builtin))
               continue;
            annotations.push_back(((in.length + 1) << 16) | OpMemberDecorate);
            annotations.insert(annotations.end(), {strct, (uint32_t)m});
            annotations.insert(annotations.end(), w + 2, w + in.length);
         }
      }
      annotations.insert(annotations.end(), {(3u << 16) | OpCode::OpDecorate, strct, DecorationBlock});
      types.insert(types.end(), {(4u << 16) | OpTypeArray, arr, strct, g.length_id});
      types.insert(types.end(), {(4u << 16) | OpTypePointer, ptr, kv.first, arr});
      types.insert(types.end(), {(4u << 16) | OpVariable, ptr, g.var, kv.first});
   }

   std::vector<uint32_t> out(code.begin(), code.begin() + 5);
   size_t annotations_at = 0, types_at = 0;
   for (const spirv_insn &in : insns) {
      const uint32_t *w = &code[in.offset];
      if (in.offset == first_annotation)
         annotations_at = out.size();
      if (in.offset == first_function)
         types_at = out.size();
      if (in.opcode == OpEntryPoint) {
         size_t i = 3;
         while (i < in.length && (w[i] >> 24))
            i++;
         i++; /* the word holding the terminating zero */
         std::vector<uint32_t> ep(w, w + std::min<size_t>(i, in.length));
         std::unordered_set<uint32_t> added;
         for (; i < in.length; i++) {
            auto it = moved.find(w[i]);
            if (it == moved.end()) {
               ep.push_back(w[i]);
            } else if (added.insert(it->second.first).second) {
               ep.push_back(groups[it->second.first].var);
            }
         }
         ep[0] = ((uint32_t)ep.size() << 16) | OpEntryPoint;
         out.insert(out.end(), ep.begin(), ep.end());
         continue;
      }
      if ((in.opcode == OpName || in.opcode == OpCode::OpDecorate) && in.length >= 2 &&
          moved.count(w[1]))
         continue;
      if ((in.opcode == OpDecorateId || in.opcode == OpDecorateString) && in.length >= 2 &&
          moved.count(w[1])) {
         *reason = "an id or string decoration on a per-vertex built-in";
         return NULL;
      }
      if (in.opcode == OpVariable && in.length >= 4 && moved.count(w[2]))
         continue;
      if ((in.opcode == OpAccessChain || in.opcode == OpInBoundsAccessChain) && in.length >= 5 &&
          moved.count(w[3])) {
         auto m = moved[w[3]];
         out.push_back(((in.length + 1) << 16) | in.opcode);
         out.insert(out.end(), {w[1], w[2], groups[m.first].var, w[4], member_const[m.second]});
         out.insert(out.end(), w + 5, w + in.length);
         continue;
      }
      /* Instructions that can take a pointer operand; literals elsewhere
       * (execution modes, constants) may equal a moved id. */
      size_t from = 0;
      switch (in.opcode) {
      case 12: from = 5; break;                    /* OpExtInst */
      case 57: from = 4; break;                    /* OpFunctionCall */
      case 61: case 65: case 66: case 67: case 83: /* OpLoad, chains, OpCopyObject */
      case 169: case 245:                          /* OpSelect, OpPhi */
         from = 3; break;
      case 62: case 63: case 64: from = 1; break;  /* OpStore, OpCopyMemory(Sized) */
      default: break;
      }
      for (size_t i = from ? from : in.length; i < in.length; i++)
         if (moved.count(w[i])) {
            *reason = "a per-vertex built-in used other than through an indexed access chain";
            return NULL;
         }
      out.insert(out.end(), w, w + in.length);
   }
   out.insert(out.begin() + types_at, types.begin(), types.end());
   out.insert(out.begin() + annotations_at, annotations.begin(), annotations.end());
   out[3] = bound;

   uint32_t *result = (uint32_t *)malloc(out.size() * sizeof(uint32_t));
   if (!result)
      return NULL;
   memcpy(result, out.data(), out.size() * sizeof(uint32_t));
   *codeSize = out.size() * sizeof(uint32_t);
   return result;
}

void
patch_OpConstantComposite_to_OpSpecConstantComposite(uint32_t *pCode, uint32_t codeSize)
{
   std::unordered_set<uint32_t> bool_constants;
   std::unordered_map<uint32_t, uint32_t> vector_bool_constants;
   std::unordered_set<uint32_t> spec_constants;
   uint32_t offset = 5;

   while (offset < codeSize) {
      uint32_t instruction = pCode[offset];
      uint32_t length = instruction >> 16;
      uint32_t opcode = instruction & 0xffffu;

      if (length == 0 || offset + length > codeSize)
         break;

      if (opcode == OpType::OpTypeBool)
         bool_constants.insert(pCode[offset + 1]);

      if (opcode == OpType::OpTypeVector) {
         uint32_t variable_id = pCode[offset + 1];
      	 uint32_t component_type = pCode[offset + 2];
      	 uint32_t component_number = pCode[offset + 3];
      	 if (bool_constants.count(component_type))
      	    vector_bool_constants[variable_id] = component_number;
      }

      if (opcode == OpCode::OpSpecConstantTrue || opcode == OpCode::OpSpecConstantFalse || opcode == OpCode::OpSpecConstant) 
         spec_constants.insert(pCode[offset + 2]);

      if (opcode == OpCode::OpConstantComposite) {
         uint32_t component_type = pCode[offset + 1];
         auto it = vector_bool_constants.find(component_type);
         if (it != vector_bool_constants.end()) {
         	uint32_t component_number = it->second;
            uint32_t matches = 0;
         	for (uint32_t index = 0; index < component_number; index ++) {
               uint32_t component = pCode[offset + 3 + index];
         	   if (spec_constants.count(component))
         	      matches++;   	 
         	}
         	if (matches == component_number)
         	   pCode[offset] = (pCode[offset] & ~0xffffu) | (OpCode::OpSpecConstantComposite & 0xffffu);
         }
      }
         
      offset += length;
   }
}
