#include <vector>
#include <map>
#include <unordered_map>
#include <cstring>
#include <algorithm>
#include <unordered_set>

#include "spirv_patcher.hpp"
#include "wrapper_log.h"

namespace Decoration {
   static const uint32_t Builtin = 11;

   namespace Literals {
      static const uint32_t ClipDistance = 3;
      static const uint32_t CullDistance = 4;
   }
}

namespace Capability {
   static const uint32_t ClipDistance = 32;
   static const uint32_t CullDistance = 33;
}

namespace OpCode {
   static const uint32_t OpCapability = 17;
   static const uint32_t OpConstantComposite = 44;
   static const uint32_t OpSpecConstantTrue = 48;
   static const uint32_t OpSpecConstantFalse = 49;
   static const uint32_t OpSpecConstant = 50;
   static const uint32_t OpSpecConstantComposite = 51;
   static const uint32_t OpSpecConstantOp = 52;
   static const uint32_t OpDecorate = 71;
}

namespace OpType {
	static const uint32_t OpTypeBool = 20;
	static const uint32_t OpTypeVector = 23;
}

void
remove_ClipDistance_CullDistance(uint32_t *pCode, size_t *codeSize)
{
   uint32_t offset = 5;
   std::vector<uint32_t> code(pCode, pCode + (*codeSize / sizeof(uint32_t)));
   std::map<uint32_t, uint32_t> instructions;

   while (offset < code.size()) {
      uint32_t instruction = code[offset];
      uint32_t length = instruction >> 16;
      uint32_t opcode = instruction & 0xffffu;

      if (length == 0 || offset + length > code.size())
         break;

      if (opcode == OpCode::OpCapability) {
         uint32_t capability = code[offset + 1];
         if (capability == Capability::ClipDistance) {
            instructions.insert({offset, length});
         }
         if (capability == Capability::CullDistance) {
         	instructions.insert({offset, length});
         }
      }

      if (opcode == OpCode::OpDecorate) {
         uint32_t decoration = code[offset + 2];
         if (decoration == Decoration::Builtin) {
            uint32_t literal = code[offset + 3];
            if (literal == Decoration::Literals::ClipDistance) {
               instructions.insert({offset, length});
            }
            if (literal == Decoration::Literals::CullDistance) {
            	instructions.insert({offset, length});
            }
         }
      }
      
      offset += length;
   }
 
   for (auto it = instructions.rbegin(); it != instructions.rend(); it++) {
      code.erase(code.begin() + it->first, code.begin() + it->first + it->second);
   }
   
   *codeSize = sizeof(uint32_t) * code.size();
   memcpy(pCode, code.data(), *codeSize);
}

/*
   Revised pass now try to properly mimick the behavior of this one
   https://github.com/leegao/SPIRV-Tools/blob/1e8b84d825fbca6c9f8ce5c024429339a5995ade/source/opt/fix_mali_spec_constant_composite_pass.cpp
*/

void
patch_OpConstantComposite_to_OpSpecConstantComposite(uint32_t *pCode, size_t codeSize)
{
   const size_t wordCount = codeSize / sizeof(uint32_t);
   std::unordered_set<uint32_t> bool_types;
   std::unordered_map<uint32_t, uint32_t> bool_vec_types;
   std::unordered_set<uint32_t> spec_ids;
   size_t offset = 5;

   while (offset < wordCount) {
      uint32_t instruction = pCode[offset];
      uint32_t length = instruction >> 16;
      uint32_t opcode = instruction & 0xffffu;

      if (length == 0 || offset + length > wordCount)
         break;

      if (opcode == OpType::OpTypeBool && length >= 2)
         bool_types.insert(pCode[offset + 1]);

      if (opcode == OpType::OpTypeVector && length >= 4 &&
          bool_types.count(pCode[offset + 2]))
         bool_vec_types[pCode[offset + 1]] = pCode[offset + 3];

      if ((opcode == OpCode::OpSpecConstantTrue ||
           opcode == OpCode::OpSpecConstantFalse ||
           opcode == OpCode::OpSpecConstant ||
           opcode == OpCode::OpSpecConstantOp ||
           opcode == OpCode::OpSpecConstantComposite) && length >= 3)
         spec_ids.insert(pCode[offset + 2]);

      if (opcode == OpCode::OpConstantComposite && length >= 3) {
         auto it = bool_vec_types.find(pCode[offset + 1]);
         if (it != bool_vec_types.end()) {
            uint32_t n = std::min<uint32_t>(it->second, length - 3);
            for (uint32_t i = 0; i < n; i++) {
               if (spec_ids.count(pCode[offset + 3 + i])) { 
                  pCode[offset] = (length << 16) | OpCode::OpSpecConstantComposite;
                  spec_ids.insert(pCode[offset + 2]);
                  break;
               }
            }
         }
      }

      offset += length;
   }
}
