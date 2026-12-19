// Spike plugin: adds one custom RISC-V instruction, mac4.i8 (custom-0 opcode space).
//
//   mac4.i8 rd, rs1, rs2        # R-type, opcode=0x0b (custom-0), funct3=0, funct7=0
//     rd <- rd + sum_{i=0..3} sext8(rs1.byte[i]) * sext8(rs2.byte[i])
//
// Four int8 x int8 multiplies, a 4-way reduction and an accumulate in a single
// instruction. rd is both the accumulator input and the destination (like a
// fused multiply-accumulate); this is the same idea as Arm SDOT or the RISC-V
// P-extension SMAQA.
//
// Load with:  spike --extlib=libmac4.so --extension=mac4 ...
#include <sys/syscall.h>
#include <unistd.h>
#define DECODE_MACRO_USAGE_LOGGED 1   // WRITE_RD must log the register write (for spike -l)
#include "decode_macros.h"
#include "disasm.h"
#include "extension.h"
#include "processor.h"
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>

namespace {

constexpr uint32_t MAC4_MATCH = 0x0000000b;   // funct7=0 funct3=0 opcode=custom-0
constexpr uint32_t MAC4_MASK  = 0xfe00707f;   // funct7, funct3, opcode fixed

uint64_t g_mac4_count = 0;                    // number of executed mac4.i8

reg_t exec_mac4(processor_t* p, insn_t insn, reg_t pc)
{
  const uint32_t a = (uint32_t)READ_REG(insn.rs1());
  const uint32_t b = (uint32_t)READ_REG(insn.rs2());
  int32_t acc = (int32_t)READ_REG(insn.rd());
  for (int i = 0; i < 4; i++)
    acc += (int32_t)(int8_t)(a >> (8 * i)) * (int32_t)(int8_t)(b >> (8 * i));
  WRITE_RD((sreg_t)acc);                      // sign-extends on RV64, exact on RV32
  g_mac4_count++;
  return pc + 4;
}

struct rd_arg_t  : public arg_t { std::string to_string(insn_t i) const override { return xpr_name[i.rd()];  } };
struct rs1_arg_t : public arg_t { std::string to_string(insn_t i) const override { return xpr_name[i.rs1()]; } };
struct rs2_arg_t : public arg_t { std::string to_string(insn_t i) const override { return xpr_name[i.rs2()]; } };

class mac4_t : public extension_t
{
 public:
  const char* name() const override { return "mac4"; }

  std::vector<insn_desc_t> get_instructions(const processor_t&) override
  {
    return {{MAC4_MATCH, MAC4_MASK,
             exec_mac4, exec_mac4, exec_mac4, exec_mac4,
             exec_mac4, exec_mac4, exec_mac4, exec_mac4}};
  }

  std::vector<disasm_insn_t*> get_disasms(const processor_t*) override
  {
    static rd_arg_t rd; static rs1_arg_t rs1; static rs2_arg_t rs2;
    return {new disasm_insn_t("mac4_i8", MAC4_MATCH, MAC4_MASK, {&rd, &rs1, &rs2})};
  }

  ~mac4_t() override
  {
    if (getenv("MAC4_STATS"))
      fprintf(stderr, "[mac4] executed %llu mac4.i8 instructions\n",
              (unsigned long long)g_mac4_count);
  }
};

}  // namespace

REGISTER_EXTENSION(mac4, []() { return new mac4_t(); })
