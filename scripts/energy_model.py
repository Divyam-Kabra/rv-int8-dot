"""First-order ANALYTICAL energy model (NOT a measurement).

Spike is a functional simulator: it gives exact instruction counts but no
timing or energy. To still get a feel for the energy effect, each executed
instruction is charged

    E = E_overhead (fetch + decode + register file)  +  E_execute(class)

with per-operation energies taken from the widely cited 45 nm / 0.9 V table in
M. Horowitz, "Computing's energy problem (and what we can do about it)", ISSCC 2014:

    8-bit add   0.03 pJ      8-bit mult  0.2 pJ
    32-bit add  0.1  pJ      32-bit mult 3.1 pJ
    8 KB SRAM, 64-bit read  ~10 pJ   (we charge half of that for a 32-bit access)

The fetch/decode/regfile overhead of a small in-order core is the least certain
number, so results are reported for a low / mid / high setting. These are
RELATIVE estimates; replace E_EXEC / E_OVERHEAD with numbers from synthesis +
power analysis (e.g. Yosys/OpenROAD on Rocket or CV32E40P) for real figures.
"""

E_EXEC = {            # pJ per executed instruction, execute stage only
    "alu":    0.10,   # 32-bit add / logic / shift / lui / auipc
    "mul":    3.10,   # 32-bit multiply (mul, mulh)
    "load":   5.00,   # 32-bit read from small SRAM
    "store":  5.00,   # 32-bit write to small SRAM
    "branch": 0.10,
    "csr":    0.10,
    # mac4.i8: 4 x int8 multiply + 3 small adds + 32-bit accumulate
    "mac4":   4 * 0.20 + 3 * 0.05 + 0.10,
}

E_OVERHEAD = {"low": 3.0, "mid": 6.0, "high": 10.0}   # pJ per instruction (fetch+decode+regfile)


def energy_pj(class_counts, overhead="mid"):
    """class_counts: dict class -> executed instruction count. Returns pJ."""
    n = sum(class_counts.values())
    e = n * E_OVERHEAD[overhead]
    for c, k in class_counts.items():
        e += k * E_EXEC[c]
    return e
