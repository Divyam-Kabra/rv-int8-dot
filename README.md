# mac4.i8: a custom int8 dot-product instruction for RISC-V

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![ISA](https://img.shields.io/badge/ISA-RV32IM%20%2B%20custom--0-orange)
![Simulator](https://img.shields.io/badge/simulator-Spike-green)

A quantized int8 CNN runs bare-metal on the [Spike](https://github.com/riscv-software-src/riscv-isa-sim) RISC-V simulator. I add one custom instruction, **`mac4.i8`**, as a Spike plugin and compare inference with and without it.

**Result:** the best scalar RV32IM code needs **272,556** instructions per inference; with `mac4.i8` it needs **73,197** (**3.72× fewer**, and **5.0× fewer** on the dominant conv layer). The outputs match a numpy integer reference **bit for bit** on every test image in every build.

![Results: instructions per inference and estimated energy](results/results.png)

## Why

Quantized neural-network inference on small cores is dominated by 8-bit multiply-accumulates (MACs). A scalar core needs about 5-7 instructions per MAC (two byte loads, a multiply, an add, loop overhead). Packing four int8 values into one 32-bit register and doing four MACs in one instruction removes most of that overhead. This is the same idea as Arm `SDOT` and the RISC-V P-extension, explored here end to end: model, quantization, firmware, ISA extension, verification, measurement.

## The instruction

```
mac4.i8 rd, rs1, rs2        # custom-0 opcode (0x0B), R-type, funct3 = 0, funct7 = 0
    rd <- rd + sum_{i=0..3} int8(rs1.byte[i]) * int8(rs2.byte[i])
```

| 31:25 | 24:20 | 19:15 | 14:12 | 11:7 | 6:0 |
|---|---|---|---|---|---|
| funct7 = 0 | rs2 | rs1 | funct3 = 0 | rd (accumulator in and out) | opcode = 0x0B |

It lives in the custom-0 opcode space that the RISC-V specification reserves for vendor extensions, so it cannot collide with a standard instruction. The firmware emits it with the assembler's `.insn r` directive, so no compiler or assembler changes are needed.

## Results

100 test images, RV32IM, Spike. Instruction counts are exact (`minstret`).

| Build | Instructions / inference | vs best scalar |
|---|---:|---:|
| scalar, `-O2` | 348,460 | 0.78× |
| scalar, `-O3 -funroll-loops` | 348,274 | 0.78× |
| **scalar, hand-unrolled ×4 (best baseline)** | **272,556** | 1.00× |
| `mac4.i8`, `-O2` | 106,824 | 2.55× |
| `mac4.i8`, `-O3 -funroll-loops` | 73,801 | 3.69× |
| **`mac4.i8`, hand-unrolled ×4** | **73,197** | **3.72×** |

Per layer (instructions per inference, best scalar vs best custom):

| Layer | Scalar | `mac4.i8` | Reduction |
|---|---:|---:|---:|
| conv1 (K=12) | 23,572 | 18,079 | 1.30× |
| conv2 (K=72) | 234,725 | 47,056 | 4.99× |
| fc (K=144) | 7,675 | 1,478 | 5.19× |
| im2col, pooling | 6,584 | 6,584 | 1.00× |
| **total** | **272,556** | **73,197** | **3.72×** |

* The whole network gains less than conv2 because im2col, pooling and the requantization inside each layer are unchanged (Amdahl's law). conv1's requantization is now the next bottleneck.
* The scalar program spends 5.56 instructions per MAC; with `mac4.i8` it spends 1.49.
* **Accuracy:** float and int8 both reach 97.56% on the 450-image test split (95% CI about ±1.4%).
* **Estimated energy:** about 3.7× lower per inference. This comes from an analytical model (Horowitz ISSCC 2014 per-operation energies plus an assumed fetch/decode overhead, swept from 3 to 10 pJ per instruction). **It is an estimate, not a measurement.**
* A full table with the instruction mix is in [`results/summary.md`](results/summary.md).

## How it works

```
model/train_quantize.py   numpy CNN (8x8 digits) -> int8 post-training quantization
        |                 -> bit-exact integer reference + C headers
        v
sw/*.c, *.S, link.ld      bare-metal RV32IM firmware, built with clang
        |                 6 variants: {scalar, mac4.i8} x {-O2, -O3 unroll, hand-unroll x4}
        v
spike + libmac4.so        simulator with the custom instruction loaded as a plugin
        |
        v
scripts/run_all.py        runs every build, checks outputs are bit-exact vs the reference,
                          counts instructions (minstret + trace), applies the energy model
```

**Network:** conv1 3×3 (1→8) → ReLU → conv2 3×3 (8→16) → ReLU → max-pool 2×2 → FC 144→10, about 49k MACs per image, 2.7 KB of int8 weights.

**Quantization:** post-training, symmetric, int8. Weights are per-output-channel, activations per-tensor (99.9th-percentile calibration), biases int32. Each layer requantizes with a fixed-point multiplier: `out = clamp((acc * M + 2^23) >> 24, 0, 127)`. There is no floating point on the target.

**Fair comparison:** the scalar and custom firmware are the same source file; only `dot()` differs. The baseline is the best of three scalar builds, including a hand-unrolled one, because the compiler alone leaves the loop at about 7 instructions per MAC.

## Repository layout

```
model/train_quantize.py   training, quantization, integer reference, header export
spike_ext/mac4.cc         Spike plugin implementing mac4.i8 (semantics + disassembly)
sw/main.c                 firmware: int8 CNN, instruction counting (minstret), HTIF output
sw/crt0.S, sw/link.ld     start-up code and linker script (RAM at 0x80000000)
sw/Makefile               builds the 6 firmware variants with clang
sw/gen/                   generated: model_data.h, test_data.h, golden_logits.txt
scripts/run_all.py        build + run + verify + measure
scripts/energy_model.py   analytical energy model (assumptions documented in the file)
scripts/make_plot.py      results chart
scripts/build_spike.sh    builds Spike from source
results/                  results.json, summary.md, results.png, raw run logs
```

## Quick start

Tested on Ubuntu under WSL2 with clang 21 and GCC 15.

**1. Install dependencies**

```bash
sudo apt-get update
sudo apt-get install -y build-essential git clang lld llvm device-tree-compiler libboost-regex-dev python3-numpy python3-sklearn python3-matplotlib
```

**2. Build Spike** (a few minutes; clones into `./spike-src`)

```bash
bash scripts/build_spike.sh $HOME/spike-install
```

**3. Run the experiment**

```bash
export SPIKE_PREFIX=$HOME/spike-install
export SPIKE_SRC=$PWD/spike-src
python3 scripts/run_all.py      # builds the plugin and firmware, runs and verifies all 6 builds
python3 scripts/make_plot.py    # writes results/results.png
```

A successful run prints six lines ending in `bit-exact=True`. The trained model is already included in `sw/gen/`; to retrain it, run `python3 model/train_quantize.py`.

**Run a single build by hand**

```bash
SPIKE=$HOME/spike-install/bin/spike
$SPIKE --isa=rv32im sw/build/scalar_U4.elf | sed -n '3,4p'
$SPIKE --isa=rv32im --extlib=sw/build/libmac4.so --extension=mac4 sw/build/custom_U4.elf | sed -n '3,4p'
```
Each `IMG` line shows: image index, true label, predicted label, instructions used, then the ten int32 logits. The logits are identical in both runs; only the instruction count differs. A `custom_*` program run without the plugin traps on the unknown instruction, as expected.

## Verification

* The numpy integer reference and the C firmware compute the same integer pipeline. All six builds reproduce the reference's int32 logits exactly on all 100 embedded test images.
* Instruction counts come from the `minstret` CSR, with the cost of reading the counter calibrated and subtracted. An independent `spike -l` trace of the layer functions agrees to within 8-14 instructions.
* The executed `mac4.i8` count (12,264 per inference) matches the expected 1,536 + 10,368 + 360 from the layer shapes.
* Instruction counts vary by only 0.02% across images.

## Limitations

* **Spike is a functional simulator.** It gives exact instruction counts but no cycles, cache or memory effects. The headline is an instruction-count reduction; it becomes a time speedup only if `mac4.i8` executes in about one cycle and memory is not the bottleneck.
* **Energy is a first-order model**, not validated against silicon.
* **No hardware implementation yet.** Area, timing and the extra register-file read port needed because `rd` is also an input are not evaluated.
* **Small workload:** 8×8 digits, about 49k MACs per inference.
* The baseline is scalar RV32IM; there is no comparison with the RISC-V vector (RVV) or packed-SIMD (P) extensions.
* The compiler does not use the instruction automatically; it is issued through inline assembly.

## Future work

1. Implement `mac4.i8` in RTL on an open core (Rocket via RoCC, or CV32E40P/Ibex) and simulate with Verilator for real cycle counts.
2. Synthesize with Yosys/OpenROAD to replace the energy model with area, timing and power numbers.
3. Compare against RVV and P-extension dot-product instructions; sweep lanes and bit-width (int4).
4. Fuse requantization into the instruction flow to attack the next bottleneck.
5. Scale up to a larger TinyML network (for example, MLPerf Tiny).

## Development notes

I built this project with the help of an AI assistant and then ran, verified and studied it myself. All reported numbers come from the scripts in this repository and can be reproduced with the steps above.

## References

* RISC-V ISA specification: base integer ISA, M extension, custom extension space.
* M. Horowitz, *Computing's energy problem (and what we can do about it)*, ISSCC 2014.
* B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.
* Spike: <https://github.com/riscv-software-src/riscv-isa-sim>

## License

MIT. See [LICENSE](LICENSE).

## Author

Divyam Kabra, [@Divyam-Kabra](https://github.com/Divyam-Kabra)
