#!/usr/bin/env python3
"""Build everything, run all firmware variants on Spike, verify, and collect results.

Environment:
  SPIKE_PREFIX   install prefix of a Spike build (default: ~/spike-install)
  SPIKE_SRC      Spike source tree incl. build/ dir, for plugin headers (default: ~/spike-src)
Outputs:
  results/results.json, results/summary.md, results/runs/*.txt
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from energy_model import energy_pj, E_OVERHEAD  # noqa: E402

PREFIX = os.environ.get("SPIKE_PREFIX") or next(
    p for p in ("/home/claude/build/spike-install", os.path.expanduser("~/spike-install")) if os.path.isdir(p))
SRC = os.environ.get("SPIKE_SRC") or next(
    p for p in ("/home/claude/build/riscv-isa-sim", os.path.expanduser("~/spike-src")) if os.path.isdir(p))
SPIKE = os.path.join(PREFIX, "bin", "spike")
SW = os.path.join(ROOT, "sw")
RES = os.path.join(ROOT, "results")
os.makedirs(os.path.join(RES, "runs"), exist_ok=True)
VARIANTS = ["scalar_O2", "scalar_O3U", "scalar_U4", "custom_O2", "custom_O3U", "custom_U4"]
STAGES = ["im2col1", "conv1", "im2col2", "conv2", "pool", "fc"]
N_TRACE = 3                              # images traced for the instruction-class mix


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw)


def build_plugin():
    out = os.path.join(SW, "build", "libmac4.so")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    S = SRC   # Spike does not install its C++ headers, so build the plugin against the source tree
    inc = [f"-I{S}/riscv", f"-I{S}/fesvr", f"-I{S}/softfloat", f"-I{S}/berkeley-softfloat-3/source/include",
           f"-I{S}/build", f"-I{S}/disasm", f"-I{S}"]
    src = os.path.join(ROOT, "spike_ext", "mac4.cc")
    sh(["g++", "-shared", "-fPIC", "-std=c++2a", "-O2", "-Wall", *inc, src, "-o", out])
    return out


def spike_cmd(elf, plugin, extra=()):
    cmd = [SPIKE, "--isa=rv32im"]
    if "custom" in os.path.basename(elf):
        cmd += [f"--extlib={plugin}", "--extension=mac4"]
    return cmd + list(extra) + [elf]


def parse(stdout):
    r = {"images": [], "stages": {}}
    for line in stdout.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "IMG":
            r["images"].append({"idx": int(t[1]), "label": int(t[2]), "pred": int(t[3]),
                                "instr": int(t[4]), "logits": [int(v) for v in t[5:15]]})
        elif t[0] == "STAGE":
            r["stages"][t[1]] = int(t[2])
        elif t[0] == "OVH":
            r["ovh"] = int(t[1])
        elif t[0] == "DONE":
            r["done"] = True
    return r


def classify(raw):
    opc = raw & 0x7F
    if opc == 0x03: return "load"
    if opc == 0x23: return "store"
    if opc == 0x33: return "mul" if (raw >> 25) == 1 else "alu"
    if opc in (0x13, 0x37, 0x17): return "alu"
    if opc in (0x63, 0x6F, 0x67): return "branch"
    if opc in (0x73, 0x0F): return "csr"
    if opc == 0x0B: return "mac4"
    raise ValueError(f"unclassified instruction 0x{raw:08x}")


def function_ranges(elf):
    out = sh(["llvm-nm", "-S", "--defined-only", elf]).stdout
    rng = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 4 and p[3] in STAGES:
            a = int(p[0], 16); rng[p[3]] = (a, a + int(p[1], 16))
    assert set(rng) == set(STAGES), rng
    return rng


def class_mix(elf, plugin):
    """Run N_TRACE images with an instruction trace; count executed instructions per class."""
    rng = function_ranges(elf)
    log = os.path.join(RES, "runs", "trace.tmp")
    sh(spike_cmd(elf, plugin, [f"--log={log}", "-l"]))
    pat = re.compile(r"core\s+\d+:\s+(?:\d+\s+)?0x([0-9a-f]+)\s+\(0x([0-9a-f]+)\)")
    per_stage = {s: {} for s in STAGES}
    with open(log) as fh:
        for line in fh:
            m = pat.match(line)
            if not m:
                continue
            pc, raw = int(m.group(1), 16), int(m.group(2), 16)
            for s, (lo, hi) in rng.items():
                if lo <= pc < hi:
                    c = classify(raw)
                    per_stage[s][c] = per_stage[s].get(c, 0) + 1
                    break
    os.remove(log)
    return per_stage


def main():
    plugin = build_plugin()
    sh(["make", "-C", SW])
    sh(["make", "-C", SW, "OUT=build_trace", f"EXTRA=-DN_RUN={N_TRACE}"])

    golden = [list(map(int, l.split())) for l in open(os.path.join(SW, "gen", "golden_logits.txt"))]
    labels = [int(l) for l in open(os.path.join(SW, "gen", "labels.txt"))]
    results = {"variants": {}, "n_images": len(golden)}

    for v in VARIANTS:
        elf = os.path.join(SW, "build", f"{v}.elf")
        p = sh(spike_cmd(elf, plugin))
        open(os.path.join(RES, "runs", f"{v}.txt"), "w").write(p.stdout)
        r = parse(p.stdout)
        assert r.get("done") and len(r["images"]) == len(golden), f"{v}: incomplete run"
        exact = all(im["logits"] == golden[im["idx"]] for im in r["images"])
        correct = sum(im["pred"] == im["label"] for im in r["images"])
        n = len(r["images"])
        per_img = [im["instr"] for im in r["images"]]
        assert (max(per_img) - min(per_img)) < 0.01 * min(per_img), "instruction count should be nearly data independent"
        r.update(bit_exact=exact, correct=correct, n=n,
                 instr_per_image=sum(per_img) / n,
                 stage_per_image={s: r["stages"][s] / n for s in STAGES})
        # instruction-class mix from a traced run
        telf = os.path.join(SW, "build_trace", f"{v}.elf")
        mix = class_mix(telf, plugin)
        r["class_mix_per_image"] = {s: {c: k / N_TRACE for c, k in d.items()} for s, d in mix.items()}
        tot = {}
        for d in r["class_mix_per_image"].values():
            for c, k in d.items():
                tot[c] = tot.get(c, 0) + k
        r["class_total_per_image"] = tot
        r["energy_nJ_per_image"] = {k: energy_pj(tot, k) / 1000 for k in E_OVERHEAD}
        r.pop("images"); r.pop("stages")
        results["variants"][v] = r
        print(f"{v:11s} instr/img {r['instr_per_image']:9.0f}  bit-exact={exact}  "
              f"acc={correct}/{n}  trace-instr/img={sum(tot.values()):.0f}")

    V = results["variants"]
    bname = min((v for v in VARIANTS if v.startswith("scalar")), key=lambda v: V[v]["instr_per_image"])
    cname = min((v for v in VARIANTS if v.startswith("custom")), key=lambda v: V[v]["instr_per_image"])
    base = V[bname]
    results["best_baseline"], results["best_custom"] = bname, cname
    for v, r in V.items():
        r["speedup_instr_vs_best_baseline"] = base["instr_per_image"] / r["instr_per_image"]
        r["energy_ratio_mid_vs_best_baseline"] = base["energy_nJ_per_image"]["mid"] / r["energy_nJ_per_image"]["mid"]
    json.dump(results, open(os.path.join(RES, "results.json"), "w"), indent=2)

    # ---- summary table
    L = ["| Variant | Instr / inference | vs best scalar | Est. energy / inference (nJ, low-mid-high overhead) | Energy ratio (mid) | Bit-exact vs reference | Accuracy |",
         "|---|---:|---:|---|---:|:---:|---:|"]
    for v in VARIANTS:
        r = V[v]; e = r["energy_nJ_per_image"]
        L.append(f"| {v} | {r['instr_per_image']:,.0f} | {r['speedup_instr_vs_best_baseline']:.2f}x | "
                 f"{e['low']:.0f} / {e['mid']:.0f} / {e['high']:.0f} | {r['energy_ratio_mid_vs_best_baseline']:.2f}x | "
                 f"{'yes' if r['bit_exact'] else 'NO'} | {r['correct']}/{r['n']} |")
    L += ["", "Per-stage instructions per inference:", "",
          "| Stage | " + " | ".join(VARIANTS) + " |", "|---|" + "---:|" * len(VARIANTS)]
    for s in STAGES:
        L.append(f"| {s} | " + " | ".join(f"{V[v]['stage_per_image'][s]:,.0f}" for v in VARIANTS) + " |")
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
