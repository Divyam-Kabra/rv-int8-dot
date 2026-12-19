# Builds the firmware variants: {scalar,custom} x {O2,O3U,U4}
#   O2  : clang -O2
#   O3U : clang -O3 -funroll-loops
#   U4  : clang -O2 with the dot-product loop hand-unrolled by 4 (-DUNROLL4)
# The "scalar" and "custom" builds share every line of code except dot().
CC      = clang
CFLAGS  := --target=riscv32 -march=rv32im -mabi=ilp32 -mno-relax -ffreestanding -fno-builtin \
           -fno-strict-aliasing -nostdlib -fuse-ld=lld -Wall -Wextra -I.
LDFLAGS := -Wl,-T,link.ld -Wl,--no-gc-sections
OUT     := build
EXTRA   :=

FLAGS_O2  := -O2
FLAGS_O3U := -O3 -funroll-loops
FLAGS_U4  := -O2 -DUNROLL4

ELFS := $(foreach v,scalar custom,$(foreach o,O2 O3U U4,$(OUT)/$(v)_$(o).elf))
DEPS := main.c crt0.S link.ld gen/model_data.h gen/test_data.h

all: $(ELFS)

$(OUT)/scalar_%.elf: $(DEPS)
	@mkdir -p $(OUT); $(CC) $(CFLAGS) $(FLAGS_$*) $(EXTRA) $(LDFLAGS) crt0.S main.c -o $@
$(OUT)/custom_%.elf: $(DEPS)
	@mkdir -p $(OUT); $(CC) $(CFLAGS) $(FLAGS_$*) -DUSE_CUSTOM $(EXTRA) $(LDFLAGS) crt0.S main.c -o $@

clean:
	rm -rf build build_trace
