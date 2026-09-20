# Reference build.  -ffast-math is deliberately NOT used: the parity check
# against PyTorch is the contract, and reassociation would break it.
CC      ?= gcc
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra -Wpedantic -fno-fast-math -pthread
LDFLAGS ?= -pthread

ARCH_FLAGS ?=

OBJS = pdpnet.o
BIN  = pdpnet_parity

all: $(BIN)

%.o: %.c pdpnet.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) -c $< -o $@

$(BIN): main_parity.o $(OBJS)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $^ -o $@ $(LDFLAGS) -lm

# Cross-build for the deployment target.  This is the build that actually
# compiles the NEON path -- the host build never does, so a host-only parity
# check says nothing about the kernels that will ship.
#
#   make aarch64
#   qemu-aarch64-static -L /usr/aarch64-linux-gnu ./pdpnet_parity_aarch64 \
#       model.bin in.f32 out.f32 64 1
#
# qemu validates *correctness* of the NEON kernels, not speed; emulated
# timings are meaningless and must not be quoted as A53 numbers.
AARCH64_CC     ?= aarch64-linux-gnu-gcc
AARCH64_FLAGS  ?= -mcpu=cortex-a53 -mtune=cortex-a53

aarch64:
	$(MAKE) clean
	$(MAKE) CC=$(AARCH64_CC) ARCH_FLAGS="$(AARCH64_FLAGS)" BIN=pdpnet_parity_aarch64
	@echo
	@echo "NEON FMLA instructions emitted:"
	@aarch64-linux-gnu-objdump -d pdpnet.o | grep -cE 'fmla[[:space:]]+v[0-9]+\.4s' || true

clean:
	rm -f *.o $(BIN) pdpnet_parity_aarch64

.PHONY: all clean aarch64
