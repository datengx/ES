# Reference build.  -ffast-math is deliberately NOT used: the parity check
# against PyTorch is the contract, and reassociation would break it.
CC      ?= gcc
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra -Wpedantic -fno-fast-math
LDFLAGS ?=

# Cross-compiling for the target:
#   make CC=aarch64-linux-gnu-gcc ARCH_FLAGS="-mcpu=cortex-a53 -mtune=cortex-a53"
ARCH_FLAGS ?=

OBJS = pdpnet.o
BIN  = pdpnet_parity

all: $(BIN)

%.o: %.c pdpnet.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) -c $< -o $@

$(BIN): main_parity.o $(OBJS)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $^ -o $@ $(LDFLAGS) -lm

clean:
	rm -f *.o $(BIN)

.PHONY: all clean
