ROOT_DIR := $(realpath ..)
include $(ROOT_DIR)/config.mk

all: kernel runtime hip

kernel:
	$(MAKE) -C kernel

runtime:
	$(MAKE) -C runtime

hip:
	$(MAKE) -C runtime/stub
	$(MAKE) -C hip

clean:
	$(MAKE) -C kernel clean
	$(MAKE) -C runtime clean
	$(MAKE) -C hip clean

.PHONY: all kernel runtime hip clean
