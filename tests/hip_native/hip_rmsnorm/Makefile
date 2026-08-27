ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := hip_rmsnorm
SRC_DIR := $(VORTEX_HOME)/tests/hip_native/$(PROJECT)
SRCS := $(SRC_DIR)/main.cpp
VX_SRCS := $(SRC_DIR)/kernel.cpp
OPTS ?= -r8 -c32

include ../common.mk
