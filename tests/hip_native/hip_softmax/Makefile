ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := hip_softmax
SRC_DIR := $(VORTEX_HOME)/tests/hip_native/$(PROJECT)
SRCS := $(SRC_DIR)/main.cpp
VX_SRCS := $(SRC_DIR)/kernel.cpp
OPTS ?= -r8 -c16

include ../common.mk
