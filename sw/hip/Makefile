ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

DESTDIR ?= $(CURDIR)

SRC_DIR := $(VORTEX_HOME)/sw/hip
VORTEX_RT_LIB ?= $(ROOT_DIR)/sw/runtime

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -I$(SRC_DIR)/include -I$(VORTEX_HOME)/sw/runtime/include
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(SW_COMMON_DIR)
CXXFLAGS += -fPIC
CXXFLAGS += $(CONFIGS)

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')
CXXFLAGS += $(XCONFIGS)

LDFLAGS += -shared -pthread -Wl,-soname,libhip_vortex.so
LDFLAGS += -L$(VORTEX_RT_LIB) -lvortex
LDFLAGS += -Wl,-rpath,'$$ORIGIN' -Wl,-rpath-link,$(VORTEX_RT_LIB)

ifdef DEBUG
	CXXFLAGS += -g -O0
else
	CXXFLAGS += -O2 -DNDEBUG
endif

PROJECT := libhip_vortex.so
SRCS := $(SRC_DIR)/src/hip.cpp

all: $(DESTDIR)/$(PROJECT)

$(VORTEX_RT_LIB)/libvortex.so:
	$(MAKE) -C $(ROOT_DIR)/sw/runtime/stub DESTDIR=$(VORTEX_RT_LIB)

$(DESTDIR)/$(PROJECT): $(SRCS) $(VORTEX_RT_LIB)/libvortex.so
	@mkdir -p $(DESTDIR)
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

clean:
	rm -f $(DESTDIR)/$(PROJECT)

.PHONY: all clean
