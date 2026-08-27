ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

DESTDIR ?= $(CURDIR)
VORTEX_RT_LIB ?= $(ROOT_DIR)/sw/runtime
SRC_DIR := $(VORTEX_HOME)/sw/hip/src
INC_HIP := $(VORTEX_HOME)/sw/hip/include
INC_RT  := $(VORTEX_HOME)/sw/runtime/include

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -fPIC
CXXFLAGS += -I$(INC_HIP) -I$(INC_RT)
CXXFLAGS += $(CONFIGS) $(XCONFIGS)

LDFLAGS += -shared -pthread -L$(VORTEX_RT_LIB) -lvortex
LDFLAGS += -Wl,-soname,libhip_vortex.so -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,'$$ORIGIN/../runtime'

ifdef DEBUG
	CXXFLAGS += -g -O0
else
	CXXFLAGS += -O2 -DNDEBUG
endif

PROJECT := libhip_vortex.so
SRCS := $(SRC_DIR)/hip_vortex.cpp

all: $(DESTDIR)/$(PROJECT)

$(DESTDIR)/$(PROJECT): $(SRCS)
	@mkdir -p $(DESTDIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -f $(DESTDIR)/$(PROJECT)

.PHONY: all clean
