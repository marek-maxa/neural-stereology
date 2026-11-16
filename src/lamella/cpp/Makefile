# Build the Feret projection tools against an installed voro++ library.
#
#   make                          # voro++ installed under /usr/local
#   make VORO_PREFIX=/opt/voro++  # custom installation prefix
#   make OUT=/tmp/feret           # write binaries elsewhere (default: this directory)

VORO_PREFIX ?= /usr/local
OUT ?= .
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17

# Headers are installed either directly under include/ (CMake) or under include/voro++/ (Makefile, distros).
VORO_INC = -I$(VORO_PREFIX)/include -I$(VORO_PREFIX)/include/voro++
VORO_LIB = -L$(VORO_PREFIX)/lib64 -L$(VORO_PREFIX)/lib -lvoro++

TARGETS = $(OUT)/Feret $(OUT)/Feret_tiny

all: $(TARGETS)

$(OUT)/%: %.cpp
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) $(VORO_INC) -o $@ $< $(VORO_LIB)

clean:
	rm -f $(TARGETS)

.PHONY: all clean
