CC := gcc
CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc

CFLAGS := -std=c11 -O3 -march=native -Wall -Wextra -fPIC -Iinclude -Isrc -I$(CUDA_HOME)/include
NVCCFLAGS := -arch=sm_86 -O3 --extra-device-vectorization -Iinclude -Isrc -Isrc/kernels -Xcompiler -O3,-march=native,-Wall,-Wextra,-fPIC
NVCC_FASTMATH := -ftz=true -prec-div=false -prec-sqrt=false
LDFLAGS := -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64
NVCC_LDFLAGS := -L$(CUDA_HOME)/lib64 -Xlinker -rpath,$(CUDA_HOME)/lib64
LDLIBS := -lcudart -lstdc++ -lm -lpthread

BUILD := build
C_SRCS := $(wildcard src/*.c) $(wildcard src/*/*.c)
CU_SRCS := $(wildcard src/kernels/*.cu) $(wildcard src/kernels/*/*.cu)
OBJS := $(C_SRCS:src/%.c=$(BUILD)/%.o) $(CU_SRCS:src/kernels/%.cu=$(BUILD)/kernels/%.o)
TEST_SRCS := $(wildcard tests/test_*.c)
TESTS := $(TEST_SRCS:tests/%.c=$(BUILD)/tests/%)
TEST_UTIL_OBJS := $(patsubst tests/util/%.c,$(BUILD)/tests/util/%.o,$(wildcard tests/util/*.c)) \
                  $(patsubst tests/util/%.cu,$(BUILD)/tests/util/%.o,$(wildcard tests/util/%.cu))
TOOL_C_SRCS := $(wildcard tools/*.c)
TOOL_CU_SRCS := $(wildcard tools/*.cu)
TOOLS := $(TOOL_C_SRCS:tools/%.c=$(BUILD)/%) $(TOOL_CU_SRCS:tools/%.cu=$(BUILD)/%)
LIB := $(BUILD)/libqwen.a
SHARED_LIB := $(BUILD)/libqwen.so

.PHONY: all server test gates clean

all: $(LIB) $(SHARED_LIB) $(TESTS) $(TOOLS)

server: $(LIB)
	cd server-rs && cargo build --release
	cp -f server-rs/target/release/qwen-server qwen-server.tmp && mv -f qwen-server.tmp qwen-server

$(LIB): $(OBJS)
	@mkdir -p $(@D)
	rm -f $@
	ar rcs $@ $^

$(SHARED_LIB): $(OBJS)
	@mkdir -p $(@D)
	$(CC) -shared -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(BUILD)/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/kernels/%.o: src/kernels/%.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -MMD -MP -c $< -o $@

# Keep ALL LLM trunk TUs (decode + prefill + sampler) 100% strict IEEE for lossless logit/KL parity.
# Only vision*.o (standalone ViT image encoder, pooler cos=0.99927) uses relaxed div/sqrt/ftz (-22 ms on 1080p).
VISION_CU_SRCS := $(wildcard src/kernels/vision.cu) $(wildcard src/kernels/vision/*.cu)
FAST_MATH_OBJS := $(VISION_CU_SRCS:src/kernels/%.cu=$(BUILD)/kernels/%.o)
$(FAST_MATH_OBJS): NVCCFLAGS += $(NVCC_FASTMATH)

$(BUILD)/tests/util/%.o: tests/util/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -Isrc -MMD -MP -c $< -o $@

$(BUILD)/tests/util/%.o: tests/util/%.cu
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -Isrc -MMD -MP -c $< -o $@

$(BUILD)/tests/%: tests/%.c $(TEST_UTIL_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -Isrc -Itests/util -MMD -MP $< -o $@ $(TEST_UTIL_OBJS) $(LIB) $(LDFLAGS) $(LDLIBS)

$(BUILD)/%: tools/%.c $(LIB)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -Isrc -MMD -MP $< -o $@ $(LIB) $(LDFLAGS) $(LDLIBS)

$(BUILD)/%: tools/%.cu $(LIB)
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -Isrc -MMD -MP $< -o $@ $(LIB) $(NVCC_LDFLAGS) $(LDLIBS)

test: all
	tests/run_all.sh

gates: all
	tests/run_gates.sh

clean:
	rm -rf $(BUILD)

-include $(OBJS:.o=.d) $(TEST_UTIL_OBJS:.o=.d) $(TESTS:=.d) $(TOOLS:=.d)
