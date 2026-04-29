# Makefile for cuda-connect4-gpu-vs-gpu
#
# Targets:
#   make            build everything
#   make play       run a single MCTS-vs-Minimax match
#   make tournament run 5 matches alternating who goes first
#   make clean      remove build artifacts

CUDA_PATH ?= /usr/local/cuda
NVCC      ?= $(CUDA_PATH)/bin/nvcc
CXX       ?= g++

GPU_ARCH  ?= sm_60 sm_70 sm_75 sm_80 sm_86
NVCC_GENCODES := $(foreach a,$(GPU_ARCH),-gencode arch=compute_$(a:sm_%=%),code=$(a))

CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Isrc -I$(CUDA_PATH)/include
NVCCFLAGS := -O3 -std=c++17 -Isrc -I$(CUDA_PATH)/include $(NVCC_GENCODES) \
             --compiler-options "-Wall,-Wextra"
LDFLAGS   := -L$(CUDA_PATH)/lib64 -lcudart -lcurand

SRC_DIR   := src
BUILD_DIR := build
BIN_DIR   := bin

# Shared object files.
COMMON_OBJS := $(BUILD_DIR)/board.o $(BUILD_DIR)/board_device.o
PLAYER_OBJS := $(BUILD_DIR)/main_player.o
ARBITER_OBJS := $(BUILD_DIR)/main_arbiter.o

MCTS_BIN     := $(BIN_DIR)/player_mcts
MINIMAX_BIN  := $(BIN_DIR)/player_minimax
ARBITER_BIN  := $(BIN_DIR)/arbiter

.PHONY: all clean dirs play tournament

all: dirs $(MCTS_BIN) $(MINIMAX_BIN) $(ARBITER_BIN)

dirs:
	@mkdir -p $(BUILD_DIR) $(BIN_DIR) games

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(MCTS_BIN): $(COMMON_OBJS) $(PLAYER_OBJS) $(BUILD_DIR)/mcts_strategy.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

$(MINIMAX_BIN): $(COMMON_OBJS) $(PLAYER_OBJS) $(BUILD_DIR)/minimax_strategy.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

$(ARBITER_BIN): $(COMMON_OBJS) $(ARBITER_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

play: all
	./$(ARBITER_BIN) --p1 ./$(MCTS_BIN) --p2 ./$(MINIMAX_BIN) \
	    --game-dir games/match_mcts_vs_minimax

tournament: all
	./scripts/run_tournament.sh

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)
