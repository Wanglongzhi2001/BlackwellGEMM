NVCC ?= nvcc
TARGET := test
SRC := main.cu
GENCODE := -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS := -O3 -std=c++17 $(GENCODE)
LDLIBS := -lcublas -lcublasLt -lcuda

.PHONY: compile run

compile:
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET) $(LDLIBS)

run: compile
	./$(TARGET)
