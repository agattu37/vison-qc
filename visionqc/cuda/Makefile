cpu: main.cpp padim.hpp input.hpp
	g++ -std=c++17 -O3 -Wall -Wextra -fopenmp main.cpp -o cpu

gpu: main.cpp padim.hpp input.hpp score.cu
	nvcc -x cu -std=c++17 -O3 -arch=native -Xcompiler=-fopenmp main.cpp -o gpu

includes = $(shell python -m pybind11 --includes)
module = qc$(shell python3-config --extension-suffix)
bridge: bridge.cpp main.cpp padim.hpp score.cu
	g++ -DWITH_GPU -std=c++17 -O3 -fopenmp -fPIC $(includes) -c bridge.cpp -o bridge.o
	nvcc -arch=native -std=c++17 -O3 -Xcompiler=-fPIC,-fopenmp -shared score.cu bridge.o -o $(module)
