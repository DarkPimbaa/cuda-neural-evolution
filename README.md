# CUDA Neural Network Evolution

A GPU-accelerated genetic algorithm that evolves neural networks to predict Bitcoin price movements. Runs 7,000 neural network individuals entirely on GPU using CUDA, cuBLAS, and cuRAND.

## How It Works

Each generation consists of 7,000 neural networks (4 layers, 608 neurons each) running entirely on GPU. Every individual evaluates its predictions against ~900,000 historical BTC candles. The best-performing individual survives, and its weights are mutated to create the next generation through evolutionary selection.

### Pipeline

1. **Initialization** - 7,000 individuals with random weights created on GPU via cuRAND
2. **Evaluation** - Each individual processes 900K candles using cuBLAS matrix multiplication
3. **Selection** - Best individual identified by fitness (prediction accuracy)
4. **Mutation** - Winner's weights mutated to create next generation
5. **Repeat** - Evolution continues for configurable duration

## Features

- Massively parallel execution: 7,000 neural networks evaluated simultaneously on GPU
- cuBLAS-accelerated matrix multiplication for neural network forward pass
- cuRAND for stochastic weight initialization and mutation
- Processes ~955K historical BTC candles loaded to GPU memory
- Configurable training duration, population size, and network architecture
- Custom CUDA kernels for initialization, evaluation, and selection

## Tech Stack

CUDA C++, cuBLAS, cuRAND

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (nvcc compiler)
- cuBLAS and cuRAND libraries (included with CUDA Toolkit)

## Building

```bash
make
```

## Usage

Place a `btc.csv` file with historical BTC candle data in the project root, then:

```bash
./bin/main
```

## Configuration

Key parameters in `src/main.cu`:
- `NUM_INDIVIDUOS` - Population size (default: 7,000)
- `NUM_CAMADAS` - Network layers (default: 4)
- `NUM_NEURONIOS` - Neurons per layer (default: 608, must be multiple of 16)
- `NUM_CANDLES_BATCH` - Candles per evaluation (default: 900,000)
- `TEMPO_TREINAMENTO` - Training duration in minutes

## License

MIT
