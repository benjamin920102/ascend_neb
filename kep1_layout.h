#pragma once
#include <stddef.h>
#include <stdint.h>

namespace kep1 {
constexpr int Samples = 16;
constexpr int DenseTiles = 12;
constexpr int BackTiles = 3 * DenseTiles;
constexpr int DenseK = 64;
constexpr int DenseN = 64;
constexpr size_t GradientBytes = 104064;
constexpr size_t SampleBytes = 128 * 1024;
constexpr size_t SampleIndicesOffset = GradientBytes + Samples * SampleBytes;
constexpr size_t ScratchBytes = SampleIndicesOffset + 128;
constexpr size_t LeftTileBytes = Samples * DenseK / 2;
constexpr size_t RightTileBytes = DenseK * DenseN / 2;
constexpr size_t SumTileBytes = Samples * DenseN * sizeof(int32_t);
constexpr int ModelBytes = 26000;
constexpr int ControlHeaderBytes = 80;
constexpr int ControlRowCountOffset = ControlHeaderBytes;
constexpr int ControlSampleBlockOffset = ControlRowCountOffset + 4;
constexpr int ControlBytes = 128;
constexpr int ResultBytes = 128;
constexpr int MaxBatch = 16;
}
