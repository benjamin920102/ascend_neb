#pragma once

#include "kernel_operator.h"
#include "kep1_device.h"

namespace kep1 {

class VectorPrepare {
    // Maximum over the four KEP1 Conv1D layers, with rows padded to 32 bytes.
    static constexpr int MaxPositions = 584;                  // 583 rounded to 8
    static constexpr int MaxPaddedInput = 8 * 160;             // 8 channels, length 145
    static constexpr int MaxWindows = 8 * 5 * 152;            // 8 channels, 5 taps
    static constexpr int MaxOutput = 8 * MaxPositions;        // 8 channels, length 583

    AscendC::TBuf<AscendC::TPosition::VECCALC> offsets_, input_, windows_, sums_, integer_sums_;

    template <AscendC::HardEvent Event>
    static __aicore__ inline void sync() {
        const auto id = static_cast<event_t>(::GetTPipePtr()->FetchEventID(Event));
        AscendC::SetFlag<Event>(id);
        AscendC::WaitFlag<Event>(id);
    }

    static __aicore__ inline int align_positions(int n) {
        return (n + 7) & ~7;
    }

    __aicore__ inline void convolve(const neb2_layer &layer, layer_buf &state,
                                   const __gm__ int8_t *weights) {
        // KEP1 uses unit stride and zero padding for all four convolution layers.
        const int count = align_positions(layer.conv_len);
        const int padded = align_positions(count + layer.k - 1);
        auto offsets = offsets_.Get<uint32_t>();
        auto input = input_.Get<float>();
        auto windows = windows_.Get<float>();
        auto sums = sums_.Get<float>();
        auto integer_sums = integer_sums_.Get<int32_t>();

        for (int c = 0; c < layer.cin; c++) {
            const int base = c * padded;
            for (int p = 0; p < layer.pad; p++) input.SetValue(base + p, 0.0f);
            for (int p = 0; p < layer.in_len; p++)
                input.SetValue(base + p + layer.pad, static_cast<float>(state.in[c * layer.in_len + p]));
            for (int p = layer.pad + layer.in_len; p < padded; p++)
                input.SetValue(base + p, 0.0f);
        }
        sync<AscendC::HardEvent::S_V>();
        for (int c = 0; c < layer.cin; c++)
            for (int t = 0; t < layer.k; t++)
                AscendC::Gather(windows[(c * layer.k + t) * count], input[c * padded],
                                offsets, uint32_t(t * sizeof(float)), uint32_t(count));
        AscendC::PipeBarrier<PIPE_V>();

        // All products and partial sums are exactly representable as FP32:
        // at most 40 terms, each bounded by 128 * 8 even for raw int8 inputs.
        AscendC::Duplicate(sums, 0.0f, layer.cout * count);
        AscendC::PipeBarrier<PIPE_V>();
        const int taps = layer.cin * layer.k;
        for (int j = 0; j < taps; j++) {
            const auto window = windows[j * count];
            for (int o = 0; o < layer.cout; o++)
                AscendC::Axpy(sums[o * count], window,
                              static_cast<float>(weights[o * taps + j]), count);
            // Output rows are disjoint. The next tap reads the updated sums.
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(integer_sums, sums, AscendC::RoundMode::CAST_RINT, layer.cout * count);
        sync<AscendC::HardEvent::V_S>();

        // Backward needs the unclipped y and the first maximal clipped index.
        // Process the partial final pool too, to fill y for every position.
        for (int o = 0; o < layer.cout; o++) {
            const int row = o * layer.conv_len;
            for (int first = 0; first < layer.conv_len; first += layer.pool) {
                const int end = first + layer.pool;
                int best = first;
                int best_value = -9;
                for (int p = first; p < end && p < layer.conv_len; p++) {
                    const int32_t y = rshift(integer_sums.GetValue(o * count + p), layer.s);
                    state.y[row + p] = y;
                    const int activation = clipi(y, -8, 7);
                    if (activation > best_value) {
                        best = p;
                        best_value = activation;
                    }
                }
                if (end <= layer.conv_len) {
                    const int pool = o * layer.out_len + first / layer.pool;
                    state.out[pool] = static_cast<int8_t>(best_value);
                    state.arg[pool] = row + best;
                }
            }
        }
    }

public:
    __aicore__ inline void init(AscendC::TPipe &pipe) {
        pipe.InitBuffer(offsets_, MaxPositions * sizeof(uint32_t));
        pipe.InitBuffer(input_, MaxPaddedInput * sizeof(float));
        pipe.InitBuffer(windows_, MaxWindows * sizeof(float));
        pipe.InitBuffer(sums_, MaxOutput * sizeof(float));
        pipe.InitBuffer(integer_sums_, MaxOutput * sizeof(int32_t));
        auto offsets = offsets_.Get<uint32_t>();
        for (int p = 0; p < MaxPositions; p++) offsets.SetValue(p, uint32_t(p * sizeof(float)));
    }

    __aicore__ inline void prepare(const neb2_arch *arch, work *state, const __gm__ uint8_t *row,
                                  const __gm__ int8_t *weights) {
        constexpr int dense = 4;
        for (int i = 0; i < dense; i++) {
            gather_input(arch, state, i, row);
            const auto &layer = arch->l[i];
            convolve(layer, state->b[i], weights + layer.w_off);
        }
        gather_input(arch, state, dense, row);
    }
};

} // namespace kep1
