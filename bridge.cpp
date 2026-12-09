#include <acl/acl_rt.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "kep1_layout.h"

extern "C" void neb_prepare_vector_launch(uint32_t, aclrtStream, void *, void *, void *, void *, void *);
extern "C" void neb_pack_weights_launch(aclrtStream, void *, void *);
extern "C" void neb_backward_launch(uint32_t, aclrtStream, void *, void *, void *, void *, void *, void *);
extern "C" void neb_finish_launch(uint32_t, aclrtStream, void *, void *, void *, void *);
extern "C" void neb_cube_launch(uint32_t, aclrtStream, void *, void *, void *, void *, void *, void *, uint32_t, uint32_t);
extern "C" size_t neb_tiling_size();
extern "C" int neb_tiling(void *, size_t, uint32_t *, size_t *);

namespace {
thread_local std::string error;

void check(aclError code, const char *op) {
    if (code != ACL_SUCCESS)
        throw std::runtime_error(std::string(op) + ": " + std::to_string(code));
}

struct DeviceBuffer {
    void *ptr = nullptr;
    size_t size = 0;

    ~DeviceBuffer() {
        if (ptr) aclrtFree(ptr);
    }

    void allocate(size_t bytes) {
        check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        size = bytes;
    }

    void write(const void *data, size_t bytes) {
        check(aclrtMemcpy(ptr, size, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy to NPU");
    }
};

// Each stream owns every buffer that a kernel may write.
struct ScanLane {
    aclrtStream stream = nullptr;
    std::array<aclrtEvent, 6> timeline{};
    DeviceBuffer control, workspace, results;
    DeviceBuffer left, sums, cube_workspace;
    DeviceBuffer back_left, back_right, back_sums;

    ~ScanLane() {
        if (stream) aclrtSynchronizeStream(stream);
        for (auto event : timeline) if (event) aclrtDestroyEvent(event);
        if (stream) aclrtDestroyStream(stream);
    }

    void init(size_t batch, size_t cube_workspace_size) {
        check(aclrtCreateStream(&stream), "aclrtCreateStream");
        control.allocate(kep1::ControlBytes);
        workspace.allocate(batch * kep1::ScratchBytes);
        results.allocate(batch * kep1::ResultBytes);
        left.allocate(batch * kep1::DenseTiles * kep1::LeftTileBytes);
        sums.allocate(batch * kep1::DenseTiles * kep1::SumTileBytes);
        back_left.allocate(batch * 3 * kep1::LeftTileBytes);
        back_right.allocate(batch * kep1::DenseTiles * kep1::RightTileBytes);
        back_sums.allocate(batch * kep1::BackTiles * kep1::SumTileBytes);
        cube_workspace.allocate(cube_workspace_size ? cube_workspace_size : 512);
    }

    void record(size_t index) {
        auto &event = timeline[index];
        if (!event) check(aclrtCreateEventWithFlag(&event, ACL_EVENT_TIME_LINE), "aclrtCreateEventWithFlag");
        check(aclrtRecordEvent(event, stream), "aclrtRecordEvent");
    }

    void elapsed(size_t first, size_t end, float *milliseconds) {
        check(aclrtEventElapsedTime(milliseconds, timeline[first], timeline[end]), "aclrtEventElapsedTime");
    }

    void read(uint32_t count, void *output, float *timing) {
        if (timing) {
            elapsed(0, 5, timing);
            elapsed(1, 2, timing + 1);
            elapsed(3, 4, timing + 2);
            elapsed(0, 1, timing + 3);
            elapsed(2, 3, timing + 4);
            elapsed(4, 5, timing + 5);
        }
        const size_t size = count * kep1::ResultBytes;
        check(aclrtMemcpy(output, size, results.ptr, size, ACL_MEMCPY_DEVICE_TO_HOST), "copy NPU results");
    }
};

struct Engine {
    aclrtContext context = nullptr;
    struct ModelBuffers {
        DeviceBuffer weights, right;
        std::array<uint8_t, kep1::ModelBytes> loaded_weights;
        bool has_weights = false;

        void cache(const void *source, bool changed) {
            if (changed) {
                std::memcpy(loaded_weights.data(), source, loaded_weights.size());
                has_weights = true;
            }
        }
    };
    struct Buffers {
        DeviceBuffer rows[2], tiling;
        ModelBuffers models[2];
    };
    std::unique_ptr<Buffers> buffers;
    std::unique_ptr<ScanLane> primary, secondary;
    bool initialized = false;
    uint32_t cube_cores = 0;
    uint32_t counts[2] = {};
    size_t cube_workspace_size = 0;

    ~Engine() {
        if (context) aclrtSetCurrentContext(context);
        secondary.reset();
        primary.reset();
        buffers.reset();
        if (context) aclrtDestroyContext(context);
        if (initialized) aclFinalize();
    }

    uint32_t batch_limit() const {
        return std::min(cube_cores, uint32_t(kep1::MaxBatch));
    }

    std::unique_ptr<ScanLane> create_lane() const {
        auto lane = std::make_unique<ScanLane>();
        lane->init(batch_limit(), cube_workspace_size);
        return lane;
    }

    void init(int device) {
        check(aclInit(nullptr), "aclInit");
        initialized = true;
        check(aclrtSetDevice(device), "aclrtSetDevice");
        check(aclrtCreateContext(&context, device), "aclrtCreateContext");
        const size_t tiling_size = neb_tiling_size();
        std::vector<uint32_t> tiling((tiling_size + 3) / 4, 0);
        if (neb_tiling(tiling.data(), tiling_size, &cube_cores, &cube_workspace_size) != 0 || !cube_cores)
            throw std::runtime_error("INT4 Cube tiling failed");
        buffers = std::make_unique<Buffers>();
        for (auto &model : buffers->models) {
            model.weights.allocate(kep1::ModelBytes);
            model.right.allocate(2 * kep1::DenseTiles * kep1::RightTileBytes);
        }
        buffers->tiling.allocate(tiling_size);
        buffers->tiling.write(tiling.data(), tiling_size);
        primary = create_lane();
        secondary = create_lane();
    }

    void begin(uint32_t count) {
        if (count > batch_limit()) throw std::runtime_error("batch exceeds visible AIC cores");
        check(aclrtSetCurrentContext(context), "aclrtSetCurrentContext");
    }

    bool configure(ScanLane &lane, uint32_t slot, const void *weights, const void *control) {
        if (!counts[slot]) throw std::runtime_error("dataset missing");
        auto &model = buffers->models[slot];
        std::array<uint8_t, kep1::ControlBytes> input{};
        std::memcpy(input.data(), control, kep1::ControlHeaderBytes);
        for (int i = 0; i < 4; i++)
            input[kep1::ControlRowCountOffset + i] = uint8_t(counts[slot] >> (8 * i));
        input[kep1::ControlSampleBlockOffset] = uint8_t(slot);
        const bool changed = !model.has_weights ||
            std::memcmp(model.loaded_weights.data(), weights, kep1::ModelBytes) != 0;
        if (changed) {
            model.has_weights = false;
            model.weights.write(weights, kep1::ModelBytes);
        }
        lane.control.write(input.data(), input.size());
        return changed;
    }

    void enqueue(ScanLane &lane, uint32_t slot, uint32_t count, bool changed_weights, bool timing) {
        auto &model = buffers->models[slot];
        auto rows = buffers->rows[slot].ptr;
        if (timing) lane.record(0);
        if (changed_weights)
            neb_pack_weights_launch(lane.stream, model.weights.ptr, model.right.ptr);
        neb_prepare_vector_launch(count, lane.stream, rows, model.weights.ptr,
                                  lane.control.ptr, lane.workspace.ptr, lane.left.ptr);
        auto cube = [&](uint32_t tiles, bool backward, DeviceBuffer &left,
                        DeviceBuffer &right, DeviceBuffer &sums) {
            for (uint32_t first = 0; first < tiles; first += cube_cores) {
                const uint32_t blocks = std::min(cube_cores, tiles - first);
                neb_cube_launch(blocks, lane.stream, left.ptr, right.ptr, sums.ptr,
                                lane.cube_workspace.ptr, buffers->tiling.ptr, model.right.ptr,
                                first, backward);
            }
        };
        if (timing) lane.record(1);
        cube(count * kep1::DenseTiles, false, lane.left, model.right, lane.sums);
        if (timing) lane.record(2);
        neb_backward_launch(count, lane.stream, rows, model.weights.ptr, lane.workspace.ptr,
                            lane.sums.ptr, lane.back_left.ptr, lane.back_right.ptr);
        if (timing) lane.record(3);
        cube(count * kep1::BackTiles, true, lane.back_left, lane.back_right, lane.back_sums);
        if (timing) lane.record(4);
        neb_finish_launch(count, lane.stream, model.weights.ptr, lane.workspace.ptr, lane.back_sums.ptr, lane.results.ptr);
        if (timing) lane.record(5);
    }
};
}

extern "C" const char *neb_last_error() { return error.c_str(); }

extern "C" void *neb_create_vector(int device) {
    try {
        if (device < 0) throw std::runtime_error("invalid NPU device");
        auto engine = std::make_unique<Engine>();
        engine->init(device);
        return engine.release();
    } catch (const std::exception &ex) {
        error = ex.what();
        return nullptr;
    }
}

extern "C" void *neb_create(int device) { return neb_create_vector(device); }

extern "C" uint32_t neb_batch_limit(const void *handle) {
    const auto &engine = *static_cast<const Engine *>(handle);
    return engine.batch_limit();
}

extern "C" int neb_upload(void *handle, uint32_t slot, const void *rows, uint32_t count) {
    try {
        if (!handle || slot >= 2 || !rows || !count)
            throw std::runtime_error("invalid dataset");
        auto &engine = *static_cast<Engine *>(handle);
        if (engine.buffers->rows[slot].ptr) throw std::runtime_error("dataset already allocated");
        check(aclrtSetCurrentContext(engine.context), "aclrtSetCurrentContext");
        const size_t size = size_t(count) * 785;
        engine.buffers->rows[slot].allocate(size);
        engine.buffers->rows[slot].write(rows, size);
        engine.counts[slot] = count;
        return 0;
    } catch (const std::exception &ex) {
        error = ex.what();
        return -1;
    }
}

// Both output planes contain count result rows, in slot order.
extern "C" int neb_scan_combined_digests(void *handle, const void *weights0, const void *weights1,
                                          const void *control, uint32_t count, void *output, float *timing) {
    try {
        if (!handle || !weights0 || !weights1 || !control || !count || count > kep1::MaxBatch || !output)
            throw std::runtime_error("invalid combined NPU batch");
        auto &engine = *static_cast<Engine *>(handle);
        engine.begin(count);
        auto &first = *engine.primary;
        auto &second = *engine.secondary;
        const bool changed0 = engine.configure(first, 0, weights0, control);
        const bool changed1 = engine.configure(second, 1, weights1, control);
        try {
            engine.enqueue(first, 0, count, changed0, timing != nullptr);
            engine.enqueue(second, 1, count, changed1, timing != nullptr);
            check(aclrtSynchronizeStream(first.stream), "KEP1 synchronize slot 0");
            check(aclrtSynchronizeStream(second.stream), "KEP1 synchronize slot 1");
        } catch (...) {
            aclrtSynchronizeStream(first.stream);
            aclrtSynchronizeStream(second.stream);
            throw;
        }
        engine.buffers->models[0].cache(weights0, changed0);
        engine.buffers->models[1].cache(weights1, changed1);
        first.read(count, output, timing);
        second.read(count, static_cast<uint8_t *>(output) + count * kep1::ResultBytes,
                    timing ? timing + 6 : nullptr);
        return 0;
    } catch (const std::exception &ex) {
        error = ex.what();
        return -1;
    }
}

extern "C" void neb_destroy(void *handle) { delete static_cast<Engine *>(handle); }
