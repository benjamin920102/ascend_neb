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
extern "C" void neb_finish_launch(uint32_t, aclrtStream, void *, void *, void *, void *, void *);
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

struct Engine {
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    struct ModelBuffers {
        DeviceBuffer weights, right;
        std::array<uint8_t, kep1::ModelBytes> loaded_weights;
        bool has_weights = false;
    };
    struct Buffers {
        DeviceBuffer rows[2], control, workspace, results;
        ModelBuffers models[2];
        DeviceBuffer left, sums, cube_workspace, tiling;
        DeviceBuffer back_left, back_right, back_sums;
    };
    std::unique_ptr<Buffers> buffers;
    std::array<aclrtEvent, 6> timeline{};
    bool initialized = false;
    uint32_t cube_cores = 0;
    uint32_t counts[2] = {};

    ~Engine() {
        if (context) aclrtSetCurrentContext(context);
        if (stream) aclrtSynchronizeStream(stream);
        for (auto event : timeline) if (event) aclrtDestroyEvent(event);
        buffers.reset();
        if (stream) aclrtDestroyStream(stream);
        if (context) aclrtDestroyContext(context);
        if (initialized) aclFinalize();
    }

    void record(size_t index) {
        auto &event = timeline[index];
        if (!event) check(aclrtCreateEventWithFlag(&event, ACL_EVENT_TIME_LINE), "aclrtCreateEventWithFlag");
        check(aclrtRecordEvent(event, stream), "aclrtRecordEvent");
    }

    void elapsed(size_t first, size_t end, float *milliseconds) {
        check(aclrtEventElapsedTime(milliseconds, timeline[first], timeline[end]), "aclrtEventElapsedTime");
    }

    void init(int device) {
        check(aclInit(nullptr), "aclInit");
        initialized = true;
        check(aclrtSetDevice(device), "aclrtSetDevice");
        check(aclrtCreateContext(&context, device), "aclrtCreateContext");
        check(aclrtCreateStream(&stream), "aclrtCreateStream");
        const size_t tiling_size = neb_tiling_size();
        std::vector<uint32_t> tiling((tiling_size + 3) / 4, 0);
        size_t workspace_size = 0;
        if (neb_tiling(tiling.data(), tiling_size, &cube_cores, &workspace_size) != 0 || !cube_cores)
            throw std::runtime_error("INT4 Cube tiling failed");
        const size_t batch = std::min(cube_cores, uint32_t(kep1::MaxBatch));
        buffers = std::make_unique<Buffers>();
        for (auto &model : buffers->models) {
            model.weights.allocate(kep1::ModelBytes);
            model.right.allocate(2 * kep1::DenseTiles * kep1::RightTileBytes);
        }
        buffers->control.allocate(kep1::ControlBytes);
        buffers->workspace.allocate(batch * kep1::ScratchBytes);
        buffers->results.allocate(batch * kep1::ResultBytes);
        buffers->left.allocate(batch * kep1::DenseTiles * kep1::LeftTileBytes);
        buffers->sums.allocate(batch * kep1::DenseTiles * kep1::SumTileBytes);
        buffers->back_left.allocate(batch * 3 * kep1::LeftTileBytes);
        buffers->back_right.allocate(batch * kep1::DenseTiles * kep1::RightTileBytes);
        buffers->back_sums.allocate(batch * kep1::BackTiles * kep1::SumTileBytes);
        buffers->tiling.allocate(tiling_size);
        buffers->tiling.write(tiling.data(), tiling_size);
        buffers->cube_workspace.allocate(workspace_size ? workspace_size : 512);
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
    return std::min(engine.cube_cores, uint32_t(kep1::MaxBatch));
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

static int scan(void *handle, uint32_t slot, const void *weights, const void *control,
                uint32_t count, void *output, float *timing, bool stage_timing, bool digest_only) {
    try {
        if (!handle || slot >= 2 || !weights || !control || !count || count > kep1::MaxBatch || !output)
            throw std::runtime_error("invalid NPU batch");
        auto &engine = *static_cast<Engine *>(handle);
        if (count > engine.cube_cores) throw std::runtime_error("batch exceeds visible AIC cores");
        if (!engine.counts[slot]) throw std::runtime_error("dataset missing");
        check(aclrtSetCurrentContext(engine.context), "aclrtSetCurrentContext");
        auto &buffers = *engine.buffers;
        auto &model = buffers.models[slot];
        std::array<uint8_t, kep1::ControlBytes> input{};
        std::memcpy(input.data(), control, kep1::ControlInputBytes);
        for (int i = 0; i < 4; i++)
            input[kep1::ControlRowCountOffset + i] = uint8_t(engine.counts[slot] >> (8 * i));
        input[kep1::ControlSampleBlockOffset] = digest_only ? uint8_t(slot) : 0;
        input[kep1::ControlDigestOnlyOffset] = digest_only;
        const bool changed_weights = !model.has_weights ||
            std::memcmp(model.loaded_weights.data(), weights, kep1::ModelBytes) != 0;
        if (changed_weights) {
            model.has_weights = false;
            model.weights.write(weights, kep1::ModelBytes);
        }
        buffers.control.write(input.data(), input.size());
        if (timing) engine.record(0);
        if (changed_weights)
            neb_pack_weights_launch(engine.stream, model.weights.ptr, model.right.ptr);
        neb_prepare_vector_launch(count, engine.stream, buffers.rows[slot].ptr, model.weights.ptr,
                                  buffers.control.ptr, buffers.workspace.ptr, buffers.left.ptr);
        auto cube = [&](uint32_t tiles, bool backward, DeviceBuffer &left,
                        DeviceBuffer &right, DeviceBuffer &sums) {
            for (uint32_t first = 0; first < tiles; first += engine.cube_cores) {
                const uint32_t blocks = std::min(engine.cube_cores, tiles - first);
                neb_cube_launch(blocks, engine.stream, left.ptr, right.ptr, sums.ptr,
                                buffers.cube_workspace.ptr, buffers.tiling.ptr, model.right.ptr,
                                first, backward);
            }
        };
        if (timing) engine.record(1);
        cube(count * kep1::DenseTiles, false, buffers.left, model.right, buffers.sums);
        if (timing) engine.record(2);
        neb_backward_launch(count, engine.stream, buffers.rows[slot].ptr, model.weights.ptr,
                            buffers.workspace.ptr, buffers.sums.ptr,
                            buffers.back_left.ptr, buffers.back_right.ptr);
        if (timing) engine.record(3);
        cube(count * kep1::BackTiles, true, buffers.back_left, buffers.back_right, buffers.back_sums);
        if (timing) engine.record(4);
        neb_finish_launch(count, engine.stream, model.weights.ptr, buffers.control.ptr,
                          buffers.workspace.ptr, buffers.back_sums.ptr, buffers.results.ptr);
        if (timing) engine.record(5);
        check(aclrtSynchronizeStream(engine.stream), "KEP1 synchronize");
        if (changed_weights) {
            std::memcpy(model.loaded_weights.data(), weights, kep1::ModelBytes);
            model.has_weights = true;
        }
        if (timing) {
            engine.elapsed(0, 5, timing);
            engine.elapsed(1, 2, timing + 1);
            engine.elapsed(3, 4, timing + 2);
            if (stage_timing) {
                engine.elapsed(0, 1, timing + 3);
                engine.elapsed(2, 3, timing + 4);
                engine.elapsed(4, 5, timing + 5);
            }
        }
        const size_t size = count * kep1::ResultBytes;
        check(aclrtMemcpy(output, size, buffers.results.ptr, size, ACL_MEMCPY_DEVICE_TO_HOST), "copy NPU results");
        return 0;
    } catch (const std::exception &ex) {
        error = ex.what();
        return -1;
    }
}

extern "C" int neb_scan(void *handle, uint32_t slot, const void *weights, const void *control,
                        uint32_t count, void *output, float *timing) {
    return scan(handle, slot, weights, control, count, output, timing, false, false);
}

extern "C" int neb_scan_profile(void *handle, uint32_t slot, const void *weights, const void *control,
                                uint32_t count, void *output, float *timing) {
    return scan(handle, slot, weights, control, count, output, timing, true, false);
}

extern "C" int neb_scan_digests(void *handle, uint32_t slot, const void *weights, const void *control,
                                uint32_t count, void *output, float *timing) {
    return scan(handle, slot, weights, control, count, output, timing, true, true);
}

extern "C" void neb_destroy(void *handle) { delete static_cast<Engine *>(handle); }
