#pragma once
#include "core/device.h"
#include <memory>
#include <unordered_map>
#include <set>

namespace neuralcpp {
namespace memory {

class Allocator {
public:
    static void* allocate(const Device& device, size_t size);
    static void deallocate(void* ptr, const Device& device);
    static void synchronize(const Device& device);
    static size_t allocated_bytes(const Device& device);
    static void reset();

private:
    struct Block {
        void* ptr;
        size_t size;
        bool operator<(const Block& other) const { return ptr < other.ptr; }
    };

    static std::unordered_map<Device, std::set<Block>> allocated_blocks_;
    static std::unordered_map<Device, size_t> total_allocated_;
};

#ifdef NEURALC_WITH_CUDA
class CudaAllocator {
public:
    static void* allocate_gpu(size_t size, int device_id);
    static void deallocate_gpu(void* ptr);
    static void memcpy_h2d(void* dst, const void* src, size_t size, int device_id);
    static void memcpy_d2h(void* dst, const void* src, size_t size, int device_id);
};
#endif

} // namespace memory
} // namespace neuralcpp
