#include "allocator.h"
#include "core/device.h"
#include <cstdlib>
#include <cstring>
#ifdef NEURALC_WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace neuralcpp {
namespace memory {

std::unordered_map<Device, std::set<Allocator::Block>> Allocator::allocated_blocks_;
std::unordered_map<Device, size_t> Allocator::total_allocated_;

void* Allocator::allocate(const Device& device, size_t size) {
    void* ptr = nullptr;
    if (device.type() == DeviceType::CPU) {
        ptr = std::malloc(size);
    } else if (device.type() == DeviceType::CUDA) {
#ifdef NEURALC_WITH_CUDA
        cudaMalloc(&ptr, size);
#else
        throw DeviceException("CUDA not supported");
#endif
    }
    if (ptr) {
        allocated_blocks_[device].insert({ptr, size});
        total_allocated_[device] += size;
    }
    return ptr;
}

void Allocator::deallocate(void* ptr, const Device& device) {
    if (device.type() == DeviceType::CPU) {
        std::free(ptr);
    } else if (device.type() == DeviceType::CUDA) {
#ifdef NEURALC_WITH_CUDA
        cudaFree(ptr);
#endif
    }
    auto it = allocated_blocks_.find(device);
    if (it != allocated_blocks_.end()) {
        for (auto it2 = it->second.begin(); it2 != it->second.end(); ++it2) {
            if (it2->ptr == ptr) {
                total_allocated_[device] -= it2->size;
                it->second.erase(it2);
                break;
            }
        }
    }
}

void Allocator::synchronize(const Device& device) {
    if (device.type() == DeviceType::CUDA) {
#ifdef NEURALC_WITH_CUDA
        cudaDeviceSynchronize();
#endif
    }
}

size_t Allocator::allocated_bytes(const Device& device) {
    return total_allocated_.count(device) ? total_allocated_[device] : 0;
}

void Allocator::reset() {
    for (auto& [device, blocks] : allocated_blocks_) {
        for (auto& block : blocks) {
            deallocate(block.ptr, device);
        }
    }
    allocated_blocks_.clear();
    total_allocated_.clear();
}

#ifdef NEURALC_WITH_CUDA
void* CudaAllocator::allocate_gpu(size_t size, int device_id) {
    void* ptr = nullptr;
    cudaSetDevice(device_id);
    cudaMalloc(&ptr, size);
    return ptr;
}

void CudaAllocator::deallocate_gpu(void* ptr) {
    cudaFree(ptr);
}

void CudaAllocator::memcpy_h2d(void* dst, const void* src, size_t size, int device_id) {
    cudaSetDevice(device_id);
    cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice);
}

void CudaAllocator::memcpy_d2h(void* dst, const void* src, size_t size, int device_id) {
    cudaSetDevice(device_id);
    cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost);
}
#endif

} // namespace memory
} // namespace neuralcpp
