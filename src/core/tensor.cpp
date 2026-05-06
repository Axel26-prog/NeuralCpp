#include "core/tensor.h"
#include "memory/allocator.h"
#include <cstring>
#include <random>

namespace neuralcpp {

size_t get_dtype_size(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return 4;
        case DType::FLOAT64: return 8;
        case DType::INT32: return 4;
        case DType::INT64: return 8;
    }
    return 4;
}

TensorImpl::TensorImpl(DType dtype, const Device& device, const std::vector<int64_t>& shape)
    : dtype_(dtype), device_(device), shape_(shape) {
    if (shape.empty()) {
        throw std::invalid_argument("Shape cannot be empty");
    }
    strides_.resize(shape.size());
    int64_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= shape[i];
    }
    size_t total_bytes = get_dtype_size(dtype) * numel();
    data_ = std::unique_ptr<void, std::function<void(void*)>>>(
        memory::Allocator::allocate(device, total_bytes),
        [this, device](void* ptr) {
            memory::Allocator::deallocate(ptr, device);
        }
    );
}

int64_t TensorImpl::numel() const {
    int64_t n = 1;
    for (auto dim : shape_) n *= dim;
    return n;
}

size_t TensorImpl::bytes() const {
    return get_dtype_size(dtype_) * numel();
}

void TensorImpl::set_grad(std::unique_ptr<TensorImpl> grad) {
    grad_ = std::move(grad);
}

std::string TensorImpl::shape_string() const {
    std::string s = "[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        s += std::to_string(shape_[i]);
        if (i < shape_.size() - 1) s += ", ";
    }
    return s + "]";
}

Tensor::Tensor() {
    impl_ = std::make_shared<TensorImpl>();
}

Tensor::Tensor(DType dtype, const Device& device, const std::vector<int64_t>& shape) {
    impl_ = std::make_shared<TensorImpl>(dtype, device, shape);
}

Tensor::Tensor(std::unique_ptr<TensorImpl> impl)
    : impl_(std::move(impl)) {}

Tensor Tensor::empty(const Device& device, DType dtype, const std::vector<int64_t>& shape) {
    return Tensor(dtype, device, shape);
}

Tensor Tensor::zeros(const Device& device, DType dtype, const std::vector<int64_t>& shape) {
    Tensor t(dtype, device, shape);
    std::memset(t.impl().get()->data(), 0, t.bytes());
    return t;
}

Tensor Tensor::randn(const Device& device, DType dtype, const std::vector<int64_t>& shape, float mean, float std) {
    Tensor t(dtype, device, shape);
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(mean, std);
    auto* ptr = t.impl().get()->data_ptr<float>();
    for (int64_t i = 0; i < t.numel(); ++i) {
        ptr[i] = dist(gen);
    }
    return t;
}

Tensor Tensor::from_numpy(void* data, const std::vector<int64_t>& shape, DType dtype, const Device& device) {
    Tensor t(dtype, device, shape);
    std::memcpy(t.impl().get()->data(), data, t.bytes());
    return t;
}

Tensor Tensor::grad() const {
    auto g = impl_->grad();
    if (!g) return Tensor();
    return Tensor(std::unique_ptr<TensorImpl>(g->grad() ? new TensorImpl(*g) : new TensorImpl(*g)));
}

void Tensor::set_grad(const Tensor& grad) {
    impl_->set_grad(std::unique_ptr<TensorImpl>(new TensorImpl(*grad.impl())));
}

} // namespace neuralcpp
