#pragma once
#include "core/device.h"
#include <memory>
#include <vector>
#include <string>
#include <functional>

namespace neuralcpp {

enum class DType { FLOAT32, FLOAT64, INT32, INT64 };

class TensorImpl {
public:
    TensorImpl() = default;
    TensorImpl(DType dtype, const Device& device, const std::vector<int64_t>& shape);

    DType dtype() const { return dtype_; }
    const Device& device() const { return device_; }
    const std::vector<int64_t>& shape() const { return shape_; }
    const std::vector<int64_t>& strides() const { return strides_; }

    int64_t numel() const;
    size_t bytes() const;
    size_t offset() const { return offset_; }
    void* data() const { return data_.get(); }
    bool requires_grad() const { return requires_grad_; }
    void set_requires_grad(bool requires_grad) { requires_grad_ = requires_grad; }
    TensorImpl* grad() const { return grad_.get(); }
    void set_grad(std::unique_ptr<TensorImpl> grad);
    bool is_leaf() const { return is_leaf_; }
    void set_is_leaf(bool is_leaf) { is_leaf_ = is_leaf; }

    template<typename T>
    T* data_ptr() const { return static_cast<T*>(data_.get()); }

    std::string shape_string() const;

private:
    DType dtype_ = DType::FLOAT32;
    Device device_ = Device::cpu();
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    size_t offset_ = 0;
    std::unique_ptr<void, std::function<void(void*)>> data_;
    bool requires_grad_ = false;
    bool is_leaf_ = true;
    std::unique_ptr<TensorImpl> grad_;
};

class Tensor {
public:
    Tensor();
    Tensor(DType dtype, const Device& device, const std::vector<int64_t>& shape);
    Tensor(std::unique_ptr<TensorImpl> impl);

    TensorImpl* impl() const { return impl_.get(); }
    TensorImpl* detatch() const { return impl_.get(); }

    static Tensor empty(const Device& device, DType dtype, const std::vector<int64_t>& shape);
    static Tensor zeros(const Device& device, DType dtype, const std::vector<int64_t>& shape);
    static Tensor randn(const Device& device, DType dtype, const std::vector<int64_t>& shape, float mean = 0.0f, float std = 1.0f);
    static Tensor from_numpy(void* data, const std::vector<int64_t>& shape, DType dtype, const Device& device);

    DType dtype() const { return impl_->dtype(); }
    const Device& device() const { return impl_->device(); }
    const std::vector<int64_t>& shape() const { return impl_->shape(); }
    int64_t numel() const { return impl_->numel(); }
    size_t bytes() const { return impl_->bytes(); }
    bool requires_grad() const { return impl_->requires_grad(); }
    void set_requires_grad(bool requires_grad) { impl_->set_requires_grad(requires_grad); }
    bool is_leaf() const { return impl_->is_leaf(); }
    void set_is_leaf(bool is_leaf) { impl_->set_is_leaf(is_leaf); }
    Tensor grad() const;
    void set_grad(const Tensor& grad);

    template<typename T>
    T item() const;

    std::string shape_string() const { return impl_->shape_string(); }

private:
    std::shared_ptr<TensorImpl> impl_;
};

template<typename T>
T Tensor::item() const {
    auto ptr = impl_->data_ptr<T>();
    if (impl_->numel() != 1) {
        throw std::runtime_error("item() requires tensor with exactly one element");
    }
    return ptr[0];
}

} // namespace neuralcpp
