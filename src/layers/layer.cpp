#include "layers/layer.h"
#include "ops/cpu/basic_ops.h"
#include <algorithm>

namespace neuralcpp {
namespace layers {

Linear::Linear(int64_t in_features, int64_t out_features, bool bias)
    : in_features_(in_features), out_features_(out_features), has_bias_(bias) {
    weight = Tensor::randn(Device::cpu(), DType::FLOAT32, {out_features, in_features}, 0.0f,
        std::sqrt(2.0f / in_features));
    weight.set_requires_grad(true);

    if (bias) {
        bias = Tensor::zeros(Device::cpu(), DType::FLOAT32, {out_features});
        bias.set_requires_grad(true);
    }
}

Tensor Linear::forward(const Tensor& input) {
    Tensor output = ops::matmul(input, weight);
    if (has_bias_) {
        output = ops::add(output, bias);
    }
    return output;
}

std::vector<Tensor> Linear::parameters() const {
    if (has_bias_) {
        return {weight, bias};
    }
    return {weight};
}

Conv2d::Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride, int64_t padding, int64_t dilation, int64_t groups, bool bias)
    : in_channels_(in_channels), out_channels_(out_channels), kernel_size_(kernel_size),
      stride_(stride), padding_(padding), dilation_(dilation), groups_(groups), has_bias_(bias) {

    float scale = std::sqrt(2.0f / (in_channels * kernel_size * kernel_size));
    weight = Tensor::randn(Device::cpu(), DType::FLOAT32,
        {out_channels, in_channels / groups, kernel_size, kernel_size}, 0.0f, scale);
    weight.set_requires_grad(true);

    if (bias) {
        bias = Tensor::zeros(Device::cpu(), DType::FLOAT32, {out_channels});
        bias.set_requires_grad(true);
    }
}

Tensor Conv2d::forward(const Tensor& input) {
    Conv2dParams params;
    params.in_channels = in_channels_;
    params.out_channels = out_channels_;
    params.kernel_h = params.kernel_w = kernel_size_;
    params.stride_h = params.stride_w = stride_;
    params.padding_h = params.padding_w = padding_;
    params.dilation_h = params.dilation_w = dilation_;
    params.groups = groups_;

    Tensor output = ops::conv2d(input, weight, params);
    if (has_bias_) {
        output = ops::add(output, bias);
    }
    return output;
}

std::vector<Tensor> Conv2d::parameters() const {
    if (has_bias_) {
        return {weight, bias};
    }
    return {weight};
}

BatchNorm2d::BatchNorm2d(int64_t num_features, float momentum, float eps)
    : num_features_(num_features), momentum_(momentum), eps_(eps) {

    running_mean = Tensor::zeros(Device::cpu(), DType::FLOAT32, {num_features});
    running_var = Tensor::ones(Device::cpu(), DType::FLOAT32, {num_features});
    weight = Tensor::ones(Device::cpu(), DType::FLOAT32, {num_features});
    weight.set_requires_grad(true);
    bias = Tensor::zeros(Device::cpu(), DType::FLOAT32, {num_features});
    bias.set_requires_grad(true);
}

Tensor BatchNorm2d::forward(const Tensor& input) {
    BatchNormParams params;
    params.momentum = momentum_;
    params.eps = eps_;
    params.training = training_;

    return ops::batch_norm(input, weight, bias, params);
}

std::vector<Tensor> BatchNorm2d::parameters() const {
    return {weight, bias};
}

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : kernel_size_(kernel_size), stride_(stride), padding_(padding) {}

Tensor MaxPool2d::forward(const Tensor& input) {
    Pool2dParams params;
    params.kernel_h = params.kernel_w = kernel_size_;
    params.stride_h = params.stride_w = (stride_ == 0) ? kernel_size_ : stride_;
    params.padding_h = params.padding_w = padding_;

    return ops::max_pool2d(input, params);
}

std::vector<Tensor> MaxPool2d::parameters() const {
    return {};
}

Tensor ReLU::forward(const Tensor& input) {
    return ops::relu(input);
}

std::vector<Tensor> ReLU::parameters() const {
    return {};
}

Tensor Sigmoid::forward(const Tensor& input) {
    return ops::sigmoid(input);
}

std::vector<Tensor> Sigmoid::parameters() const {
    return {};
}

Softmax::Softmax(int64_t dim) : dim_(dim) {}

Tensor Softmax::forward(const Tensor& input) {
    return ops::softmax(input, dim_);
}

std::vector<Tensor> Softmax::parameters() const {
    return {};
}

} // namespace layers
} // namespace neuralcpp
