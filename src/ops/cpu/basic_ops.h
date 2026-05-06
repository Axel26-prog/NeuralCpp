#pragma once
#include "core/tensor.h"
#include <vector>

namespace neuralcpp {
namespace ops {

struct Conv2dParams {
    int64_t in_channels;
    int64_t out_channels;
    int64_t kernel_h;
    int64_t kernel_w;
    int64_t stride_h;
    int64_t stride_w;
    int64_t padding_h;
    int64_t padding_w;
    int64_t dilation_h;
    int64_t dilation_w;
    int64_t groups;
};

struct MatmulParams {
    bool transpose_a = false;
    bool transpose_b = false;
};

struct Pool2dParams {
    int64_t kernel_h;
    int64_t kernel_w;
    int64_t stride_h;
    int64_t stride_w;
    int64_t padding_h;
    int64_t padding_w;
    bool ceil_mode = false;
};

struct BatchNormParams {
    float momentum;
    float eps;
    bool training;
};

Tensor add(const Tensor& a, const Tensor& b);
Tensor matmul(const Tensor& a, const Tensor& b, const MatmulParams& params = {});
Tensor relu(const Tensor& input);
Tensor sigmoid(const Tensor& input);
Tensor conv2d(const Tensor& input, const Tensor& weight, const Conv2dParams& params);
Tensor max_pool2d(const Tensor& input, const Pool2dParams& params);
Tensor batch_norm(const Tensor& input, const Tensor& weight, const Tensor& bias, const BatchNormParams& params);
Tensor softmax(const Tensor& input, int64_t dim);

std::vector<Tensor> add_grad(const Tensor& grad, const Tensor& a, const Tensor& b);
std::vector<Tensor> matmul_grad(const Tensor& grad, const Tensor& a, const Tensor& b);
std::vector<Tensor> relu_grad(const Tensor& grad, const Tensor& input);
std::vector<Tensor> sigmoid_grad(const Tensor& grad, const Tensor& input);

} // namespace ops
} // namespace neuralcpp
