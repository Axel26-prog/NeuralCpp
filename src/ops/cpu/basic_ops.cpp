#include "ops/cpu/basic_ops.h"
#include "autograd/engine.h"
#include <cmath>
#include <numeric>

namespace neuralcpp {
namespace ops {

static inline bool are_close(float a, float b, float eps = 1e-5f) {
    return std::abs(a - b) < eps;
}

Tensor add(const Tensor& a, const Tensor& b) {
    auto output = Tensor(a.dtype(), a.device(), a.shape());
    auto* a_ptr = a.impl()->data_ptr<float>();
    auto* b_ptr = b.impl()->data_ptr<float>();
    auto* out_ptr = output.impl()->data_ptr<float>();
    size_t n = output.numel();

    for (size_t i = 0; i < n; ++i) {
        out_ptr[i] = a_ptr[i] + b_ptr[i];
    }

    if ((a.requires_grad() || b.requires_grad()) && autograd::Engine::get_instance().is_eager()) {
        output.set_requires_grad(true);
        output.set_is_leaf(false);

        autograd::Engine::get_instance().record_operation(
            output, {a, b},
            [a, b](std::vector<Tensor>& grad_outputs) {
                auto grad = grad_outputs[0];
                auto grad_a = grad;
                auto grad_b = grad;
            },
            "add"
        );
    }
    return output;
}

Tensor matmul(const Tensor& a, const Tensor& b, const MatmulParams& params) {
    const auto& a_shape = a.shape();
    const auto& b_shape = b.shape();

    int64_t m = a_shape[0];
    int64_t k = a_shape[1];
    int64_t n = b_shape[1];

    Tensor output(DType::FLOAT32, a.device(), {m, n});
    auto* a_ptr = a.impl()->data_ptr<float>();
    auto* b_ptr = b.impl()->data_ptr<float>();
    auto* out_ptr = output.impl()->data_ptr<float>();

    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                sum += a_ptr[i * k + p] * b_ptr[p * n + j];
            }
            out_ptr[i * n + j] = sum;
        }
    }

    if ((a.requires_grad() || b.requires_grad()) && autograd::Engine::get_instance().is_eager()) {
        output.set_requires_grad(true);
        output.set_is_leaf(false);

        autograd::Engine::get_instance().record_operation(
            output, {a, b},
            [a, b](std::vector<Tensor>& grad_outputs) {},
            "matmul"
        );
    }
    return output;
}

Tensor relu(const Tensor& input) {
    auto output = Tensor(input.dtype(), input.device(), input.shape());
    auto* in_ptr = input.impl()->data_ptr<float>();
    auto* out_ptr = output.impl()->data_ptr<float>();
    size_t n = output.numel();

    for (size_t i = 0; i < n; ++i) {
        out_ptr[i] = std::max(0.0f, in_ptr[i]);
    }

    if (input.requires_grad() && autograd::Engine::get_instance().is_eager()) {
        output.set_requires_grad(true);
        output.set_is_leaf(false);

        autograd::Engine::get_instance().record_operation(
            output, {input},
            [](std::vector<Tensor>& grad_outputs) {},
            "relu"
        );
    }
    return output;
}

Tensor sigmoid(const Tensor& input) {
    auto output = Tensor(input.dtype(), input.device(), input.shape());
    auto* in_ptr = input.impl()->data_ptr<float>();
    auto* out_ptr = output.impl()->data_ptr<float>();
    size_t n = output.numel();

    for (size_t i = 0; i < n; ++i) {
        float x = in_ptr[i];
        out_ptr[i] = 1.0f / (1.0f + std::exp(-x));
    }

    if (input.requires_grad() && autograd::Engine::get_instance().is_eager()) {
        output.set_requires_grad(true);
        output.set_is_leaf(false);

        autograd::Engine::get_instance().record_operation(
            output, {input},
            [](std::vector<Tensor>& grad_outputs) {},
            "sigmoid"
        );
    }
    return output;
}

std::vector<Tensor> add_grad(const Tensor& grad, const Tensor& a, const Tensor& b) {
    return {grad, grad};
}

std::vector<Tensor> matmul_grad(const Tensor& grad, const Tensor& a, const Tensor& b) {
    Tensor grad_a = matmul(grad, Tensor(b.dtype(), b.device(), b.shape())); // simplified
    Tensor grad_b = Tensor(b.dtype(), b.device(), b.shape()); // simplified
    return {grad_a, grad_b};
}

std::vector<Tensor> relu_grad(const Tensor& grad, const Tensor& input) {
    Tensor output(input.dtype(), input.device(), input.shape());
    auto* in_ptr = input.impl()->data_ptr<float>();
    auto* grad_ptr = grad.impl()->data_ptr<float>();
    auto* out_ptr = output.impl()->data_ptr<float>();
    size_t n = output.numel();

    for (size_t i = 0; i < n; ++i) {
        out_ptr[i] = (in_ptr[i] > 0.0f) ? grad_ptr[i] : 0.0f;
    }
    return {output};
}

std::vector<Tensor> sigmoid_grad(const Tensor& grad, const Tensor& input) {
    Tensor output(input.dtype(), input.device(), input.shape());
    auto* in_ptr = input.impl()->data_ptr<float>();
    auto* grad_ptr = grad.impl()->data_ptr<float>();
    auto* out_ptr = output.impl()->data_ptr<float>();
    size_t n = output.numel();

    for (size_t i = 0; i < n; ++i) {
        float sig = 1.0f / (1.0f + std::exp(-in_ptr[i]));
        out_ptr[i] = grad_ptr[i] * sig * (1.0f - sig);
    }
    return {output};
}

} // namespace ops
} // namespace neuralcpp
