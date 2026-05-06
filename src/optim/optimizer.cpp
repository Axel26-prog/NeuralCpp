#include "optim/optimizer.h"
#include <cmath>

namespace neuralcpp {
namespace optim {

void Optimizer::add_parameters(const std::vector<Tensor>& params) {
    params_ = params;
}

SGD::SGD(float lr, float momentum, float weight_decay)
    : Optimizer(lr), momentum_(momentum), weight_decay_(weight_decay) {
    velocities_.resize(params_.size());
}

void SGD::step() {
    step_impl(params_);
}

void SGD::zero_grad() {
    autograd::Engine::get_instance().reset();
}

void SGD::step_impl(std::vector<Tensor>& params) {
    for (size_t i = 0; i < params.size(); ++i) {
        if (!params[i].requires_grad()) continue;

        auto grad = params[i].grad();
        auto* grad_ptr = grad.impl()->data_ptr<float>();
        auto* param_ptr = params[i].impl()->data_ptr<float>();
        auto* vel_ptr = velocities_[i].impl()->data_ptr<float>();
        size_t n = params[i].numel();

        if (momentum_ > 0.0f) {
            for (size_t j = 0; j < n; ++j) {
                vel_ptr[j] = momentum_ * vel_ptr[j] + grad_ptr[j];
            }
            if (weight_decay_ > 0.0f) {
                for (size_t j = 0; j < n; ++j) {
                    vel_ptr[j] += weight_decay_ * param_ptr[j];
                }
            }
            for (size_t j = 0; j < n; ++j) {
                param_ptr[j] -= lr_ * vel_ptr[j];
            }
        } else {
            if (weight_decay_ > 0.0f) {
                for (size_t j = 0; j < n; ++j) {
                    grad_ptr[j] += weight_decay_ * param_ptr[j];
                }
            }
            for (size_t j = 0; j < n; ++j) {
                param_ptr[j] -= lr_ * grad_ptr[j];
            }
        }
    }
}

Adam::Adam(float lr, float beta1, float beta2, float eps, float weight_decay)
    : Optimizer(lr), beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay) {
    m_.resize(params_.size());
    v_.resize(params_.size());
}

void Adam::step() {
    ++step_count_;
    step_impl(params_);
}

void Adam::zero_grad() {
    autograd::Engine::get_instance().reset();
}

void Adam::step_impl(std::vector<Tensor>& params) {
    float lr_t = lr_ * std::sqrt(1.0f - std::pow(beta2_, step_count_))
                 / (1.0f - std::pow(beta1_, step_count_));

    for (size_t i = 0; i < params.size(); ++i) {
        if (!params[i].requires_grad()) continue;

        auto grad = params[i].grad();
        auto* grad_ptr = grad.impl()->data_ptr<float>();
        auto* param_ptr = params[i].impl()->data_ptr<float>();
        auto* m_ptr = m_[i].impl()->data_ptr<float>();
        auto* v_ptr = v_[i].impl()->data_ptr<float>();
        size_t n = params[i].numel();

        for (size_t j = 0; j < n; ++j) {
            m_ptr[j] = beta1_ * m_ptr[j] + (1.0f - beta1_) * grad_ptr[j];
            v_ptr[j] = beta2_ * v_ptr[j] + (1.0f - beta2_) * grad_ptr[j] * grad_ptr[j];
            float denom = std::sqrt(v_ptr[j]) + eps_;
            param_ptr[j] -= lr_t * m_ptr[j] / denom;
        }
    }
}

} // namespace optim
} // namespace neuralcpp
