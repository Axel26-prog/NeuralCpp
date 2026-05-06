#pragma once
#include "core/tensor.h"
#include <vector>
#include <memory>

namespace neuralcpp {
namespace optim {

class Optimizer {
public:
    explicit Optimizer(float lr) : lr_(lr) {}
    virtual ~Optimizer() = default;

    virtual void step() = 0;
    virtual void zero_grad() = 0;

    void add_parameters(const std::vector<Tensor>& params);
    float lr() const { return lr_; }
    void set_lr(float lr) { lr_ = lr; }

protected:
    virtual void step_impl(std::vector<Tensor>& params) = 0;
    std::vector<Tensor> params_;
    float lr_;
};

class SGD : public Optimizer {
public:
    SGD(float lr, float momentum = 0.0f, float weight_decay = 0.0f);

    void step() override;
    void zero_grad() override;

private:
    void step_impl(std::vector<Tensor>& params) override;

    float momentum_;
    float weight_decay_;
    std::vector<Tensor> velocities_;
};

class Adam : public Optimizer {
public:
    Adam(float lr, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f,
         float weight_decay = 0.0f);

    void step() override;
    void zero_grad() override;

private:
    void step_impl(std::vector<Tensor>& params) override;

    float beta1_;
    float beta2_;
    float eps_;
    float weight_decay_;
    int64_t step_count_ = 0;
    std::vector<Tensor> m_;
    std::vector<Tensor> v_;
};

} // namespace optim
} // namespace neuralcpp
