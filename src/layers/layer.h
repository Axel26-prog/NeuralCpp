#pragma once
#include "core/tensor.h"
#include <memory>
#include <vector>
#include <string>

namespace neuralcpp {
namespace layers {

class Layer {
public:
    virtual ~Layer() = default;
    virtual Tensor forward(const Tensor& input) = 0;
    virtual std::vector<Tensor> parameters() const = 0;
    virtual void set_training(bool training) { training_ = training; }
    virtual bool is_training() const { return training_; }
    virtual std::string name() const = 0;

protected:
    bool training_ = false;
};

class Linear : public Layer {
public:
    Linear(int64_t in_features, int64_t out_features, bool bias = true);

    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> parameters() const override;
    std::string name() const override { return "Linear"; }

    Tensor weight;
    Tensor bias;

private:
    int64_t in_features_;
    int64_t out_features_;
    bool has_bias_;
};

class Conv2d : public Layer {
public:
    Conv2d(int64_t in_channels, int64_t out_channels,
           int64_t kernel_size, int64_t stride = 1, int64_t padding = 0,
           int64_t dilation = 1, int64_t groups = 1, bool bias = true);

    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> parameters() const override;
    std::string name() const override { return "Conv2d"; }

    Tensor weight;
    Tensor bias;

private:
    int64_t in_channels_;
    int64_t out_channels_;
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t dilation_;
    int64_t groups_;
    bool has_bias_;
};

class BatchNorm2d : public Layer {
public:
    BatchNorm2d(int64_t num_features, float momentum = 0.1f, float eps = 1e-5f);

    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> parameters() const override;
    std::string name() const override { return "BatchNorm2d"; }

    Tensor running_mean;
    Tensor running_var;
    Tensor weight;
    Tensor bias;
    float momentum_;
    float eps_;

private:
    int64_t num_features_;
};

class MaxPool2d : public Layer {
public:
    MaxPool2d(int64_t kernel_size, int64_t stride = 0, int64_t padding = 0);

    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> parameters() const override;
    std::string name() const override { return "MaxPool2d"; }

private:
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
};

class ReLU : public Layer {
public:
    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> parameters() const override;
    std::string name() const override { return "ReLU"; }
};

class Sigmoid : public Layer {
public:
    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> parameters() const override;
    std::string name() const override { return "Sigmoid"; }
};

class Softmax : public Layer {
public:
    explicit Softmax(int64_t dim = -1);

    Tensor forward(const Tensor& input) override;
    std::vector<Tensor> parameters() const override;
    std::string name() const override { return "Softmax"; }

private:
    int64_t dim_;
};

} // namespace layers
} // namespace neuralcpp
