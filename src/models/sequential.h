#pragma once
#include "layers/layer.h"
#include <vector>
#include <memory>

namespace neuralcpp {
namespace models {

class Sequential {
public:
    Sequential() = default;
    explicit Sequential(const std::vector<std::shared_ptr<layers::Layer>>& layers);

    void add(std::shared_ptr<layers::Layer> layer);

    Tensor forward(const Tensor& input);
    std::vector<Tensor> parameters();

    void set_training(bool training);
    bool is_training() const { return training_; }

private:
    std::vector<std::shared_ptr<layers::Layer>> layers_;
    bool training_ = false;
};

} // namespace models
} // namespace neuralcpp
