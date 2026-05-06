#include "models/sequential.h"

namespace neuralcpp {
namespace models {

Sequential::Sequential(const std::vector<std::shared_ptr<layers::Layer>>& layers)
    : layers_(layers) {}

void Sequential::add(std::shared_ptr<layers::Layer> layer) {
    layers_.push_back(layer);
}

Tensor Sequential::forward(const Tensor& input) {
    Tensor x = input;
    for (auto& layer : layers_) {
        layer->set_training(training_);
        x = layer->forward(x);
    }
    return x;
}

std::vector<Tensor> Sequential::parameters() {
    std::vector<Tensor> params;
    for (auto& layer : layers_) {
        auto layer_params = layer->parameters();
        params.insert(params.end(), layer_params.begin(), layer_params.end());
    }
    return params;
}

void Sequential::set_training(bool training) {
    training_ = training;
    for (auto& layer : layers_) {
        layer->set_training(training);
    }
}

} // namespace models
} // namespace neuralcpp
