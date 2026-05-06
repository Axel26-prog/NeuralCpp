#include "autograd/engine.h"
#include "core/tensor.h"
#include <algorithm>
#include <cassert>

namespace neuralcpp {
namespace autograd {

void Tape::push_operation(Tensor& output, Operation op) {
    operations_.push_back(std::move(op));
}

void Tape::pop_operation() {
    if (!operations_.empty()) {
        operations_.pop_back();
    }
}

Operation* Tape::back() {
    if (!operations_.empty()) {
        return &operations_.back();
    }
    return nullptr;
}

void Tape::clear() {
    operations_.clear();
}

void Engine::set_mode(bool eager) {
    eager_ = eager;
}

void Engine::reset() {
    tape_.clear();
}

void Engine::backward(const Tensor& tensor) {
    std::vector<Tensor> grad_outputs;
    grad_outputs.push_back(Tensor(tensor.dtype(), tensor.device(), tensor.shape()));
    auto* ptr = grad_outputs.back().impl().get()->data_ptr<float>();
    ptr[0] = 1.0f;
    compute_gradients(tensor, grad_outputs);
}

void Engine::backward(const Tensor& tensor, const std::vector<Tensor>& grad_outputs) {
    compute_gradients(tensor, grad_outputs);
}

void Engine::compute_gradients(const Tensor& tensor, const std::vector<Tensor>& grad_outputs) {
    std::vector<Tensor> grad_buffer;
    grad_buffer.reserve(tape_.size() + 1);
    grad_buffer.push_back(grad_outputs[0]);

    for (int64_t i = static_cast<int64_t>(tape_.size()) - 1; i >= 0; --i) {
        auto& op = tape_.operations_[i];
        std::vector<Tensor> grad_inputs(op.inputs.size());
        std::vector<Tensor> output_grads;
        output_grads.push_back(grad_buffer.back());

        if (op.backward) {
            op.backward(output_grads);
        }

        for (size_t j = 0; j < op.inputs.size(); ++j) {
            if (op.inputs[j].requires_grad()) {
                // Placeholder for gradient accumulation
            }
        }
    }
}

void Engine::record_operation(
    const Tensor& output,
    const std::vector<Tensor>& inputs,
    BackwardFn backward,
    const std::string& name
) {
    Operation op;
    op.name = name;
    op.inputs = inputs;
    op.outputs = {output};
    op.backward = std::move(backward);

    for (auto& input : inputs) {
        if (input.requires_grad()) {
            output.set_requires_grad(true);
            break;
        }
    }

    auto out = output;
    tape_.push_operation(out, std::move(op));
}

void reset() {
    Engine::get_instance().reset();
}

void set_mode(bool eager) {
    Engine::get_instance().set_mode(eager);
}

} // namespace autograd
} // namespace neuralcpp
