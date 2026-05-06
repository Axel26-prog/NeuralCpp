#pragma once
#include "core/tensor.h"
#include <memory>
#include <vector>
#include <functional>
#include <stack>

namespace neuralcpp {
namespace autograd {

using BackwardFn = std::function<void(std::vector<Tensor>&)>;

struct Edge {
    Tensor input;
    size_t output_index;
};

struct Operation {
    std::string name;
    std::vector<Tensor> inputs;
    std::vector<Tensor> outputs;
    BackwardFn backward;
    bool is_inplace = false;
};

class Tape {
public:
    Tape() = default;
    void push_operation(Tensor& output, Operation op);
    void pop_operation();
    Operation* back();
    bool empty() const { return operations_.empty(); }
    size_t size() const { return operations_.size(); }
    void clear();
    std::vector<Operation>& operations() { return operations_; }

private:
    std::vector<Operation> operations_;
};

class Engine {
public:
    static Engine& get_instance();
    void set_mode(bool eager);
    bool is_eager() const { return eager_; }

    void backward(const Tensor& tensor);
    void backward(const Tensor& tensor, const std::vector<Tensor>& grad_outputs);
    void reset();

    void record_operation(
        const Tensor& output,
        const std::vector<Tensor>& inputs,
        BackwardFn backward,
        const std::string& name
    );

private:
    Engine() = default;
    void compute_gradients(const Tensor& tensor, const std::vector<Tensor>& grad_outputs);
    void zero_gradients(std::vector<Tensor>& tensors);

    bool eager_ = true;
    Tape tape_;
};

inline Engine& Engine::get_instance() {
    static Engine instance;
    return instance;
}

void reset();
void set_mode(bool eager);

} // namespace autograd
} // namespace neuralcpp
