#pragma once
#include "core/tensor.h"
#include <functional>
#include <string>
#include <unordered_map>

namespace neuralcpp {
namespace autograd {

enum class OpType {
    ADD, MATMUL, RELU, SIGMOID, CONV2D,
    MAXPOOL, BATCHNORM, SOFTMAX, MATMUL_GRAD
};

struct OpRegistry {
    using CreatorFn = std::function<Tensor(
        const std::vector<Tensor>&,
        const std::unordered_map<std::string, std::string>&
    )>;

    static OpRegistry& get();

    void register_op(OpType type, const std::string& name, CreatorFn creator);
    CreatorFn get_creator(OpType type, const std::string& name);

private:
    OpRegistry() = default;
    std::unordered_map<std::string, CreatorFn> creators_;
};

#define REGISTER_OP(type, name, creator) \
    namespace { \
        struct OpRegistrar_##type##name { \
            OpRegistrar_##type##name() { \
                OpRegistry::get().register_op(type, name, creator); \
            } \
        }; \
        static OpRegistrar_##type##name register_op_##type##name; \
    }

class Dispatcher {
public:
    static Dispatcher& get();

    Tensor dispatch(
        OpType type,
        const std::vector<Tensor>& inputs,
        const std::unordered_map<std::string, std::string>& kwargs
    );

    bool is_jit_enabled() const { return jit_enabled_; }
    void set_jit_enabled(bool enabled) { jit_enabled_ = enabled; }

private:
    Dispatcher() = default;
    bool jit_enabled_ = false;
};

} // namespace autograd
} // namespace neuralcpp
