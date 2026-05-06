#pragma once
#include "core/tensor.h"
#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include <variant>

namespace neuralcpp {
namespace jit {

enum class OpCode {
    INPUT, CONST, ADD, MATMUL, RELU, SIGMOID, CONV2D,
    MAXPOOL, BATCHNORM, SOFTMAX, OUTPUT
};

using Value = std::variant<int64_t, float, std::vector<int64_t>>;

struct Type {
    enum Kind { TENSOR, SCALAR, SHAPE } kind;
    std::vector<int64_t> shape;
    std::string dtype;
};

struct Use {
    int64_t producer_id;
    int64_t output_index;
};

struct Node {
    int64_t id;
    OpCode op;
    std::string name;
    std::vector<Use> uses;
    std::vector<int64_t> inputs;
    std::vector<Type> input_types;
    std::vector<Type> output_types;
    std::unordered_map<std::string, Value> attrs;
    bool is_constant = false;
};

class ValueSymbol {
public:
    ValueSymbol(int64_t id, const Type& type) : id_(id), type_(type) {}
    int64_t id() const { return id_; }
    const Type& type() const { return type_; }

private:
    int64_t id_;
    Type type_;
};

class SSAGraph {
public:
    SSAGraph();
    int64_t add_node(OpCode op, const std::string& name, const std::vector<int64_t>& inputs = {});

    Node* node(int64_t id);
    const Node* node(int64_t id) const;
    int64_t num_nodes() const { return nodes_.size(); }

    int64_t add_input(const std::string& name, const Type& type);
    int64_t add_constant(const Type& type, Value value);
    int64_t add_output(int64_t producer_id, int64_t output_index);

    const std::vector<Node>& nodes() const { return nodes_; }
    const std::vector<int64_t>& inputs() const { return inputs_; }
    const std::vector<std::pair<int64_t, int64_t>>& outputs() const { return outputs_; }

    void print(std::ostream& os) const;

private:
    std::vector<Node> nodes_;
    std::vector<int64_t> inputs_;
    std::vector<std::pair<int64_t, int64_t>> outputs_;
    int64_t next_id_ = 0;
};

} // namespace jit
} // namespace neuralcpp
