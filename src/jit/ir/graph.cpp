#include "jit/ir/graph.h"
#include <algorithm>
#include <sstream>

namespace neuralcpp {
namespace jit {

SSAGraph::SSAGraph() = default;

int64_t SSAGraph::add_node(OpCode op, const std::string& name, const std::vector<int64_t>& inputs) {
    Node node;
    node.id = next_id_++;
    node.op = op;
    node.name = name;
    node.inputs = inputs;

    for (size_t i = 0; i < inputs.size(); ++i) {
        nodes_[inputs[i]].uses.push_back({node.id, 0});
    }

    nodes_.push_back(node);
    return node.id;
}

Node* SSAGraph::node(int64_t id) {
    return (id >= 0 && id < static_cast<int64_t>(nodes_.size())) ? &nodes_[id] : nullptr;
}

const Node* SSAGraph::node(int64_t id) const {
    return (id >= 0 && id < static_cast<int64_t>(nodes_.size())) ? &nodes_[id] : nullptr;
}

int64_t SSAGraph::add_input(const std::string& name, const Type& type) {
    int64_t id = add_node(OpCode::INPUT, name);
    nodes_.back().input_types.push_back(type);
    nodes_.back().output_types.push_back(type);
    inputs_.push_back(id);
    return id;
}

int64_t SSAGraph::add_constant(const Type& type, Value value) {
    int64_t id = add_node(OpCode::CONST, "const");
    nodes_.back().is_constant = true;
    nodes_.back().attrs["value"] = value;
    nodes_.back().input_types.push_back(type);
    nodes_.back().output_types.push_back(type);
    return id;
}

int64_t SSAGraph::add_output(int64_t producer_id, int64_t output_index) {
    outputs_.push_back({producer_id, output_index});
    nodes_[producer_id].uses.push_back({-1, output_index});
    return static_cast<int64_t>(outputs_.size()) - 1;
}

void SSAGraph::print(std::ostream& os) const {
    os << "SSAGraph {\n";
    os << "  inputs: [";
    for (size_t i = 0; i < inputs_.size(); ++i) {
        os << inputs_[i];
        if (i < inputs_.size() - 1) os << ", ";
    }
    os << "]\n";
    os << "  nodes:\n";
    for (const auto& node : nodes_) {
        os << "    " << node.id << ": " << node.name << "(";
        for (size_t i = 0; i < node.inputs.size(); ++i) {
            os << node.inputs[i];
            if (i < node.inputs.size() - 1) os << ", ";
        }
        os << ")\n";
    }
    os << "  outputs: [";
    for (size_t i = 0; i < outputs_.size(); ++i) {
        os << "(" << outputs_[i].first << ", " << outputs_[i].second << ")";
        if (i < outputs_.size() - 1) os << ", ";
    }
    os << "]\n}\n";
}

} // namespace jit
} // namespace neuralcpp
