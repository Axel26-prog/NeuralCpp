#include "jit/codegen/llvm_codegen.h"
#include <llvm/Core>
#include <llvm/ExecutionEngine/ExecutionEngine>
#include <llvm/Target/TargetMachine>
#include <sstream>

namespace neuralcpp {
namespace jit {

CodeGen::CodeGen() = default;
CodeGen::~CodeGen() = default;

void CodeGen::compile(SSAGraph& graph) {
    std::ostringstream ss;
    ss << "; ModuleID = 'neuralcpp'\n";
    ss << "source_filename = \"neuralcpp_graph\\n\"";

    for (int64_t i = 0; i < graph.num_nodes(); ++i) {
        auto* node = graph.node(i);
        if (!node) continue;

        ss << "%v" << node->id << " = ";
        switch (node->op) {
            case OpCode::INPUT:
                ss << "load tensor\n";
                break;
            case OpCode::CONST:
                ss << "constant\n";
                break;
            case OpCode::ADD:
                ss << "add tensor\n";
                break;
            case OpCode::MATMUL:
                ss << "matmul tensor\n";
                break;
            case OpCode::RELU:
                ss << "relu tensor\n";
                break;
            case OpCode::SIGMOID:
                ss << "sigmoid tensor\n";
                break;
            case OpCode::CONV2D:
                ss << "conv2d tensor\n";
                break;
            case OpCode::SOFTMAX:
                ss << "softmax tensor\n";
                break;
            default:
                ss << "unknown\n";
                break;
        }
    }
}

void* CodeGen::get_function(const std::string& name) {
    return nullptr;
}

std::string CodeGen::target_triple() const {
    return "nvptx64-unknown-unknown";
}

std::string CodeGen::data_layout() const {
    return "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64";
}

SSAGraph GraphTracer::trace(const Tensor& input) {
    static SSAGraph current_graph;
    current_graph = SSAGraph();

    return current_graph;
}

void GraphTracer::record_operation(
    const std::string& name,
    const std::vector<Tensor>& inputs,
    const Tensor& output
) {
}

SSAGraph& GraphTracer::get_current_graph() {
    static SSAGraph current_graph;
    return current_graph;
}

} // namespace jit
} // namespace neuralcpp
