#pragma once
#include "jit/ir/graph.h"
#include <memory>
#include <string>

namespace llvm {
    class LLVMContext;
    class Module;
    class ExecutionEngine;
}

namespace neuralcpp {
namespace jit {

class CodeGen {
public:
    CodeGen();
    ~CodeGen();

    void compile(SSAGraph& graph);
    void* get_function(const std::string& name);

    std::string target_triple() const;
    std::string data_layout() const;

private:
    void emit_node(const Node& node);
    void emit_function_prologue();
    void emit_function_epilogue();

    std::unique_ptr<llvm::LLVMContext> context_;
    std::unique_ptr<llvm::Module> module_;
    std::unique_ptr<llvm::ExecutionEngine> engine_;
    std::string module_name_;
};

class GraphTracer {
public:
    static SSAGraph trace(const Tensor& input);

private:
    GraphTracer() = default;

    static void record_operation(
        const std::string& name,
        const std::vector<Tensor>& inputs,
        const Tensor& output
    );

    static SSAGraph& get_current_graph();
};

} // namespace jit
} // namespace neuralcpp
