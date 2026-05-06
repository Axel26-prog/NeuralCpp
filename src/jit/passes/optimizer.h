#pragma once
#include "jit/ir/graph.h"
#include <vector>
#include <memory>

namespace neuralcpp {
namespace jit {

class Pass {
public:
    virtual ~Pass() = default;
    virtual void run(SSAGraph& graph) = 0;
    virtual std::string name() const = 0;
};

class Optimizer {
public:
    Optimizer();

    void add_pass(std::unique_ptr<Pass> pass);
    void run(SSAGraph& graph);

private:
    std::vector<std::unique_ptr<Pass>> passes_;
};

class CSEPass : public Pass {
public:
    void run(SSAGraph& graph) override;
    std::string name() const override { return "CSE"; }
};

class AlgebraicSimplifyPass : public Pass {
public:
    void run(SSAGraph& graph) override;
    std::string name() const override { return "AlgebraicSimplify"; }
};

class ConstantFoldPass : public Pass {
public:
    void run(SSAGraph& graph) override;
    std::string name() const override { return "ConstantFold"; }
};

class FusionPass : public Pass {
public:
    void run(SSAGraph& graph) override;
    std::string name() const override { return "KernelFusion"; }
};

class MemPlanningPass : public Pass {
public:
    void run(SSAGraph& graph) override;
    std::string name() const override { return "MemPlanning"; }
};

} // namespace jit
} // namespace neuralcpp
