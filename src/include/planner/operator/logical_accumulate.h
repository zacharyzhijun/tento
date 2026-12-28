#pragma once

#include "common/enums/accumulate_type.h"
#include "planner/operator/logical_operator.h"

namespace lbug {
namespace planner {

class LogicalAccumulate final : public LogicalOperator {
    static constexpr LogicalOperatorType type = LogicalOperatorType::ACCUMULATE;

public:
    LogicalAccumulate(common::AccumulateType accumulateType, binder::expression_vector flatExprs,
        std::shared_ptr<binder::Expression> mark, std::shared_ptr<LogicalOperator> child)
        : LogicalOperator{type, std::move(child)}, accumulateType{accumulateType},
          flatExprs{std::move(flatExprs)}, mark{std::move(mark)} {}

    void computeFactorizedSchema() override;
    void computeFlatSchema() override;

    f_group_pos_set getGroupPositionsToFlatten() const;

    std::string getExpressionsForPrinting() const override { return {}; }

    common::AccumulateType getAccumulateType() const { return accumulateType; }
    binder::expression_vector getPayloads() const {
        return children[0]->getSchema()->getExpressionsInScope();
    }
    bool hasMark() const { return mark != nullptr; }
    // Whether the planner added the accumulate only to hand an expensive expression such as llm()
    // whole vectors (Planner::appendSemanticBatchIfNecessary). The optimizer replaces such an
    // accumulate by a semantic buffer (SemanticBufferOptimizer), except below an operator that
    // stops early under a LIMIT, where the plan mapper makes it a semantic window
    // (PlanMapper::mapSemanticWindow). Neither materializes the whole input.
    bool isSemanticBatch() const { return semanticBatch; }
    void setSemanticBatch(bool semanticBatch_) { semanticBatch = semanticBatch_; }
    std::shared_ptr<binder::Expression> getMark() const { return mark; }

    std::unique_ptr<LogicalOperator> copy() override {
        auto result =
            make_unique<LogicalAccumulate>(accumulateType, flatExprs, mark, children[0]->copy());
        result->semanticBatch = semanticBatch;
        return result;
    }

private:
    common::AccumulateType accumulateType;
    binder::expression_vector flatExprs;
    // Accumulate may be used for optional match, e.g. OPTIONAL MATCH (a). In such case, we use
    // mark to determine if at least one pattern is found.
    std::shared_ptr<binder::Expression> mark;
    bool semanticBatch = false;
};

} // namespace planner
} // namespace lbug
