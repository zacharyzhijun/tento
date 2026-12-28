#pragma once

#include <unordered_set>

#include "planner/operator/logical_plan.h"

namespace lbug {
namespace optimizer {

// Decides how the inputs of an expensive expression such as llm() are batched when the operator
// that evaluates it, a filter or a projection, would get one tuple, or a few, with each vector.
//
// The planner materializes the flattened input of such an operator in an accumulate
// (Planner::appendSemanticBatchIfNecessary), and the plan is optimized with it. This optimizer
// then replaces the accumulate by a semantic buffer (LogicalSemanticBuffer), which keeps the
// tuples factorized and stays in the pipeline. The accumulate is kept below an operator that
// stops early under a LIMIT (LogicalFilter::getLimitNum, LogicalProjection::getScoreLimit):
// such an operator draws slices from whole vectors of flat tuples, which is what the accumulate
// gives it. The plan mapper does not let that accumulate break the pipeline either: it becomes
// a semantic window, which passes the flat tuples on a vector at a time
// (PlanMapper::mapSemanticWindow).
class SemanticBufferOptimizer {
public:
    // Before the factorization rewriter: takes the planner's accumulates out of the plan.
    void removeBatchAccumulates(planner::LogicalPlan* plan);
    // After the factorization rewriter: adds a buffer below every filter and projection that
    // needs one in the final plan.
    void insertBuffers(planner::LogicalPlan* plan);

private:
    void collectAccumulatesToKeep(planner::LogicalOperator* op);
    void removeAccumulates(planner::LogicalOperator* op);
    void insertBuffer(planner::LogicalOperator* op);

private:
    std::unordered_set<const planner::LogicalOperator*> accumulatesToKeep;
};

} // namespace optimizer
} // namespace lbug
