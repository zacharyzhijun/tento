#include "binder/expression_visitor.h"
#include "main/client_context.h"
#include "planner/operator/factorization/flatten_resolver.h"
#include "planner/operator/logical_accumulate.h"
#include "planner/operator/logical_semantic_buffer.h"
#include "planner/planner.h"

using namespace lbug::binder;
using namespace lbug::common;

namespace lbug {
namespace planner {

void Planner::tryAppendAccumulate(LogicalPlan& plan) {
    if (plan.getLastOperator()->getOperatorType() == LogicalOperatorType::ACCUMULATE) {
        return;
    }
    appendAccumulate(plan);
}

void Planner::appendAccumulate(LogicalPlan& plan) {
    appendAccumulate(AccumulateType::REGULAR, expression_vector{}, nullptr /* mark */, plan);
}

void Planner::appendOptionalAccumulate(std::shared_ptr<Expression> mark, LogicalPlan& plan) {
    appendAccumulate(AccumulateType::OPTIONAL_, expression_vector{}, mark, plan);
}

void Planner::appendAccumulate(const expression_vector& flatExprs, LogicalPlan& plan) {
    appendAccumulate(AccumulateType::REGULAR, flatExprs, nullptr /* mark */, plan);
}

void Planner::appendAccumulate(AccumulateType accumulateType, const expression_vector& flatExprs,
    std::shared_ptr<Expression> mark, LogicalPlan& plan) {
    auto op =
        make_shared<LogicalAccumulate>(accumulateType, flatExprs, mark, plan.getLastOperator());
    appendFlattens(op->getGroupPositionsToFlatten(), plan);
    op->setChild(0, plan.getLastOperator());
    op->computeFactorizedSchema();
    plan.setLastOperator(std::move(op));
}

void Planner::appendExpensiveProjectionIfNecessary(const expression_vector& expressions,
    LogicalPlan& plan) {
    if (plan.isEmpty() || !clientContext->getClientConfig()->semanticBatching) {
        return;
    }
    auto schema = plan.getSchema();
    expression_vector expensive;
    for (auto& expression : expressions) {
        if (ExpressionVisitor::isExpensive(*expression) &&
            !schema->isExpressionInScope(*expression)) {
            expensive.push_back(expression);
        }
    }
    if (expensive.empty()) {
        return;
    }
    auto expressionsToProject = schema->getExpressionsInScope();
    for (auto& expression : expensive) {
        expressionsToProject.push_back(expression);
    }
    appendProjection(expressionsToProject, plan);
}

void Planner::appendSemanticBatchIfNecessary(const expression_vector& expressions,
    LogicalPlan& plan) {
    if (!clientContext->getClientConfig()->semanticBatching) {
        return;
    }
    auto schema = plan.getSchema();
    auto expressionsInScope = schema->getExpressionsInScope();
    if (expressionsInScope.empty()) {
        return;
    }
    const bool batchedInput =
        LogicalSemanticBuffer::deliversBatches(plan.getLastOperator().get());
    for (auto& expression : expressions) {
        if (!ExpressionVisitor::isExpensive(*expression)) {
            continue;
        }
        if (!batchedInput || LogicalSemanticBuffer::seesOnlyFlatTuples(expression, *schema)) {
            // Flatten everything and materialize it. With only flat columns the factorized table
            // is scanned back in vectors of up to DEFAULT_VECTOR_CAPACITY rows, all in one unflat
            // group (map_accumulate.cpp), so the expensive function gets whole batches. With
            // semantic_buffer on, nothing is materialized in the end: the optimizer replaces
            // this accumulate by a semantic buffer, which keeps the tuples factorized and does
            // not break the pipeline (SemanticBufferOptimizer), and below an operator that stops
            // early under a LIMIT the plan mapper makes it a semantic window, which passes the
            // flat tuples on a vector at a time (PlanMapper::mapSemanticWindow).
            appendAccumulate(expressionsInScope, plan);
            plan.getLastOperator()->cast<LogicalAccumulate>().setSemanticBatch(true);
            return;
        }
    }
}

} // namespace planner
} // namespace lbug
