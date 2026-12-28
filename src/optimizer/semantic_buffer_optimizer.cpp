#include "optimizer/semantic_buffer_optimizer.h"

#include "binder/expression_visitor.h"
#include "planner/operator/logical_accumulate.h"
#include "planner/operator/logical_filter.h"
#include "planner/operator/logical_projection.h"
#include "planner/operator/logical_semantic_buffer.h"

using namespace lbug::binder;
using namespace lbug::planner;

namespace lbug {
namespace optimizer {

static bool isBatchAccumulate(const LogicalOperator& op) {
    return op.getOperatorType() == LogicalOperatorType::ACCUMULATE &&
           op.constCast<LogicalAccumulate>().isSemanticBatch();
}

// Whether the operator stops evaluating its expensive expression once a LIMIT above it has
// enough tuples.
static bool stopsEarly(const LogicalOperator& op) {
    switch (op.getOperatorType()) {
    case LogicalOperatorType::FILTER:
        return op.constCast<LogicalFilter>().hasLimitNum();
    case LogicalOperatorType::PROJECTION:
        return op.constCast<LogicalProjection>().hasScoreLimit();
    default:
        return false;
    }
}

void SemanticBufferOptimizer::removeBatchAccumulates(LogicalPlan* plan) {
    accumulatesToKeep.clear();
    collectAccumulatesToKeep(plan->getLastOperator().get());
    removeAccumulates(plan->getLastOperator().get());
}

void SemanticBufferOptimizer::collectAccumulatesToKeep(LogicalOperator* op) {
    if (stopsEarly(*op)) {
        // The accumulate that batches the input of the operator, possibly below operators that
        // an optimizer put in between.
        auto current = op->getChild(0).get();
        while (current->getOperatorType() == LogicalOperatorType::PROJECTION ||
               current->getOperatorType() == LogicalOperatorType::FILTER ||
               current->getOperatorType() == LogicalOperatorType::MULTIPLICITY_REDUCER) {
            current = current->getChild(0).get();
        }
        if (isBatchAccumulate(*current)) {
            accumulatesToKeep.insert(current);
        }
    }
    for (auto i = 0u; i < op->getNumChildren(); ++i) {
        collectAccumulatesToKeep(op->getChild(i).get());
    }
}

void SemanticBufferOptimizer::removeAccumulates(LogicalOperator* op) {
    for (auto i = 0u; i < op->getNumChildren(); ++i) {
        auto child = op->getChild(i);
        while (isBatchAccumulate(*child) && !accumulatesToKeep.contains(child.get())) {
            child = child->getChild(0);
            op->setChild(i, child);
        }
        removeAccumulates(child.get());
    }
}

void SemanticBufferOptimizer::insertBuffers(LogicalPlan* plan) {
    insertBuffer(plan->getLastOperator().get());
}

void SemanticBufferOptimizer::insertBuffer(LogicalOperator* op) {
    for (auto i = 0u; i < op->getNumChildren(); ++i) {
        insertBuffer(op->getChild(i).get());
    }
    if (stopsEarly(*op)) {
        return;
    }
    expression_vector expressions;
    switch (op->getOperatorType()) {
    case LogicalOperatorType::FILTER: {
        auto predicate = op->constCast<LogicalFilter>().getPredicate();
        if (ExpressionVisitor::isExpensive(*predicate)) {
            expressions.push_back(std::move(predicate));
        }
    } break;
    case LogicalOperatorType::PROJECTION: {
        auto childSchema = op->getChild(0)->getSchema();
        for (auto& expression : op->constCast<LogicalProjection>().getExpressionsToProject()) {
            if (ExpressionVisitor::isExpensive(*expression) &&
                !childSchema->isExpressionInScope(*expression)) {
                expressions.push_back(expression);
            }
        }
    } break;
    default:
        return;
    }
    if (expressions.empty()) {
        return;
    }
    auto child = op->getChild(0);
    auto schema = child->getSchema();
    if (schema->getExpressionsInScope().empty()) {
        return;
    }
    // What the operator reads, below the flattens the operator itself asks for.
    auto input = child.get();
    while (input->getOperatorType() == LogicalOperatorType::FLATTEN) {
        input = input->getChild(0).get();
    }
    if (isBatchAccumulate(*input)) {
        return;
    }
    bool isNeeded = !LogicalSemanticBuffer::deliversBatches(input);
    for (auto& expression : expressions) {
        isNeeded = isNeeded || LogicalSemanticBuffer::seesOnlyFlatTuples(expression, *schema);
    }
    if (!isNeeded) {
        return;
    }
    auto buffer = std::make_shared<LogicalSemanticBuffer>(std::move(expressions), child);
    buffer->computeFactorizedSchema();
    op->setChild(0, std::move(buffer));
}

} // namespace optimizer
} // namespace lbug
