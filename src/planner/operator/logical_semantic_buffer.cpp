#include "planner/operator/logical_semantic_buffer.h"

#include "binder/expression/expression_util.h"
#include "planner/operator/factorization/flatten_resolver.h"
#include "planner/operator/logical_accumulate.h"

using namespace lbug::binder;

namespace lbug {
namespace planner {

std::string LogicalSemanticBuffer::getExpressionsForPrinting() const {
    return ExpressionUtil::toString(expressions);
}

bool LogicalSemanticBuffer::deliversBatches(const LogicalOperator* op) {
    while (op->getOperatorType() == LogicalOperatorType::FILTER ||
           op->getOperatorType() == LogicalOperatorType::PROJECTION ||
           op->getOperatorType() == LogicalOperatorType::LIMIT ||
           op->getOperatorType() == LogicalOperatorType::MULTIPLICITY_REDUCER) {
        op = op->getChild(0).get();
    }
    if (op->getOperatorType() == LogicalOperatorType::ACCUMULATE) {
        return op->getSchema()->getNumGroups() == 1;
    }
    return op->getOperatorType() == LogicalOperatorType::SCAN_NODE_TABLE ||
           op->getOperatorType() == LogicalOperatorType::ORDER_BY;
}

bool LogicalSemanticBuffer::seesOnlyFlatTuples(const std::shared_ptr<Expression>& expression,
    const Schema& schema) {
    auto analyzer = GroupDependencyAnalyzer(false /* collectDependentExpr */, schema);
    analyzer.visit(expression);
    auto dependentGroups = analyzer.getDependentGroups();
    if (dependentGroups.empty()) {
        return false;
    }
    auto requiredFlatGroups = analyzer.getRequiredFlatGroups();
    for (auto pos : dependentGroups) {
        if (!schema.getGroup(pos)->isFlat() && !requiredFlatGroups.contains(pos)) {
            return false;
        }
    }
    return true;
}

} // namespace planner
} // namespace lbug
