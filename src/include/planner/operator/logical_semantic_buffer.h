#pragma once

#include "planner/operator/logical_operator.h"

namespace lbug {
namespace planner {

// Stands below a filter or a projection that evaluates an expensive expression such as llm()
// where that operator would otherwise get one tuple, or a few, with each vector, so that each
// model request would carry as few. The buffer keeps the tuples it receives as they are,
// factorized, collects the inputs of the expensive calls over many vectors, asks the model for
// them together, and then passes the tuples on; the operator above finds the answers computed
// (processor::SemanticBuffer). It does not break the pipeline and does not change the schema.
class LogicalSemanticBuffer final : public LogicalOperator {
    static constexpr LogicalOperatorType type_ = LogicalOperatorType::SEMANTIC_BUFFER;

public:
    LogicalSemanticBuffer(binder::expression_vector expressions,
        std::shared_ptr<LogicalOperator> child)
        : LogicalOperator{type_, std::move(child)}, expressions{std::move(expressions)} {}

    void computeFactorizedSchema() override { copyChildSchema(0); }
    void computeFlatSchema() override { copyChildSchema(0); }

    std::string getExpressionsForPrinting() const override;

    // The expensive expressions of the operator above.
    const binder::expression_vector& getExpressions() const { return expressions; }

    std::unique_ptr<LogicalOperator> copy() override {
        return make_unique<LogicalSemanticBuffer>(expressions, children[0]->copy());
    }

    // Whether the vectors op produces carry whole batches of tuples: they come straight from a
    // node table scan, an accumulate of flat columns only or an ORDER BY (which read their tuples
    // back in vectors of up to DEFAULT_VECTOR_CAPACITY), possibly through filters, projections
    // and LIMIT. Otherwise, e.g. after a join, the schema may still show an unflat group while
    // each vector holds a single tuple at run time (a unique join key matches one build tuple),
    // so an expensive function would get one tuple per call. An accumulate that keeps unflat
    // groups (e.g. the one before SET) is read back one stored tuple at a time, with only that
    // tuple's values in each unflat group.
    static bool deliversBatches(const LogicalOperator* op);
    // Whether the expression is evaluated one tuple at a time under the schema: an expression is
    // evaluated once per vector of its unflat dependent group, so when every group it depends on
    // is flat, an expensive function gets one tuple per call and cannot batch model requests.
    static bool seesOnlyFlatTuples(const std::shared_ptr<binder::Expression>& expression,
        const Schema& schema);

private:
    binder::expression_vector expressions;
};

} // namespace planner
} // namespace lbug
