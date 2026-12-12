#include <unordered_set>

#include "function/llm/llm_functions.h"
#include "main/client_context.h"
#include "planner/operator/logical_semantic_buffer.h"
#include "processor/expression_mapper.h"
#include "processor/operator/semantic_buffer.h"
#include "processor/plan_mapper.h"
#include "processor/result/factorized_table_util.h"

using namespace lbug::binder;
using namespace lbug::planner;

namespace lbug {
namespace processor {

std::unique_ptr<PhysicalOperator> PlanMapper::mapSemanticBuffer(
    const LogicalOperator* logicalOperator) {
    auto& buffer = logicalOperator->constCast<LogicalSemanticBuffer>();
    // The buffer passes its input on as it is: its schema is that of its child.
    auto schema = buffer.getChild(0)->getSchema();
    auto prevOperator = mapOperator(buffer.getChild(0).get());
    auto payloads = schema->getExpressionsInScope();
    std::vector<DataPos> payloadsPos;
    std::vector<std::pair<data_chunk_pos_t, bool>> chunks;
    std::unordered_set<data_chunk_pos_t> chunksSeen;
    for (auto& payload : payloads) {
        auto pos = getDataPos(*payload, *schema);
        payloadsPos.push_back(pos);
        if (chunksSeen.insert(pos.dataChunkPos).second) {
            chunks.emplace_back(pos.dataChunkPos, schema->getGroup(pos.dataChunkPos)->isFlat());
        }
    }
    // The llm calls the operator above will evaluate, apart from those computed below.
    expression_vector calls;
    for (auto& expression : buffer.getExpressions()) {
        function::LlmCallFunction::collectCalls(
            expression,
            [&](const Expression& part) { return schema->isExpressionInScope(part); }, calls);
    }
    auto exprMapper = ExpressionMapper(schema);
    std::vector<std::unique_ptr<evaluator::ExpressionEvaluator>> callEvaluators;
    for (auto& call : calls) {
        callEvaluators.push_back(exprMapper.getEvaluator(call));
    }
    auto info = SemanticBufferInfo(std::move(payloadsPos),
        FactorizedTableUtils::createFTableSchema(payloads, *schema), std::move(chunks),
        clientContext->getClientConfig()->semanticBufferSize,
        std::max<uint64_t>(1, clientContext->getClientConfig()->llmBatchSize));
    auto printInfo = std::make_unique<SemanticBufferPrintInfo>(buffer.getExpressions());
    return std::make_unique<SemanticBuffer>(std::move(info), std::move(callEvaluators),
        std::make_shared<SemanticBufferSharedState>(), std::move(prevOperator), getOperatorID(),
        std::move(printInfo));
}

} // namespace processor
} // namespace lbug
