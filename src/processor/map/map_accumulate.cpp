#include <algorithm>

#include "common/system_config.h"
#include "main/client_context.h"
#include "planner/operator/logical_accumulate.h"
#include "processor/operator/result_collector.h"
#include "processor/operator/semantic_window.h"
#include "processor/plan_mapper.h"
#include "processor/result/factorized_table_util.h"

using namespace lbug::planner;
using namespace lbug::common;

namespace lbug {
namespace processor {

std::unique_ptr<PhysicalOperator> PlanMapper::mapAccumulate(
    const LogicalOperator* logicalOperator) {
    const auto& acc = logicalOperator->constCast<LogicalAccumulate>();
    if (acc.isSemanticBatch() && clientContext->getClientConfig()->semanticBuffer) {
        if (auto window = mapSemanticWindow(logicalOperator)) {
            return window;
        }
    }
    auto outSchema = acc.getSchema();
    auto inSchema = acc.getChild(0)->getSchema();
    auto prevOperator = mapOperator(acc.getChild(0).get());
    auto expressions = acc.getPayloads();
    auto resultCollector = createResultCollector(acc.getAccumulateType(), expressions, inSchema,
        std::move(prevOperator));
    auto table = resultCollector->getResultFTable();
    auto maxMorselSize = table->hasUnflatCol() ? 1 : DEFAULT_VECTOR_CAPACITY;
    if (acc.hasMark()) {
        expressions.push_back(acc.getMark());
    }
    physical_op_vector_t children;
    children.push_back(std::move(resultCollector));
    return createFTableScanAligned(expressions, outSchema, table, maxMorselSize,
        std::move(children));
}

// An accumulate that the planner added to hand an expensive expression whole vectors
// (LogicalAccumulate::isSemanticBatch) and that the optimizer kept, because the operator above
// stops early under a LIMIT (SemanticBufferOptimizer). It does not need all of its input at
// once, only vectors with many tuples, so it stays in the pipeline as a SemanticWindow.
std::unique_ptr<PhysicalOperator> PlanMapper::mapSemanticWindow(
    const LogicalOperator* logicalOperator) {
    const auto& acc = logicalOperator->constCast<LogicalAccumulate>();
    if (acc.getAccumulateType() != AccumulateType::REGULAR || acc.hasMark()) {
        return nullptr;
    }
    auto outSchema = acc.getSchema();
    auto inSchema = acc.getChild(0)->getSchema();
    auto payloads = acc.getPayloads();
    if (payloads.empty()) {
        return nullptr;
    }
    // Flat tuples come in, and go out in one unflat group: what the planner asked the accumulate
    // for. Anything else is left to the accumulate.
    for (auto& payload : payloads) {
        if (!inSchema->getGroup(inSchema->getGroupPos(*payload))->isFlat()) {
            return nullptr;
        }
    }
    auto outputPos = getDataPos(payloads, *outSchema);
    for (auto& pos : outputPos) {
        if (pos.dataChunkPos != outputPos[0].dataChunkPos) {
            return nullptr;
        }
    }
    if (outSchema->getGroup(outputPos[0].dataChunkPos)->isFlat()) {
        return nullptr;
    }
    auto inputPos = getDataPos(payloads, *inSchema);
    auto prevOperator = mapOperator(acc.getChild(0).get());
    const auto size = std::clamp<uint64_t>(clientContext->getClientConfig()->semanticBufferSize, 1,
        DEFAULT_VECTOR_CAPACITY);
    auto info = SemanticWindowInfo(std::move(inputPos), std::move(outputPos),
        FactorizedTableUtils::createFTableSchema(payloads, *inSchema),
        std::make_unique<ResultSetDescriptor>(inSchema), size);
    return std::make_unique<SemanticWindow>(std::move(info),
        std::make_shared<SemanticWindowSharedState>(), std::move(prevOperator), getOperatorID(),
        std::make_unique<SemanticWindowPrintInfo>(size));
}

} // namespace processor
} // namespace lbug
