#include "processor/operator/semantic_window.h"

#include <algorithm>

#include "main/client_context.h"
#include "processor/execution_context.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;

namespace lbug {
namespace processor {

std::string SemanticWindowPrintInfo::toString() const {
    return "Tuples: " + std::to_string(size);
}

void SemanticWindow::initLocalStateInternal(ResultSet* resultSet_, ExecutionContext* context) {
    auto memoryManager = storage::MemoryManager::Get(*context->clientContext);
    // PhysicalOperator::initLocalState leaves the operators below to this one.
    inputResultSet = std::make_unique<ResultSet>(info.inputDescriptor.get(), memoryManager);
    children[0]->initLocalState(inputResultSet.get(), context);
    for (auto& pos : info.inputPos) {
        inputVectors.push_back(inputResultSet->getValueVector(pos).get());
    }
    for (auto& pos : info.outputPos) {
        outputVectors.push_back(resultSet_->getValueVector(pos).get());
    }
    outputState = resultSet_->getDataChunk(info.outputPos[0].dataChunkPos)->state.get();
    table = std::make_unique<FactorizedTable>(memoryManager, info.tableSchema.copy());
    std::lock_guard lck{sharedState->mtx};
    sharedState->numFilling++;
}

bool SemanticWindow::getNextTuplesInternal(ExecutionContext* context) {
    while (true) {
        if (table == nullptr) {
            // The tuples of this thread went to another one (takeTail).
            return false;
        }
        const auto numTuples = table->getNumTuples() - nextTupleIdx;
        if (numTuples >= info.size || (isInputExhausted && numTuples > 0)) {
            const auto numTuplesToScan = std::min<uint64_t>(numTuples, info.size);
            // The operator above may have left a selection on the vectors.
            outputState->getSelVectorUnsafe().setToUnfiltered();
            table->scan(outputVectors, nextTupleIdx, numTuplesToScan);
            nextTupleIdx += numTuplesToScan;
            metrics->numOutputTuple.increase(numTuplesToScan);
            return true;
        }
        if (isInputExhausted) {
            return false;
        }
        // Every tuple of the table has been passed on.
        if (nextTupleIdx > 0) {
            table->clear();
            nextTupleIdx = 0;
        }
        if (fill(context)) {
            isInputExhausted = true;
            if (!takeTail()) {
                return false;
            }
        }
    }
}

bool SemanticWindow::fill(ExecutionContext* context) {
    while (table->getNumTuples() < info.size) {
        if (numPendingCopies == 0) {
            if (!children[0]->getNextTuple(context)) {
                return true;
            }
            numPendingCopies = inputResultSet->multiplicity;
        }
        // The child keeps its tuple until it is asked for the next one, so the copies beyond
        // this window go into the next.
        const auto numCopies =
            std::min<uint64_t>(numPendingCopies, info.size - table->getNumTuples());
        for (auto i = 0u; i < numCopies; ++i) {
            table->append(inputVectors);
        }
        numPendingCopies -= numCopies;
    }
    return false;
}

bool SemanticWindow::takeTail() {
    std::lock_guard lck{sharedState->mtx};
    sharedState->numFilling--;
    if (sharedState->numFilling > 0) {
        // Another thread still takes tuples: it, or one after it, passes these on.
        if (table->getNumTuples() > 0) {
            if (sharedState->tail == nullptr) {
                sharedState->tail = std::move(table);
            } else {
                sharedState->tail->merge(*table);
            }
        }
        table = nullptr;
        return false;
    }
    if (sharedState->tail != nullptr) {
        sharedState->tail->merge(*table);
        table = std::move(sharedState->tail);
    }
    return table->getNumTuples() > 0;
}

} // namespace processor
} // namespace lbug
