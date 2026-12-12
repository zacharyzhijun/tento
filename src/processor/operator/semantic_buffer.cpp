#include "processor/operator/semantic_buffer.h"

#include <algorithm>
#include <chrono>

#include "binder/expression/expression_util.h"
#include "common/exception/interrupt.h"
#include "main/client_context.h"
#include "processor/execution_context.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;
using namespace lbug::function;

namespace lbug {
namespace processor {

std::string SemanticBufferPrintInfo::toString() const {
    return "Expressions: " + binder::ExpressionUtil::toString(expressions);
}

std::unique_ptr<PhysicalOperator> SemanticBuffer::copy() {
    std::vector<std::unique_ptr<evaluator::ExpressionEvaluator>> evaluators;
    for (auto& evaluator : callEvaluators) {
        evaluators.push_back(evaluator->copy());
    }
    return std::make_unique<SemanticBuffer>(info.copy(), std::move(evaluators), sharedState,
        children[0]->copy(), id, printInfo->copy());
}

SemanticBuffer::~SemanticBuffer() {
    // A thread that stops early, under a LIMIT or with an error, never reaches the end of its
    // input: the threads that wait must not wait for it.
    stopFilling();
}

void SemanticBuffer::stopFilling() {
    if (!isFilling) {
        return;
    }
    isFilling = false;
    {
        std::lock_guard lck{sharedState->mtx};
        sharedState->numFilling--;
    }
    sharedState->tailDone.notify_all();
}

void SemanticBuffer::initLocalStateInternal(ResultSet* resultSet_, ExecutionContext* context) {
    // The operators below were initialized with the data chunks now in resultSet_. They keep
    // them, in a result set of their own; the operators above, which are initialized after this
    // one, get new data chunks in their place.
    {
        std::lock_guard lck{sharedState->mtx};
        sharedState->numFilling++;
    }
    isFilling = true;
    inputResultSet = std::make_unique<ResultSet>(*resultSet_);
    children[0]->rebindResultSet(inputResultSet.get());
    for (auto& evaluator : callEvaluators) {
        evaluator->init(*inputResultSet, context->clientContext);
    }
    for (auto& pos : info.payloadsPos) {
        inputVectors.push_back(inputResultSet->getValueVector(pos).get());
    }
    auto memoryManager = storage::MemoryManager::Get(*context->clientContext);
    for (auto& [chunkPos, isFlat] : info.chunks) {
        auto& inputChunk = *inputResultSet->getDataChunk(chunkPos);
        const auto numVectors = inputChunk.getNumValueVectors();
        // A state like those of the result set, which is kept for the next execution
        // (ResultSetPool): of full capacity also for a flat group.
        auto outputChunk = std::make_shared<DataChunk>(numVectors);
        if (isFlat) {
            outputChunk->state->setToFlat();
            outputChunk->state->initOriginalAndSelectedSize(1);
        }
        for (auto i = 0u; i < numVectors; ++i) {
            if (inputChunk.valueVectors[i] == nullptr) {
                continue;
            }
            outputChunk->insert(i,
                std::make_shared<ValueVector>(inputChunk.valueVectors[i]->dataType.copy(),
                    memoryManager));
        }
        if (!isFlat) {
            unflatOutputStates.push_back(outputChunk->state.get());
        }
        resultSet_->insert(chunkPos, std::move(outputChunk));
    }
    for (auto& pos : info.payloadsPos) {
        outputVectors.push_back(resultSet_->getValueVector(pos).get());
    }
    table = std::make_unique<FactorizedTable>(memoryManager, info.tableSchema.copy());
}

bool SemanticBuffer::getNextTuplesInternal(ExecutionContext* context) {
    while (true) {
        if (nextTupleIdx < table->getNumTuples()) {
            emit(nextTupleIdx++);
            metrics->numOutputTuple.increase(1);
            return true;
        }
        if (nextTupleIdx > 0) {
            table->clear();
            multiplicities.clear();
            nextTupleIdx = 0;
        }
        if (isInputExhausted) {
            return false;
        }
        fill(context);
    }
}

void SemanticBuffer::fill(ExecutionContext* context) {
    // A vector brings several tuples at once, so a window rarely ends on the tuple that makes
    // it full, and its last request would be left with the few tuples beyond a whole number of
    // requests. The window therefore goes on for a few vectors, until its tuples fill their
    // requests.
    const auto maxNumTuples = info.size + 8 * info.batchSize;
    uint64_t numTuples = 0;
    while (numTuples < info.size ||
           (numTuples % info.batchSize != 0 && numTuples < maxNumTuples)) {
        if (!children[0]->getNextTuple(context)) {
            isInputExhausted = true;
            break;
        }
        const auto numRowsBefore = collector.getNumRows();
        {
            llm::LlmInputCollector::Scope scope{collector};
            for (auto& evaluator : callEvaluators) {
                evaluator->evaluate();
            }
        }
        table->append(inputVectors);
        multiplicities.resize(table->getNumTuples(), inputResultSet->multiplicity);
        // A vector whose inputs are all NULL has no tuple for the calls but still takes room.
        numTuples += std::max<uint64_t>(1, collector.getNumRows() - numRowsBefore);
    }
    if (isInputExhausted) {
        resolveTail(context);
    } else {
        resolveWindow();
    }
}

void SemanticBuffer::resolveWindow() {
    std::shared_ptr<SemanticBufferSharedState::Tail> tail;
    {
        std::lock_guard lck{sharedState->mtx};
        if (sharedState->tail->inputs.hasRows()) {
            tail = std::move(sharedState->tail);
            sharedState->tail = std::make_shared<SemanticBufferSharedState::Tail>();
        }
    }
    if (tail == nullptr) {
        collector.resolve();
        return;
    }
    // No other thread reaches the inputs of a tail that was taken.
    collector.take(tail->inputs);
    try {
        collector.resolve();
    } catch (...) {
        {
            std::lock_guard lck{sharedState->mtx};
            tail->error = std::current_exception();
            tail->isDone = true;
        }
        sharedState->tailDone.notify_all();
        throw;
    }
    {
        std::lock_guard lck{sharedState->mtx};
        tail->isDone = true;
    }
    sharedState->tailDone.notify_all();
}

void SemanticBuffer::resolveTail(ExecutionContext* context) {
    std::unique_lock lck{sharedState->mtx};
    // In one step with leaving the inputs: a thread that waits must not find that no thread is
    // filling before the inputs of this one are there.
    if (isFilling) {
        isFilling = false;
        sharedState->numFilling--;
        sharedState->tailDone.notify_all();
    }
    if (!collector.hasRows()) {
        return;
    }
    auto tail = sharedState->tail;
    tail->inputs.take(collector);
    while (!tail->isDone) {
        if (sharedState->tail == tail && sharedState->numFilling == 0) {
            // No thread will bring further inputs: this one asks.
            sharedState->tail = std::make_shared<SemanticBufferSharedState::Tail>();
            lck.unlock();
            std::exception_ptr error;
            try {
                tail->inputs.resolve();
            } catch (...) {
                error = std::current_exception();
            }
            lck.lock();
            tail->error = error;
            tail->isDone = true;
            sharedState->tailDone.notify_all();
            break;
        }
        sharedState->tailDone.wait_for(lck, std::chrono::milliseconds(50));
        if (context->clientContext->interrupted()) {
            throw InterruptException{};
        }
    }
    if (tail->error != nullptr) {
        std::rethrow_exception(tail->error);
    }
}

void SemanticBuffer::emit(ft_tuple_idx_t tupleIdx) {
    // An operator above may have left a selection on a vector it read.
    for (auto state : unflatOutputStates) {
        state->getSelVectorUnsafe().setToUnfiltered();
    }
    table->scan(outputVectors, tupleIdx, 1 /* numTuplesToScan */);
    resultSet->multiplicity = multiplicities[tupleIdx];
}

} // namespace processor
} // namespace lbug
