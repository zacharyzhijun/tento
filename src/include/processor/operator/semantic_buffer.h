#pragma once

#include <condition_variable>
#include <exception>
#include <mutex>

#include "binder/expression/expression.h"
#include "expression_evaluator/expression_evaluator.h"
#include "function/llm/llm_runtime.h"
#include "processor/operator/physical_operator.h"
#include "processor/result/factorized_table.h"
#include "processor/result/result_set.h"

namespace lbug {
namespace processor {

struct SemanticBufferInfo {
    // Everything in scope: the buffer keeps it and passes it on.
    std::vector<DataPos> payloadsPos;
    // A flat column for a payload in a flat group and an unflat column for one in an unflat
    // group, so that a stored tuple is one vector of each unflat group, as it arrived.
    FactorizedTableSchema tableSchema;
    // The data chunks that hold a payload, and whether their group is flat.
    std::vector<std::pair<data_chunk_pos_t, bool>> chunks;
    // Tuples whose inputs are collected before the model is asked (semantic_buffer_size).
    uint64_t size;
    // Tuples of one model request (llm_batch_size).
    uint64_t batchSize;

    SemanticBufferInfo(std::vector<DataPos> payloadsPos, FactorizedTableSchema tableSchema,
        std::vector<std::pair<data_chunk_pos_t, bool>> chunks, uint64_t size, uint64_t batchSize)
        : payloadsPos{std::move(payloadsPos)}, tableSchema{std::move(tableSchema)},
          chunks{std::move(chunks)}, size{size}, batchSize{batchSize} {}
    EXPLICIT_COPY_DEFAULT_MOVE(SemanticBufferInfo);

private:
    SemanticBufferInfo(const SemanticBufferInfo& other)
        : payloadsPos{other.payloadsPos}, tableSchema{other.tableSchema.copy()},
          chunks{other.chunks}, size{other.size}, batchSize{other.batchSize} {}
};

struct SemanticBufferPrintInfo final : OPPrintInfo {
    binder::expression_vector expressions;

    explicit SemanticBufferPrintInfo(binder::expression_vector expressions)
        : expressions{std::move(expressions)} {}

    std::string toString() const override;

    std::unique_ptr<OPPrintInfo> copy() const override {
        return std::unique_ptr<SemanticBufferPrintInfo>(new SemanticBufferPrintInfo(*this));
    }

private:
    SemanticBufferPrintInfo(const SemanticBufferPrintInfo& other)
        : OPPrintInfo{other}, expressions{other.expressions} {}
};

// Shared by the copies of a SemanticBuffer, one per thread. When the input of a thread ends, the
// tuples the thread still holds are fewer than a window, and asked for alone their inputs would
// end in a request that is not full, one for each thread. The threads therefore put their last
// inputs together: a thread whose input has ended leaves them in `tail` and waits until another
// thread asks for them along with a window of its own, or until the input of every thread has
// ended, in which case it asks for all of them.
struct SemanticBufferSharedState {
    // The last inputs of the threads that wait, until a thread takes them.
    struct Tail {
        function::llm::LlmInputCollector inputs;
        // Whether the model has been asked for the inputs; `error` is set if that failed.
        bool isDone = false;
        std::exception_ptr error;
    };

    std::mutex mtx;
    std::condition_variable tailDone;
    // Copies of the operator that may still take tuples from their child.
    uint64_t numFilling = 0;
    std::shared_ptr<Tail> tail = std::make_shared<Tail>();

    // Runs once per execution, so that a cached plan starts anew.
    void reset() {
        std::lock_guard lck{mtx};
        numFilling = 0;
        tail = std::make_shared<Tail>();
    }
};

// Batches the model inputs of the operator above it, a filter or a projection that evaluates
// llm calls, across the vectors of the pipeline.
//
// An llm call asks the model for the tuples of the vector it is evaluated on. After a join or an
// extend a vector often holds one tuple, or the few neighbours of one node, so each request
// would carry as few. The buffer takes vectors from its child until they hold `size` tuples for
// the calls, and keeps them in a factorized table as they arrive: a flat group as its one value
// and an unflat group as one list, so that no group is flattened and the values of a group that
// the calls do not read are not repeated. As each vector arrives the buffer evaluates the calls
// on it under an LlmInputCollector, which gathers their inputs instead of asking the model. It
// then asks for the inputs of all these vectors together, in whole requests, and passes the
// stored tuples on one by one; the operator above evaluates its expression as usual and finds
// every answer in the runtime of the call.
//
// The buffer stays in the pipeline: it holds at most `size` tuples, and a LIMIT above it ends
// the pipeline after the tuples it needs. The tuples leave in data chunks of the buffer's own:
// the operators below keep theirs (rebindResultSet), which the buffer must not overwrite, since
// they may read them again (the next position of a flattened vector, the next matches of a
// probe).
class SemanticBuffer final : public PhysicalOperator {
    static constexpr PhysicalOperatorType type_ = PhysicalOperatorType::SEMANTIC_BUFFER;

public:
    SemanticBuffer(SemanticBufferInfo info,
        std::vector<std::unique_ptr<evaluator::ExpressionEvaluator>> callEvaluators,
        std::shared_ptr<SemanticBufferSharedState> sharedState,
        std::unique_ptr<PhysicalOperator> child, uint32_t id,
        std::unique_ptr<OPPrintInfo> printInfo)
        : PhysicalOperator{type_, std::move(child), id, std::move(printInfo)},
          info{std::move(info)}, callEvaluators{std::move(callEvaluators)},
          sharedState{std::move(sharedState)} {}
    ~SemanticBuffer() override;

    void initGlobalStateInternal(ExecutionContext* /*context*/) override { sharedState->reset(); }

    void initLocalStateInternal(ResultSet* resultSet, ExecutionContext* context) override;

    bool getNextTuplesInternal(ExecutionContext* context) override;

    std::unique_ptr<PhysicalOperator> copy() override;

private:
    // Takes vectors from the child until they hold info.size tuples for the calls, stores
    // them, and asks the model for the inputs of the calls.
    void fill(ExecutionContext* context);
    // Asks for the inputs of a full window, and for those that threads at the end of their input
    // wait for (SemanticBufferSharedState).
    void resolveWindow();
    // Asks for the inputs of the last tuples together with those of the other threads.
    void resolveTail(ExecutionContext* context);
    // This copy takes no more tuples from its child: the threads that wait for the inputs of
    // other threads no longer wait for those of this one.
    void stopFilling();
    // Reads a stored tuple into the data chunks of the operators above.
    void emit(ft_tuple_idx_t tupleIdx);

private:
    SemanticBufferInfo info;
    // The llm calls of the operator above (function::LlmCallFunction::collectCalls).
    std::vector<std::unique_ptr<evaluator::ExpressionEvaluator>> callEvaluators;
    std::shared_ptr<SemanticBufferSharedState> sharedState;
    // Whether this copy counts in sharedState->numFilling.
    bool isFilling = false;
    // The result set of the operators below: the data chunks they were initialized with.
    std::unique_ptr<ResultSet> inputResultSet;
    std::vector<common::ValueVector*> inputVectors;
    std::vector<common::ValueVector*> outputVectors;
    std::vector<common::DataChunkState*> unflatOutputStates;
    std::unique_ptr<FactorizedTable> table;
    // ResultSet::multiplicity of each stored tuple.
    std::vector<uint64_t> multiplicities;
    function::llm::LlmInputCollector collector;
    ft_tuple_idx_t nextTupleIdx = 0;
    bool isInputExhausted = false;
};

} // namespace processor
} // namespace lbug
