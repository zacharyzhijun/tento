#pragma once

#include <mutex>

#include "processor/operator/physical_operator.h"
#include "processor/result/factorized_table.h"
#include "processor/result/result_set.h"
#include "processor/result/result_set_descriptor.h"

namespace lbug {
namespace processor {

struct SemanticWindowInfo {
    // The payloads in the result set of the operators below, each in a flat group.
    std::vector<DataPos> inputPos;
    // The payloads in the result set of the operators above, all in one unflat group.
    std::vector<DataPos> outputPos;
    // One flat column for each payload.
    FactorizedTableSchema tableSchema;
    // The result set of the operators below.
    std::unique_ptr<ResultSetDescriptor> inputDescriptor;
    // Tuples of a window: semantic_buffer_size, at most the capacity of a vector.
    uint64_t size;

    SemanticWindowInfo(std::vector<DataPos> inputPos, std::vector<DataPos> outputPos,
        FactorizedTableSchema tableSchema, std::unique_ptr<ResultSetDescriptor> inputDescriptor,
        uint64_t size)
        : inputPos{std::move(inputPos)}, outputPos{std::move(outputPos)},
          tableSchema{std::move(tableSchema)}, inputDescriptor{std::move(inputDescriptor)},
          size{size} {}
    EXPLICIT_COPY_DEFAULT_MOVE(SemanticWindowInfo);

private:
    SemanticWindowInfo(const SemanticWindowInfo& other)
        : inputPos{other.inputPos}, outputPos{other.outputPos},
          tableSchema{other.tableSchema.copy()}, inputDescriptor{other.inputDescriptor->copy()},
          size{other.size} {}
};

struct SemanticWindowPrintInfo final : OPPrintInfo {
    uint64_t size;

    explicit SemanticWindowPrintInfo(uint64_t size) : size{size} {}

    std::string toString() const override;

    std::unique_ptr<OPPrintInfo> copy() const override {
        return std::unique_ptr<SemanticWindowPrintInfo>(new SemanticWindowPrintInfo(*this));
    }

private:
    SemanticWindowPrintInfo(const SemanticWindowPrintInfo& other)
        : OPPrintInfo{other}, size{other.size} {}
};

// Shared by the copies of a SemanticWindow, one per thread. When the input of a thread ends, the
// tuples it still holds are fewer than a window. The threads put them together: a thread whose
// input has ended leaves them in `tail`, and the last thread to end passes all of them on, in
// whole windows.
struct SemanticWindowSharedState {
    std::mutex mtx;
    // Copies of the operator that may still take tuples from their child.
    uint64_t numFilling = 0;
    std::unique_ptr<FactorizedTable> tail;

    // Runs once per execution, so that a cached plan starts anew.
    void reset() {
        std::lock_guard lck{mtx};
        numFilling = 0;
        tail = nullptr;
    }
};

// Hands an operator that stops early, a filter under a LIMIT or the projection of the single
// sort key llm_score(...) of an ORDER BY ... LIMIT, its input in vectors of `size` tuples.
//
// Such an operator evaluates its expensive expression on slices of a vector and stops once the
// LIMIT has enough tuples (Filter::selectUntilLimit, Projection::evaluateUntilScoreLimit), so it
// needs vectors with many tuples, while after a join or an extend a vector often holds one. The
// planner puts an accumulate below it, which flattens its input (LogicalAccumulate::
// isSemanticBatch). As a pipeline breaker, that accumulate materializes the whole input before
// the operator above sees its first vector: the joins below run to their end although the LIMIT
// needs a few tuples. This operator takes its place in the pipeline. It takes flat tuples from
// its child, keeps at most a window of them, and passes them on as one vector; when the
// operator above has enough, the pipeline ends, and the joins below with it. The model is not
// asked here: the operator above asks for the slices it draws.
//
// The operators below have a result set of their own, which this operator creates and
// initializes them with: their schema has the payloads in flat groups, that of the operators
// above has them in one unflat group, as on the two sides of an accumulate.
class SemanticWindow final : public PhysicalOperator {
    static constexpr PhysicalOperatorType type_ = PhysicalOperatorType::SEMANTIC_WINDOW;

public:
    SemanticWindow(SemanticWindowInfo info, std::shared_ptr<SemanticWindowSharedState> sharedState,
        std::unique_ptr<PhysicalOperator> child, uint32_t id,
        std::unique_ptr<OPPrintInfo> printInfo)
        : PhysicalOperator{type_, std::move(child), id, std::move(printInfo)},
          info{std::move(info)}, sharedState{std::move(sharedState)} {}

    void initGlobalStateInternal(ExecutionContext* /*context*/) override { sharedState->reset(); }

    void initLocalStateInternal(ResultSet* resultSet, ExecutionContext* context) override;

    bool getNextTuplesInternal(ExecutionContext* context) override;

    std::unique_ptr<PhysicalOperator> copy() override {
        return std::make_unique<SemanticWindow>(info.copy(), sharedState, children[0]->copy(), id,
            printInfo->copy());
    }

private:
    // Takes tuples from the child until the table holds a window. Returns whether the input of
    // this thread has ended.
    bool fill(ExecutionContext* context);
    // At the end of the input: leaves the tuples of this thread to the last thread, or, as the
    // last thread, takes those the other threads left. Returns whether this thread passes
    // tuples on.
    bool takeTail();

private:
    SemanticWindowInfo info;
    std::shared_ptr<SemanticWindowSharedState> sharedState;
    std::unique_ptr<ResultSet> inputResultSet;
    std::vector<common::ValueVector*> inputVectors;
    std::vector<common::ValueVector*> outputVectors;
    common::DataChunkState* outputState = nullptr;
    std::unique_ptr<FactorizedTable> table;
    // The next tuple of the table to pass on.
    ft_tuple_idx_t nextTupleIdx = 0;
    // Copies of the child's current tuple (ResultSet::multiplicity) that the window had no room
    // for.
    uint64_t numPendingCopies = 0;
    bool isInputExhausted = false;
};

} // namespace processor
} // namespace lbug
