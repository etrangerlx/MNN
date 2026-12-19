//
//  HexagonLinearAttention.cpp
//  MNN
//
//  See HexagonLinearAttention.hpp. State handling mirrors CPULinearAttention without the prefix-cache
//  files (HexagonAttention does not implement those either): the conv / recurrent state is zeroed when
//  the whole history is reset, kept for decode and reuse-kv continuations, and a partial erase is refused.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "HexagonLinearAttention.hpp"

#include <cstring>

#include "backend/hexagon/backend/HexagonBackend.hpp"
#include "backend/hexagon/backend/HexagonRuntime.hpp"
#include "core/KVMeta.hpp"
#include "core/TensorUtils.hpp"

namespace MNN {

static bool _isC4(const Tensor* t) {
    return t != nullptr && TensorUtils::getDescribe(t)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
}

// Packed [tokens, channels, 1, 1] fp16 tensor.
static bool _isPackedTokens(const Tensor* t, int channels) {
    return _isC4(t) && t->dimensions() == 4 && t->length(2) == 1 && t->length(3) == 1 && t->length(0) > 0 &&
           t->length(1) == channels && HexagonBackend::getBytes(t) == 2;
}

HexagonLinearAttention::State::~State() {
    if (allocBackend == nullptr) {
        return;
    }
    for (auto t :
         {&convState, &rnnState, &gateConst, &convSnap, &rnnSnap, &qkvSnap, &gateSnap, &betaSnap}) {
        if (*t != nullptr) {
            allocBackend->onReleaseBuffer(t->get(), Backend::STATIC);
            t->reset();
        }
    }
}

HexagonLinearAttention::HexagonLinearAttention(Backend* backend, const DSPLinearAttnParam& param,
                                               std::vector<float> gateConst, std::shared_ptr<State> state)
    : HexagonExecution(backend), mParam(param), mGateConstHost(std::move(gateConst)), mState(std::move(state)) {
    mMeta = (KVMeta*)(backend->getMetaPtr());
}

// Shape checks shared by creation (when tensors are known) and resize. StaticModule pre-creates this op
// with no tensors so prefill and decode share one state, so creation alone cannot rely on them.
static bool _tensorsSupported(const DSPLinearAttnParam& p, const std::vector<Tensor*>& inputs,
                              const std::vector<Tensor*>& outputs) {
    if (inputs.size() < 4 || outputs.size() != 1 || inputs[0] == nullptr || inputs[3] == nullptr) {
        return false;
    }
    auto qkv = inputs[0];
    auto convW = inputs[3];
    if (!_isC4(qkv) || !_isC4(outputs[0]) || HexagonBackend::getBytes(outputs[0]) != 2) {
        return false;
    }
    const int D = qkv->length(1);
    if (!_isPackedTokens(qkv, D) || _isC4(convW) || convW->dimensions() != 3 || convW->length(1) != 1 ||
        HexagonBackend::getBytes(convW) != 2 || convW->length(2) < 1 || convW->length(2) > 8) {
        return false;
    }
    if (p.type == DSP_LINEAR_ATTN_SHORT_CONV) {
        return D % 192 == 0 && convW->length(0) == D / 3;
    }
    return D == 2 * p.numKHeads * p.headKDim + p.numVHeads * p.headVDim && convW->length(0) == D &&
           _isPackedTokens(inputs[1], p.numVHeads) && _isPackedTokens(inputs[2], p.numVHeads) &&
           inputs[1]->length(0) == qkv->length(0) && inputs[2]->length(0) == qkv->length(0);
}

HexagonLinearAttention* HexagonLinearAttention::create(Backend* backend, const Op* op,
                                                       const std::vector<Tensor*>& inputs,
                                                       const std::vector<Tensor*>& outputs) {
    auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    if (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_LINEAR_ATTN) == 0) {
        return nullptr;
    }
    auto param = op->main_as_LinearAttentionParam();
    if (param == nullptr || param->attn_type() == nullptr) {
        return nullptr;
    }
    const auto type = param->attn_type()->str();
    DSPLinearAttnParam p;
    ::memset(&p, 0, sizeof(p));
    p.numKHeads = param->num_k_heads();
    p.numVHeads = param->num_v_heads();
    p.headKDim = param->head_k_dim();
    p.headVDim = param->head_v_dim();
    p.useL2Norm = param->use_qk_l2norm() ? 1 : 0;
    std::vector<float> gateConst;
    if (type == "short_conv") {
        p.type = DSP_LINEAR_ATTN_SHORT_CONV;
    } else if (type == "gated_delta_rule") {
        p.type = DSP_LINEAR_ATTN_GATED_DELTA;
        const int Hk = p.numKHeads, Hv = p.numVHeads, dk = p.headKDim, dv = p.headVDim;
        if (Hk <= 0 || Hv <= 0 || Hv % Hk != 0 || dk % 64 != 0 || dv % 64 != 0 || dk > 256 || dv > 256) {
            return nullptr;
        }
        if (param->gate_fold()) {
            // A folded graph has no gate chain left: malformed constants must be rejected, never ignored.
            if (param->gate_coef() == nullptr || param->gate_bias() == nullptr ||
                (int)param->gate_coef()->size() != Hv || (int)param->gate_bias()->size() != Hv) {
                return nullptr;
            }
            p.gateFold = 1;
            gateConst.assign(param->gate_coef()->begin(), param->gate_coef()->end());
            gateConst.insert(gateConst.end(), param->gate_bias()->begin(), param->gate_bias()->end());
        }
    } else {
        return nullptr;
    }
    if (!inputs.empty() && !_tensorsSupported(p, inputs, outputs)) {
        return nullptr;
    }
    return new HexagonLinearAttention(backend, p, std::move(gateConst), std::shared_ptr<State>(new State));
}

bool HexagonLinearAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (dst == nullptr) {
        return true;
    }
    // Prefill and decode executions share the recurrent state, as on the CPU.
    *dst = new HexagonLinearAttention(bn, mParam, mGateConstHost, mState);
    return true;
}

ErrorCode HexagonLinearAttention::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                             std::vector<HexagonCommand>& dst) {
    auto hexBackend = static_cast<HexagonBackend*>(backend());
    const bool gdr = mParam.type == DSP_LINEAR_ATTN_GATED_DELTA;
    if (!_tensorsSupported(mParam, inputs, outputs)) {
        MNN_ERROR("[Hexagon] LinearAttention: unsupported tensor layout (needs packed C4, batch 1)\n");
        return NOT_SUPPORT;
    }
    const int L = inputs[0]->length(0);
    if (mParam.convDim != 0 && (mParam.convDim != inputs[0]->length(1) || mParam.kernelSize != inputs[3]->length(2))) {
        return NOT_SUPPORT; // the persistent state was sized for another shape
    }
    mParam.convDim = inputs[0]->length(1);
    mParam.kernelSize = inputs[3]->length(2);
    mParam.seqLen = L;
    const int blocks = gdr ? mParam.convDim / 64 : mParam.convDim / 192;

    // Persistent buffers: allocated once and shared with the clones.
    auto acquireStatic = [&](std::shared_ptr<Tensor>& t, size_t bytes) {
        if (t != nullptr) {
            return true;
        }
        t.reset(Tensor::createDevice<int8_t>({(int)std::max<size_t>(bytes, 128)}));
        if (!backend()->onAcquireBuffer(t.get(), Backend::STATIC)) {
            t.reset();
            return false;
        }
        mState->allocBackend = backend();
        mState->needZero = true;
        return true;
    };
    if (!acquireStatic(mState->convState, (size_t)blocks * (mParam.kernelSize - 1) * 64 * sizeof(float))) {
        return OUT_OF_MEMORY;
    }
    if (gdr && !acquireStatic(mState->rnnState,
                              (size_t)mParam.numVHeads * mParam.headKDim * mParam.headVDim * sizeof(float))) {
        return OUT_OF_MEMORY;
    }
    if (mParam.gateFold && mState->gateConst == nullptr) {
        mState->gateConst.reset(Tensor::createDevice<float>({(int)mGateConstHost.size()}));
        if (!backend()->onAcquireBuffer(mState->gateConst.get(), Backend::STATIC)) {
            mState->gateConst.reset();
            return OUT_OF_MEMORY;
        }
        ::memcpy(HexagonBackend::getPtr(mState->gateConst.get()), mGateConstHost.data(),
                 mGateConstHost.size() * sizeof(float));
        hexBackend->markHostInput(mState->gateConst.get());
        mState->allocBackend = backend();
    }

    // Zeroing commands, issued from onExecute when the sequence restarts.
    mZeroCmd.clear();
    for (auto state : {mState->convState.get(), mState->rnnState.get()}) {
        if (state == nullptr) {
            continue;
        }
        int size = (int)state->elementSize();
        mZeroCmd.emplace_back();
        mZeroCmd.back().build(hexBackend, DSP_OP_ZERO, &size, sizeof(size), {}, {HexagonBackend::getDevicePtr(state)},
                              {}, {state});
    }

    mWorkspace.reset();
    if (gdr) {
        const size_t bytes = (size_t)L * mParam.convDim * sizeof(float) +
                             (size_t)DSP_LINEAR_ATTN_MAX_WORKERS * DSP_LINEAR_ATTN_SCRATCH_BYTES;
        mWorkspace.reset(Tensor::createDevice<int8_t>({(int)bytes}));
        if (!backend()->onAcquireBuffer(mWorkspace.get(), Backend::DYNAMIC)) {
            mWorkspace.reset();
            return OUT_OF_MEMORY;
        }
    }
    const std::pair<int, int> none = {-1, 0};
    std::vector<std::pair<int, int>> inputFds = {
        HexagonBackend::getDevicePtr(inputs[0]),
        gdr ? HexagonBackend::getDevicePtr(inputs[1]) : none,
        gdr ? HexagonBackend::getDevicePtr(inputs[2]) : none,
        HexagonBackend::getDevicePtr(inputs[3]),
        mState->gateConst ? HexagonBackend::getDevicePtr(mState->gateConst.get()) : none,
    };
    std::vector<std::pair<int, int>> outputFds = {
        HexagonBackend::getDevicePtr(outputs[0]),
        HexagonBackend::getDevicePtr(mState->convState.get()),
        gdr ? HexagonBackend::getDevicePtr(mState->rnnState.get()) : none,
        gdr ? HexagonBackend::getDevicePtr(mWorkspace.get()) : none,
    };
    std::vector<Tensor*> cmdInputs = {inputs[0], gdr ? inputs[1] : nullptr, gdr ? inputs[2] : nullptr, inputs[3],
                                      mState->gateConst.get()};
    std::vector<Tensor*> cmdOutputs = {outputs[0], mState->convState.get(), mState->rnnState.get(), mWorkspace.get()};
    dst.emplace_back();
    dst.back().build(hexBackend, DSP_OP_LINEAR_ATTN, &mParam, sizeof(mParam), inputFds, outputFds, cmdInputs,
                     cmdOutputs);
    if (mWorkspace) {
        backend()->onReleaseBuffer(mWorkspace.get(), Backend::DYNAMIC);
    }
    // Speculative-verify snapshots for gated delta rule. Sized by the verify block length and kept
    // across rounds: the rollback call itself arrives with spec_block == 0.
    if (mMeta != nullptr && mMeta->spec_block > 0 && gdr) {
        const int specLen = (int)mMeta->spec_block;
        const size_t convStateBytes = (size_t)blocks * (mParam.kernelSize - 1) * 64 * sizeof(float);
        const size_t rnnStateBytes = (size_t)mParam.numVHeads * mParam.headKDim * mParam.headVDim * sizeof(float);
        const size_t qkvSnapBytes = (size_t)specLen * mParam.convDim * 2;
        const size_t gateSnapBytes = (size_t)specLen * ((mParam.numVHeads + 63) / 64) * 64 * 2;
        auto ensure = [&](std::shared_ptr<Tensor>& slot, size_t bytes) {
            if (slot != nullptr && (size_t)slot->elementSize() >= bytes) {
                return true;
            }
            if (slot != nullptr) {
                backend()->onReleaseBuffer(slot.get(), Backend::STATIC);
                slot.reset();
            }
            slot.reset(Tensor::createDevice<int8_t>({(int)std::max<size_t>(bytes, 128)}));
            if (!backend()->onAcquireBuffer(slot.get(), Backend::STATIC)) {
                slot.reset();
                return false;
            }
            mState->allocBackend = backend();
            return true;
        };
        if (!ensure(mState->convSnap, convStateBytes) || !ensure(mState->rnnSnap, rnnStateBytes) ||
            !ensure(mState->qkvSnap, qkvSnapBytes) || !ensure(mState->gateSnap, gateSnapBytes) ||
            !ensure(mState->betaSnap, gateSnapBytes)) {
            mState->convSnap.reset();
            mState->rnnSnap.reset();
            mState->qkvSnap.reset();
            mState->gateSnap.reset();
            mState->betaSnap.reset();
            mState->snapLen = 0;
            return OUT_OF_MEMORY;
        }
    }
    return NO_ERROR;
}

// qkv/gate/beta arrive as [channel-block][L][64] fp16; the snapshot transposes them to
// [L][channel-block][64] so that replaying token t is one contiguous slice (the L=1 kernel
// indexes exactly that layout).
static void _snapshotTokens(void* dst, const void* src, int nblocks, int L) {
    char* d = (char*)dst;
    const char* s = (const char*)src;
    const size_t blk = 64 * 2; // one 64-channel fp16 vector
    for (int t = 0; t < L; ++t) {
        for (int cb = 0; cb < nblocks; ++cb) {
            ::memcpy(d + ((size_t)t * nblocks + cb) * blk, s + ((size_t)cb * L + t) * blk, blk);
        }
    }
}

ErrorCode HexagonLinearAttention::specRollback(HexagonBackend* hexBackend, const std::vector<Tensor*>& inputs,
                                               const std::vector<Tensor*>& outputs, int accepted) {
    auto* state = mState.get();
    if (accepted < 0 || state->snapLen == 0 || state->convSnap == nullptr || state->rnnSnap == nullptr ||
        state->qkvSnap == nullptr || state->gateSnap == nullptr || state->betaSnap == nullptr) {
        return NOT_SUPPORT;
    }
    // Restore the pre-block state, then replay the accepted prefix one token at a time: each
    // replay is the same seqLen=1 DSP command the AR decode path uses, so the resulting state
    // matches AR bit-for-bit. The replayed outputs are scratch and get overwritten by the
    // current call's main command (queued afterwards, executed in order).
    const size_t convBytes = (size_t)(mParam.convDim / 64) * (mParam.kernelSize - 1) * 64 * sizeof(float);
    const size_t rnnBytes = (size_t)mParam.numVHeads * mParam.headKDim * mParam.headVDim * sizeof(float);
    ::memcpy(HexagonBackend::getPtr(state->convState.get()), HexagonBackend::getPtr(state->convSnap.get()),
             convBytes);
    ::memcpy(HexagonBackend::getPtr(state->rnnState.get()), HexagonBackend::getPtr(state->rnnSnap.get()),
             rnnBytes);
    hexBackend->markHostInput(state->convState.get());
    hexBackend->markHostInput(state->rnnState.get());
    const size_t qkvTokBytes = (size_t)(mParam.convDim / 64) * 64 * 2;
    const size_t gateTokBytes = (size_t)((mParam.numVHeads + 63) / 64) * 64 * 2;
    const auto qkvDev = HexagonBackend::getDevicePtr(state->qkvSnap.get());
    const auto gateDev = HexagonBackend::getDevicePtr(state->gateSnap.get());
    const auto betaDev = HexagonBackend::getDevicePtr(state->betaSnap.get());
    const auto convWDev = HexagonBackend::getDevicePtr(inputs[3]);
    const auto gateConstDev = HexagonBackend::getDevicePtr(state->gateConst.get());
    const auto outDev = HexagonBackend::getDevicePtr(outputs[0]);
    const auto convStateDev = HexagonBackend::getDevicePtr(state->convState.get());
    const auto rnnStateDev = HexagonBackend::getDevicePtr(state->rnnState.get());
    const auto wsDev = HexagonBackend::getDevicePtr(mWorkspace.get());
    DSPLinearAttnParam replayParam = mParam;
    replayParam.seqLen = 1;
    for (int t = 0; t < accepted; ++t) {
        std::vector<std::pair<int, int>> inputFds = {
            {qkvDev.first, qkvDev.second + (int)(t * qkvTokBytes)},
            {gateDev.first, gateDev.second + (int)(t * gateTokBytes)},
            {betaDev.first, betaDev.second + (int)(t * gateTokBytes)},
            convWDev,
            gateConstDev,
        };
        std::vector<std::pair<int, int>> outputFds = {outDev, convStateDev, rnnStateDev, wsDev};
        std::vector<Tensor*> cmdInputs = {state->qkvSnap.get(), state->gateSnap.get(), state->betaSnap.get(),
                                          inputs[3], state->gateConst.get()};
        std::vector<Tensor*> cmdOutputs = {outputs[0], state->convState.get(), state->rnnState.get(),
                                           mWorkspace.get()};
        HexagonCommand cmd;
        cmd.build(hexBackend, DSP_OP_LINEAR_ATTN, &replayParam, sizeof(replayParam), inputFds, outputFds, cmdInputs,
                  cmdOutputs);
        if (cmd.execute() != 0) {
            return OUT_OF_MEMORY;
        }
    }
    state->snapLen = 0;
    return NO_ERROR;
}

ErrorCode HexagonLinearAttention::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mValid) {
        return NOT_SUPPORT;
    }
    const int L = inputs.empty() ? 0 : (int)inputs[0]->length(0);
    if (mMeta != nullptr && mMeta->remove > 0 && (mMeta->previous != mMeta->remove || mMeta->n_reserve > 0)) {
        // Partial erase after a speculative verify: roll back to the pre-block snapshot. The
        // recurrent state folds every past token, so anything else is refused.
        const bool partialErase = (mMeta->previous != mMeta->remove) && (mMeta->n_reserve == 0);
        const bool canRollback = partialErase && mParam.type == DSP_LINEAR_ATTN_GATED_DELTA &&
                                 mState->snapLen > 0 && mMeta->remove <= (size_t)mState->snapLen;
        if (!canRollback) {
            MNN_ERROR("[Hexagon] LinearAttention: cannot erase part of the %zu-token history; reset all of it instead\n",
                      mMeta->previous);
            return NOT_SUPPORT;
        }
        const ErrorCode err = specRollback(static_cast<HexagonBackend*>(backend()), inputs, outputs,
                                             mState->snapLen - (int)mMeta->remove);
        if (err != NO_ERROR) {
            return err;
        }
    }
    const bool restart = mMeta == nullptr ? mParam.seqLen > 1 : mMeta->previous == mMeta->remove;
    if (mState->needZero || restart) {
        for (auto& cmd : mZeroCmd) {
            if (cmd.execute() != 0) {
                return OUT_OF_MEMORY;
            }
        }
        mState->needZero = false;
        mState->snapLen = 0;
    }
    // Capture the verify block's inputs and pre-block state before the DSP mutates them, so a
    // later rejection can roll back. Skipped on full reset (the state is zeroed anyway).
    auto* hexBackend = static_cast<HexagonBackend*>(backend());
    if (mParam.type == DSP_LINEAR_ATTN_GATED_DELTA && mMeta != nullptr && mMeta->spec_block > 0 &&
        (int)mMeta->spec_block == L && mMeta->previous != mMeta->remove && mState->qkvSnap != nullptr &&
        inputs.size() > 2 && inputs[1] != nullptr && inputs[2] != nullptr) {
        auto* state = mState.get();
        // The block's qkv/gate/beta are produced by preceding ops whose commands are only queued
        // (batched until the next flush), so their host buffers are stale here. Flush first to
        // make the DSP-written inputs visible before snapshotting them for replay.
        hexBackend->flushCommand();
        const size_t convBytes = (size_t)(mParam.convDim / 64) * (mParam.kernelSize - 1) * 64 * sizeof(float);
        const size_t rnnBytes = (size_t)mParam.numVHeads * mParam.headKDim * mParam.headVDim * sizeof(float);
        _snapshotTokens(HexagonBackend::getPtr(state->qkvSnap.get()), HexagonBackend::getPtr(inputs[0]),
                        mParam.convDim / 64, L);
        const int gateBlocks = (mParam.numVHeads + 63) / 64;
        _snapshotTokens(HexagonBackend::getPtr(state->gateSnap.get()), HexagonBackend::getPtr(inputs[1]), gateBlocks,
                        L);
        _snapshotTokens(HexagonBackend::getPtr(state->betaSnap.get()), HexagonBackend::getPtr(inputs[2]), gateBlocks,
                        L);
        ::memcpy(HexagonBackend::getPtr(state->convSnap.get()), HexagonBackend::getPtr(state->convState.get()),
                 convBytes);
        ::memcpy(HexagonBackend::getPtr(state->rnnSnap.get()), HexagonBackend::getPtr(state->rnnState.get()),
                 rnnBytes);
        hexBackend->markHostInput(state->qkvSnap.get());
        hexBackend->markHostInput(state->gateSnap.get());
        hexBackend->markHostInput(state->betaSnap.get());
        hexBackend->markHostInput(state->convSnap.get());
        hexBackend->markHostInput(state->rnnSnap.get());
        state->snapLen = L;
    }
    return HexagonExecution::onExecute(inputs, outputs);
}

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
