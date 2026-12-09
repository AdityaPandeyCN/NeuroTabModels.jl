module NeuroTabModelsZygoteExt

using ChainRulesCore: ChainRulesCore, RuleConfig, HasReverseMode, NoTangent, ZeroTangent,
    rrule_via_ad, unthunk
using Lux: AutoZygote
using NeuroTabModels
using NeuroTabModels.Models.ModernNCA: ModernNCAModel, _attend_train, _encode, _nchunks,
    _scores, _temperature, _train_targets
using Zygote

import NeuroTabModels.Fit: get_ad_backend

get_ad_backend(::Val{:zygote}) = AutoZygote()

"""
    _score_grads(m, q, k, d, dS) -> (dq, dk)

Gradients of `s = -d/T`, `d = sqrt(‖q-k‖² + ε)` given `dS` `(num_keys, batch)`,
using ∂d/∂q = (q-k)/d. The `max(0, ·)` clamp in `_pairwise_dist` is treated as
inactive.
"""
function _score_grads(m::ModernNCAModel, q, k, d, dS)
    G = dS ./ (d .* _temperature(m))
    return k * G .- q .* sum(G; dims=1), q * G' .- k .* sum(G; dims=2)'
end

# Chunk keys and their pullback to `ps`; memory-bank embeddings carry no parameter gradient.
function _chunk_keys(cfg, m::ModernNCAModel, cand::AbstractArray, k, ps, st)
    ck = cand[:, :, k]
    return rrule_via_ad(cfg, p_ -> first(_encode(m, ck, p_, st)), ps)
end
_chunk_keys(_, ::ModernNCAModel, (z, idx)::Tuple, k, _, _) = z[:, idx[:, k]], _ -> (nothing, ZeroTangent())

"""
    ChainRulesCore.rrule(::typeof(_attend_train), ...)

FlashAttention-style backward: the forward kept only `p` and `lse`; each key
block is recomputed, `dS = P ∘ (Yᵀ dp − D)` with `D = rowsum(p ∘ dp)`, and
candidate chunks are pulled back through the encoder one at a time.
"""
function ChainRulesCore.rrule(cfg::RuleConfig{>:HasReverseMode}, ::typeof(_attend_train),
    m::ModernNCAModel, zq, yq, cand, cand_y, ps, st)
    sts = Any[]
    p, st_out, lse = _attend_train(m, zq, yq, cand, cand_y, ps, st; sts)
    function attend_train_pullback(Δ)
        dp = unthunk(Δ[1])
        D = sum(p .* dp; dims=1)

        d, s = _scores(m, zq, zq; mask_self=true)
        dS = exp.(s .- lse) .* (_train_targets(m, yq)' * dp .- D)
        dzq = .+(_score_grads(m, zq, zq, d, dS)...)

        dps = ZeroTangent()
        for k in 1:_nchunks(cand)
            zc, enc_pb = _chunk_keys(cfg, m, cand, k, ps, sts[k])
            d, s = _scores(m, zq, zc)
            dS = exp.(s .- lse) .* (_train_targets(m, cand_y[:, k])' * dp .- D)
            dq, dk = _score_grads(m, zq, zc, d, dS)
            dzq = dzq .+ dq
            dps = dps + enc_pb(dk)[2]
        end
        return NoTangent(), NoTangent(), dzq, NoTangent(), NoTangent(), NoTangent(), dps, NoTangent()
    end
    return (p, st_out, lse), attend_train_pullback
end

end
