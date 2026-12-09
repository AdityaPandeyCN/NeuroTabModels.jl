module ModernNCA

export ModernNCAConfig

import ..Models
import ..Models: Architecture, NeuroTabModel
import ..Losses: LossType, MSE, MAE, Huber, LogLoss, MLogLoss
import ...Data: feature_matrix

using Lux
using Lux: Functors
using ReactantCore: @trace, Periodic
using LuxCore
using NNlib: relu
using Random: randperm, AbstractRNG
using StatsBase: sample
using DataFrames: AbstractDataFrame
using CategoricalArrays

"""
    ModernNCAConfig(; d_embedding=128, n_blocks=2, d_block=256,
                     dropout=0.1, temperature=1.0, sample_rate=0.8,
                     corpus_chunk_size=2048, eps=1f-8, memory_bank=false)

Hyperparameters for ModernNCA. Pass as the `arch` argument to `NeuroTabRegressor`
or `NeuroTabClassifier`.

# Arguments
- `d_embedding`: encoder output dimension.
- `n_blocks`, `d_block`: number and hidden width of MLP blocks after the linear layer.
- `dropout`: dropout rate inside each block; skipped when `<= 0`.
- `temperature`: softmax temperature on negative pairwise distances.
- `sample_rate`: fraction of the batch complement sampled as candidates per
  training step (Stochastic Neighborhood Sampling). `1.0` uses the full complement.
- `corpus_chunk_size`: keys encoded and attended per chunk, in training and
  inference. This is the memory knob.
- `eps`: numerical floor under `sqrt` and as a `temperature` lower bound.
- `memory_bank`: train against stored key embeddings instead of encoding the
  candidates every step (Wu et al., 2018). Each step encodes only the query batch
  and refreshes its rows in the bank, so the cost per step no longer grows with the
  encoder; keys are slightly stale and receive no gradient.
"""
struct ModernNCAConfig <: Architecture
    d_embedding::Int
    n_blocks::Int
    d_block::Int
    dropout::Float32
    temperature::Float32
    sample_rate::Float32
    corpus_chunk_size::Int
    eps::Float32
    memory_bank::Bool
end

function ModernNCAConfig(;
    d_embedding::Int=128, n_blocks::Int=2, d_block::Int=256,
    dropout::Real=0.1, temperature::Real=1.0, sample_rate::Real=0.8,
    corpus_chunk_size::Int=2048, eps::Real=1.0f-8, memory_bank::Bool=false,
)
    corpus_chunk_size > 0 || throw(ArgumentError("corpus_chunk_size must be positive"))
    return ModernNCAConfig(d_embedding, n_blocks, d_block, Float32(dropout),
        Float32(temperature), Float32(sample_rate), corpus_chunk_size, Float32(eps), memory_bank)
end

include("model.jl")

"""
    (cfg::ModernNCAConfig)(; ins, outsize, loss=MSE)

Build a `ModernNCAModel` with a `NoOpLayer` embedding. Prefer
`Models.build_chain` so the real feature embedding lives inside the model.

# Arguments
- `ins`: number of input features after embedding (or raw features if `NoOpLayer`).
- `outsize`: output size (`1` for MSE/MAE/Huber/LogLoss, `K` for MLogLoss).
- `loss`: `MSE`, `MAE`, `Huber`, `LogLoss`, or `MLogLoss`.
"""
(cfg::ModernNCAConfig)(; ins, outsize, loss::LossType=MSE(), kwargs...) =
    _build_model(cfg, NoOpLayer(), ins, outsize, loss)

"""
    Models.build_chain(cfg::ModernNCAConfig, embedding; ins, outsize, loss)

Build `ModernNCAModel` with `embedding` inside the Lux container so query and
corpus rows share one encoder.

# Arguments
- `cfg`: ModernNCA config.
- `embedding`: feature-embedding layer.
- `ins`: embedding output dimension (encoder input size).
- `outsize`: output size (`1` for MSE/MAE/Huber/LogLoss, `K` for MLogLoss).
- `loss`: `MSE`, `MAE`, `Huber`, `LogLoss`, or `MLogLoss`.
"""
Models.build_chain(cfg::ModernNCAConfig, embedding; ins, outsize, loss, kwargs...) =
    _build_model(cfg, embedding, ins, outsize, loss)

"""
    ModernNCALoader

Training iterator yielding `((x, cand, cand_y, y), y)`. Query rows follow a
shuffled epoch permutation; `n_cand` candidates are resampled every step from
the complement of the query batch and delivered chunk-major: `cand` is
`(ins, chunk, n_cand ÷ chunk)` features, or `(bank, idx)` with `idx`
`(chunk, n_cand ÷ chunk)` into the memory bank, and `cand_y` `(chunk, n_cand ÷ chunk)`.

# Arguments
- `full_x`: feature matrix `(ins, N)`.
- `full_y`: encoded targets of length `N`.
- `bank`: [`MemoryBank`](@ref) of key embeddings, or `nothing` to encode candidates.
- `batchsize`: query rows per step.
- `n_cand`: candidate rows sampled from the batch complement; a multiple of `chunk`.
- `chunk`: `corpus_chunk_size`.
- `rng`: sampler for the epoch permutation and candidate indices.
- `corpus_dev`: where `full_x`/`full_y` live; index vectors are moved there.
- `batch_dev`: moves each gathered batch to the training device.
"""
struct ModernNCALoader{X,Y,B,R<:AbstractRNG,DC,DB}
    full_x::X
    full_y::Y
    bank::B
    batchsize::Int
    n_cand::Int
    chunk::Int
    rng::R
    corpus_dev::DC
    batch_dev::DB
end

"""
    MemoryBank(z, rows, model, write!)

Key embeddings `z` `(d_embedding, N)` for every training row, on the training device.
`rows` are the rows of the last query batch; `write!` re-encodes them in test mode with
the updated parameters after the step and stores the result.
"""
mutable struct MemoryBank{Z,R,M,W}
    z::Z
    rows::R
    model::M
    write!::W
end

function _write_bank!(z, rows, m::ModernNCAModel, x, ps, st)
    z[:, rows] = first(_encode(m, x, ps, st))
    return nothing
end

function _gather(l::ModernNCALoader, idx)
    idx = l.corpus_dev(idx)
    return l.full_x[:, idx], l.full_y[idx]
end

function _candidates(l::ModernNCALoader{<:Any,<:Any,Nothing}, idx)
    x, y = _gather(l, vec(idx))
    return reshape(x, size(x, 1), size(idx)...), reshape(y, size(idx))
end
_candidates(l::ModernNCALoader, idx) = (l.bank.z, idx), reshape(l.full_y[l.corpus_dev(vec(idx))], size(idx))

Models.after_step!(::ModernNCALoader{<:Any,<:Any,Nothing}, ::Any, ::Any, ::Any) = nothing

function Models.after_step!(l::ModernNCALoader, ((x, _, _, _), _), ps, st)
    bank = l.bank
    bank.write!(bank.z, bank.rows, bank.model, x, ps, Lux.testmode(st))
    return nothing
end

Base.length(l::ModernNCALoader) = fld(size(l.full_x, 2), l.batchsize)

"""
    Base.iterate(l::ModernNCALoader, state=nothing)

One training step. `state = (perm, start)`. Candidates are drawn from `perm`
outside the window `start:stop` with an index skip, so the complement is never
materialised.

# Arguments
- `l`: loader.
- `state`: `(perm, start)` after the first call; `nothing` starts a new epoch.
"""
function Base.iterate(l::ModernNCALoader, state=nothing)
    n = size(l.full_x, 2)
    perm, start = state === nothing ? (randperm(l.rng, n), 1) : state
    stop = start + l.batchsize - 1
    stop > n && return nothing

    rows = perm[start:stop]
    x, y = _gather(l, rows)
    js = sample(l.rng, 1:(n - l.batchsize), l.n_cand; replace=false)
    cand, cand_y = _candidates(l, reshape(perm[@. ifelse(js < start, js, js + l.batchsize)], l.chunk, :))
    x, cand, cand_y, y = l.batch_dev((x, cand, cand_y, y))
    l.bank === nothing || (l.bank.rows = l.batch_dev(rows))
    return ((x, cand, cand_y, y), y), (perm, stop + 1)
end

"""
    build_corpus(df, features, target_name, loss, scalers) -> (full_x, full_y)

Feature matrix `(ins, N)` as `Float32` and encoded targets.

# Arguments
- `df`: training data frame.
- `features`: feature layout from `m.info[:features]`.
- `target_name`: target column.
- `loss`: `MSE`, `MAE`, `Huber`, `LogLoss`, or `MLogLoss`.
- `scalers`: target mean/std for MSE/MAE/Huber, or `nothing`.
"""
function build_corpus(df::AbstractDataFrame, features, target_name,
    loss::LossType, scalers)
    full_x = feature_matrix(df, features)
    return full_x, _encode_targets(df, target_name, loss, scalers)
end

"""
    _encode_targets(df, target_name, loss, scalers)

MLogLoss: 1-based `UInt32` codes. LogLoss: `Float32` in `{0, 1}`. MSE/MAE/Huber:
`Float32`, scaled.
"""
_encode_targets(df, target_name, ::MLogLoss, _) =
    UInt32.(CategoricalArrays.levelcode.(df[!, target_name]))

function _encode_targets(df, target_name, ::LogLoss, _)
    col = df[!, target_name]
    eltype(col) <: CategoricalValue || return Float32.(col)
    length(CategoricalArrays.levels(col)) == 2 ||
        error("For `loss=:logloss`, target must have exactly 2 classes.")
    return Float32.(CategoricalArrays.levelcode.(col) .- 1)
end

function _encode_targets(df, target_name, ::Union{MSE,MAE,Huber}, scalers)
    y = Float32.(df[!, target_name])
    isnothing(scalers) || (y .= (y .- scalers.mu) ./ scalers.sigma)
    return y
end

"""
    Models.train_dataloader(cfg::ModernNCAConfig, ...)

Build `ModernNCALoader` and stash the raw corpus on `m.info[:nca_ref]`.
`n_cand = floor(sample_rate × (N − batchsize))`, rounded down to a multiple of
the chunk `min(n_cand, corpus_chunk_size)`. `sample_rate ≥ 1` uses the full
complement; `batchsize == N` gives `n_cand = 0`. Backends: `:zygote` and `:reactant`. Weights, offsets,
group padding, and multiple targets are rejected.

# Arguments
- `cfg`: ModernNCA config.
- `m`: fitted model wrapper.
- `df`: training data frame.
- `target_name`
- `loss`
- `scalers`
- `batchsize`
- `dev`: device
- `rng`
- `ps`, `st`: initial parameters and states, used to fill the memory bank.
"""
function Models.train_dataloader(cfg::ModernNCAConfig, m::NeuroTabModel, ::Any, df;
    target_name, loss, scalers, batchsize, dev, rng, ps, st,
    weight_name=nothing, offset_name=nothing, group_name=nothing, backend=:zygote, kwargs...)
    backend in (:zygote, :reactant) ||
        throw(ArgumentError("ModernNCA training supports :zygote or :reactant (got $backend)"))
    for (val, name) in
        ((weight_name, :weight_name), (offset_name, :offset_name), (group_name, :group_name))
        isnothing(val) || throw(ArgumentError("ModernNCA does not support `$name`"))
    end
    target_name isa Symbol || throw(ArgumentError("ModernNCA does not support multiple targets"))
    cx, cy = build_corpus(df, m.info[:features], target_name, loss, scalers)
    m.info[:nca_ref] = (cx=cx, cy=cy)
    n = size(cx, 2)
    batchsize = min(batchsize, n)
    pool = n - batchsize
    n_cand = pool == 0 ? 0 :
             cfg.sample_rate >= 1.0f0 ? pool :
             max(Int(floor(cfg.sample_rate * pool)), 1)
    chunk = clamp(n_cand, 1, cfg.corpus_chunk_size)
    n_cand = n_cand ÷ chunk * chunk
    # Reactant compiles every eager `getindex` on a device array, so gather on the host there.
    corpus_dev, batch_dev = dev isa Lux.ReactantDevice ? (identity, dev) : (dev, identity)
    bank = nothing
    if cfg.memory_bank
        st = Lux.testmode(st)
        corpus, _ = _corpus(m.chain, m.info, dev, ps, st, backend)
        z3, zt = cpu_device()(corpus.z)
        z = dev(hcat(reshape(z3, size(z3, 1), :), zt))
        rows0, x0 = batch_dev(collect(1:batchsize)), batch_dev(cx[:, 1:batchsize])
        bank = MemoryBank(z, rows0, m.chain,
            Models.compile_fn(Val(backend), _write_bank!, z, rows0, m.chain, x0, ps, st))
    end
    return ModernNCALoader(corpus_dev(cx), corpus_dev(cy), bank, batchsize, n_cand,
        chunk, rng, corpus_dev, batch_dev)
end

function _corpus(m::ModernNCAModel, info, dev, ps, st, backend)
    ref, chunk = info[:nca_ref], m.cfg.corpus_chunk_size
    x, y = dev(_stack(ref.cx, chunk)), dev(_stack(_target_layout(m.loss, ref.cy), chunk))
    encode = Models.compile_fn(Val(backend), _encode_all, m, x, ps, st)
    return Corpus(x, y, encode(m, x, ps, st)), encode
end

struct CorpusBatches{D,C,E}
    data::D
    corpus::C
    encode::E
end

Base.length(b::CorpusBatches) = length(b.data)

function Base.iterate(b::CorpusBatches, state...)
    next = iterate(b.data, state...)
    next === nothing && return nothing
    d, s = next
    return ((d[1], b.corpus), Base.tail(d)...), s
end

"""
    Models.eval_dataloader(m::ModernNCAModel, info, data, dev, ps, st)

Attach a [`Corpus`](@ref) to every eval batch `(x, y, ...)`; the encoding
refreshes per round through `Models.prepare_eval!`.

# Arguments
- `m`: ModernNCA model.
- `info`: fit metadata; must contain `:nca_ref` and `:backend`.
- `data`: default eval iterator of `(x, y, ...)`.
- `dev`: device.
- `ps`, `st`: parameters and states for the initial encoding.
"""
function Models.eval_dataloader(m::ModernNCAModel, info, data, dev, ps, st)
    corpus, encode = _corpus(m, info, dev, ps, st, info[:backend])
    return CorpusBatches(data, corpus, encode)
end

function Models.prepare_eval!(m::ModernNCAModel, b::CorpusBatches, ps, st)
    b.corpus.z = b.encode(m, b.corpus.x, ps, st)
    return nothing
end

"""
    Models.infer_dataloader(m::ModernNCAModel, info, data, dev, ps, st)

Attach a [`Corpus`](@ref) encoded once here to every inference batch. With
`grouped=true`, preserve each batch's row mask.

# Arguments
- `m`: ModernNCA model.
- `info`: fit metadata; must contain `:nca_ref`.
- `data`: default inference iterator.
- `dev`: device.
- `ps`, `st`: parameters and (test-mode) states used to encode the corpus.
- `backend`: AD backend; `:reactant` compiles the corpus encoding.
- `grouped`: if `true`, keep each batch's row mask.
"""
function Models.infer_dataloader(m::ModernNCAModel, info, data, dev, ps, st;
    backend=:zygote, grouped::Bool=false)
    corpus, _ = _corpus(m, info, dev, ps, st, backend)
    return grouped ?
           Iterators.map(d -> ((d[1], corpus), d[2]), data) :
           Iterators.map(x -> (x, corpus), data)
end

end
