# Fit MaskTab at several model sizes and training set sizes on the full Higgs data (11M rows), and
# write one row per fit to `scaling.csv`, which `bench-scaling.qmd` reads.
#
#   julia --project=quarto quarto/benchmarks/scaling.jl
#
# Needs an NVIDIA GPU. The sweep takes hours, so each fit is saved as soon as it ends and a rerun
# skips the ones already in `scaling.csv`. Delete the file to start over.
# Then render the page from this folder:
#
#   quarto render bench-scaling.qmd --output-dir ../../docs/src/quarto

include(joinpath(@__DIR__, "benchmarks.jl"))
using NeuroTabModels.Models
using NeuroTabModels.Models.Embeddings
using NeuroTabModels.Fit.Lux: parameterlength
using CUDA, cuDNN, Zygote
using Downloads

const SCALING_FILE = joinpath(@__DIR__, "scaling.csv")
const HIGGS_FILE = joinpath(tempdir(), "HIGGS.csv.gz")
const HIGGS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz"

const TRAIN_ROWS = [100_000, 1_000_000, 10_000_000]
# every fit sees at most this many rows, so 200, 20 and 2 passes over the training sets above
const ROWS_SEEN = 20_000_000
const SIZES = [
    (; width=16, layers=2, heads=4),
    (; width=64, layers=4, heads=4),
    (; width=128, layers=4, heads=8),
    (; width=256, layers=6, heads=8),
]
const SEEDS = 1:3

# Learning rates tried by each size, 3x apart. `k = 0` is 0.003 for width 64 with 4 layers, scaled by
# 1 / sqrt(relative parameter count) for the other sizes, the rule of the MaskTab paper.
const LR_ROWS = 1_000_000
learning_rate(s, k) = round(0.003 * sqrt((64^2 * 4) / (s.width^2 * s.layers)) * 3.0^k; sigdigits=2)

masktab(s; lr, seed, nrounds) = NeuroTabRegressor(
    MaskTabConfig(; stack_size=s.layers, nheads=s.heads);
    embedding_config=EmbeddingLayer(; num=LinearEmbeddings(; d_embedding=s.width, activation=:identity)),
    loss=:logloss, lr, seed, nrounds, early_stopping_rounds=20, batchsize=1024,
    backend=:zygote, device=:gpu,
)

isfile(HIGGS_FILE) || Downloads.download(HIGGS_URL, HIGGS_FILE)
feature_names = ["x$i" for i in 1:28]
df = CSV.read(HIGGS_FILE, DataFrame; header=["target"; feature_names], types=Float32)
@assert nrow(df) == 11_000_000 "incomplete download, delete $HIGGS_FILE and retry"
# the first 100k rows are in every training set
for f in feature_names
    x = @view df[1:first(TRAIN_ROWS), f]
    df[!, f] .= (df[!, f] .- mean(x)) ./ std(x)
end
# the last 500k rows are the published test set
dtest = df[(end - 499_999):end, :]
deval = df[(end - 599_999):(end - 500_000), :]

info = run_info()

function run_fit(s, rows, lr, seed)
    if isfile(SCALING_FILE)
        done = CSV.read(SCALING_FILE, DataFrame)
        any((done.width .== s.width) .& (done.rows .== rows) .& (done.lr .== lr) .& (done.seed .== seed)) && return nothing
    end

    train(nrounds, dtrain) = NeuroTabModels.fit(masktab(s; lr, seed, nrounds), dtrain; feature_names, target_name="target", deval, verbosity=0)
    # one round on a few rows first, so the timing leaves out compilation
    train(1, view(df, 1:1024, :))
    train_time = @elapsed m = train(ROWS_SEEN ÷ rows, view(df, 1:rows, :))

    logger = m.info[:logger]
    metrics = test_metrics(:binary, m(dtest), dtest.target)
    result = (;
        info..., rows, s..., lr, seed, params=parameterlength(m.chain),
        passes=logger[:nrounds], best_pass=logger[:best_iter], eval_logloss=logger[:best_metric],
        (Symbol(k) => v for (k, v) in metrics)..., train_time,
    )
    CSV.write(SCALING_FILE, [result]; append=isfile(SCALING_FILE))
    @info "fit done" result
    return nothing
end

function best_lr(s)
    r = CSV.read(SCALING_FILE, DataFrame)
    r = r[(r.width .== s.width) .& (r.rows .== LR_ROWS) .& (r.seed .== first(SEEDS)), :]
    return r.lr[argmin(r.eval_logloss)]
end

# try three rates on `LR_ROWS` rows, then go on past the best one while it is the lowest or highest tried
function search_lr(s)
    lo, hi = -1, 1
    try_lr(k) = run_fit(s, LR_ROWS, learning_rate(s, k), first(SEEDS))
    foreach(try_lr, lo:hi)
    while best_lr(s) in (learning_rate(s, lo), learning_rate(s, hi))
        best_lr(s) == learning_rate(s, lo) ? try_lr(lo -= 1) : try_lr(hi += 1)
    end
end

# all sizes with the first seed come before the other seeds, so an interrupted sweep still covers the grid
for seed in SEEDS, s in SIZES
    seed == first(SEEDS) && search_lr(s)
    foreach(rows -> run_fit(s, rows, best_lr(s), seed), TRAIN_ROWS)
end
