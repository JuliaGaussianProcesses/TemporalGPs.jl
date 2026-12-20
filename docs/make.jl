using Documenter, TemporalGPs

makedocs(;
    modules=[TemporalGPs],
    format=Documenter.HTML(; assets=String[]),
    pages=[
        "Home" => "index.md",
    ],
    repo=Remotes.GitHub("JuliaGaussianProcesses", "TemporalGPs.jl"),
    sitename="TemporalGPs.jl",
    authors="willtebbutt <wt0881@my.bristol.ac.uk>",
)

deploydocs(; repo="github.com/JuliaGaussianProcesses/TemporalGPs.jl.git", push_preview=true)
