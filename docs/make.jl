using Documenter
using Immersa

makedocs(;
    sitename = "Immersa.jl",
    modules  = [Immersa],
    repo     = Remotes.GitHub("ImmersionLab", "Immersa.jl"),
    format   = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical  = "https://immersionlab.github.io/Immersa.jl",
        edit_link  = "main",
        collapselevel = 1,
        # One page per src/ folder: body_domain and fluid_domain are large
        # (~140 KB / ~105 KB) and grow with every new model, so raise the default
        # 100 KiB warning / 200 KiB error thresholds.
        size_threshold_warn = 250 * 2^10,
        size_threshold      = 500 * 2^10,
    ),
    # Every docstring in src/ is pulled in by the per-file `@autodocs` blocks of
    # docs/src/API/*.md, so a new docstring shows up without touching the docs.
    # Exported names without a docstring are reported as warnings, not errors.
    checkdocs = :exports,
    warnonly  = [:missing_docs],
    pages = [
        "Home"              => "index.md",
        "Case files"        => "case_files.md",
        "Examples"          => "examples.md",
        "Code architecture" => "architecture.md",
        "API reference"     => [
            "Overview"            => "API/index.md",
            "fluid_domain/"       => "API/fluid_domain.md",
            "body_domain/"        => "API/body_domain.md",
            "interface-coupling/" => "API/interface_coupling.md",
            "init/"               => "API/init.md",
            "time_stepping/"      => "API/time_stepping.md",
            "post_proc/"          => "API/post_proc.md",
            "config/"             => "API/config.md",
            "utils/"              => "API/utils.md",
        ],
    ],
)

deploydocs(;
    repo      = "github.com/ImmersionLab/Immersa.jl",
    devbranch = "main",
    push_preview = false,
)
