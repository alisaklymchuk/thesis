## Project structure

```text
thesis_experiments/
├── configs/          # Experiment configurations and parameters
├── data/             # Datasets and generated data
├── notebooks/        # Exploratory experiments and result analysis
├── src/
│   └── thesis/
│       ├── algorithms/   # Implementations of IPLA, MAIPLA and related algorithms
│       ├── applications/ # Models and test problems (e.g. Bayesian logistic regression)
│       ├── experiments/  # Experiment setup, execution and evaluation
│       └── utils/        # Shared utilities, plotting and visualisation
├── .venv/            # Local Python virtual environment
├── .gitignore
├── .python-version   # Python version used by the project
├── pyproject.toml    # Project metadata and dependencies
├── uv.lock           # Locked dependency versions
└── README.md
```