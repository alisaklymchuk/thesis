## Project structure

```text
thesis_experiments/
├── notebooks/
│   ├── blr/           # Bayesian logistic regression experiments
│   └── bimodal/       # Bimodal-target experiments
├── src/
│   └── thesis/
│       ├── algorithms/      # IPLA, MAIPLA and adaptive MAIPLA implementations
│       ├── data_generation/ # Synthetic-data generators
│       ├── models/          # Bayesian logistic regression and bimodal targets
│       └── utils/           # Shared algorithm utilities
├── .gitignore
├── .python-version    # Python version used by the project
├── pyproject.toml     # Project metadata and dependencies
├── results.md         # Experiment notes and results
├── uv.lock            # Locked dependency versions
└── README.md
```


1. Choose mixture component (z\in{1,2}) with probabilities proportional to
$$
w_1 \propto \tfrac12,\mathcal N(y;-\text{scale},\theta,\sigma_1^2+\sigma_y^2),\qquad
w_2 \propto \tfrac12,\mathcal N(y;\theta,\sigma_2^2+\sigma_y^2).
$$
2. Given the chosen component’s mean (\mu_z) and standard deviation (\sigma_z), draw
$$
x\mid y,\theta,z \sim \mathcal N(m_z,v_z),\quad
v_z=(\sigma_z^{-2}+\sigma_y^{-2})^{-1},\quad
m_z=v_z(\mu_z/\sigma_z^2+y/\sigma_y^2).
$$
