# Bayesian Hierarchical Player-Impact Model with Market Overlay

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyMC 5+](https://img.shields.io/badge/PyMC-5%2B-orange.svg)](https://www.pymc.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Motivation & Alpha Thesis

NFL betting markets efficiently incorporate headline information — quarterback injuries,
win-loss records, and home-field advantage.  What they are systematically **slow to price**:

- **Lineup composition effects**: Which specific combination of skill players is active?
  A receiver corps missing its slot weapon has measurably different EPA per target than
  the nominal depth chart suggests.
- **Positional fatigue dynamics**: Players facing their third game in 21 days exhibit
  statistically significant late-game production declines in snap-weighted EPA.
- **Matchup-specific synergies**: Certain run-blocking schemes generate surplus yardage
  against specific defensive fronts in ways that aggregate team ratings do not capture.
- **Form vs. reputation lag**: Glicko-2 ratings update weekly on margin-of-victory,
  capturing team momentum that closing lines take 2–3 weeks to fully reflect.

This project builds a **Bayesian hierarchical model** that decomposes team scoring into
player-level, lineup-level, and team-level effects with fatigue and rest covariates.
It overlays **Glicko-2 time-varying ratings** for form adjustment, simulates game
outcomes via **Monte Carlo**, and compares model-implied distributions against betting
market closing lines to **identify mispricings**.

> **Disclaimer**: This software is for research and educational purposes only.
> It does not constitute financial or wagering advice.

---

## Finance Analogy

The model architecture maps directly onto multi-level factor models in equity
quantitative research:

| NFL Model Component              | Finance Analog                                 |
|----------------------------------|------------------------------------------------|
| Player effects (EPA per play)    | Firm-level α (idiosyncratic return)            |
| Lineup composition               | Factor exposures (β loadings)                  |
| Team offensive / defensive effect| Sector-level factor                            |
| Fatigue / snap-count proxy       | Alternative data (credit card, satellite, ESG) |
| Glicko-2 time-varying ratings    | Time-varying factor loadings / α-decay model   |
| Rest days covariate              | Earnings seasonality / calendar effects        |
| Market spread comparison         | Fair value vs. market price dislocation screen |
| Mispricing confidence score      | Signal-to-noise ratio / IC weighting           |

Just as a quantitative equity model decomposes stock returns into a market beta,
sector beta, and idiosyncratic alpha — then screens for stocks priced away from
fundamental fair value — this model decomposes scoring into a team beta, lineup
exposure, and player alpha, then screens for games priced away from model-implied
distributions.

---

## Repository Structure

```
bayesian-player-impact-model/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   └── default.yaml              # All tunable parameters
├── data/
│   ├── raw/                      # Downloaded PBP, roster data
│   └── processed/                # Feature-engineered outputs, trace
├── src/
│   ├── data_ingestion/
│   │   ├── nfl_pbp.py            # nfl_data_py play-by-play loader
│   │   ├── nfl_roster.py         # Roster + participation data
│   │   └── market_data.py        # Real CSV or synthetic closing lines
│   ├── feature_engineering/
│   │   ├── player_features.py    # Per-player-game aggregates (EPA, yards, TDs)
│   │   ├── lineup_features.py    # Primary lineup construction + EPA rollup
│   │   └── fatigue_proxy.py      # Snap counts, rest days, late-season flag
│   ├── models/
│   │   ├── hierarchical_scoring.py  # PyMC 5 NegBin hierarchical model
│   │   ├── glicko2.py               # Full Glicko-2 (Glickman 2012)
│   │   └── model_diagnostics.py     # R-hat, ESS, PPC
│   ├── simulation/
│   │   └── game_simulator.py     # MC game simulation from posterior
│   ├── market_comparison/
│   │   ├── implied_distributions.py  # Spread → win probability conversions
│   │   └── mispricing_detector.py    # Edge computation + flagging
│   ├── visualization/
│   │   └── plots.py              # Five production-quality plot functions
│   └── utils/
│       └── data_utils.py         # Config, I/O, probability helpers
├── notebooks/
│   ├── 01_data_prep.ipynb        # End-to-end data pipeline
│   ├── 02_hierarchical_model.ipynb  # Model fit, diagnostics, effects
│   ├── 03_glicko_ratings.ipynb   # Glicko-2 team + player ratings
│   └── 04_market_comparison.ipynb  # Simulation + mispricing detection
└── tests/
    ├── test_hierarchical.py
    ├── test_glicko.py
    ├── test_simulator.py
    └── test_mispricing.py
```

---

## Quickstart

### Installation

```bash
git clone https://github.com/isaiah-choi/bayesian-player-impact-model.git
cd bayesian-player-impact-model
pip install -r requirements.txt
pip install -e .
```

### Ingest Data (free, public)

```bash
python -c "
from src.data_ingestion.nfl_pbp import load_pbp
load_pbp([2023]).to_parquet('data/raw/pbp_2023.parquet')
print('Done.')
"
```

### Run the Full Pipeline (Notebooks)

```bash
jupyter notebook notebooks/01_data_prep.ipynb
jupyter notebook notebooks/02_hierarchical_model.ipynb
jupyter notebook notebooks/03_glicko_ratings.ipynb
jupyter notebook notebooks/04_market_comparison.ipynb
```

### CLI Ingest

```bash
bpim-ingest --seasons 2022 2023 --out data/raw/pbp.parquet
```

### Run Tests

```bash
pytest tests/ -v
```

> **Note**: `test_hierarchical.py` samples a small PyMC model (200 draws × 2 chains)
> and takes ~2–5 min on a modern laptop.  All other tests run in < 10 seconds.

---

## Model Specification

### Hierarchical Scoring Model

Let $i$ index a (game, team) pair.  Each team in each game is one observation.

**Log-intensity**:

$$\log \mu_i = \underbrace{\alpha}_{\text{intercept}} + \underbrace{\theta^{\text{off}}_{\text{team}(i)}}_{\text{offense}} + \underbrace{\theta^{\text{def}}_{\text{opp}(i)}}_{\text{defense}} + \underbrace{\frac{1}{|L_i|}\sum_{j \in L_i} \gamma_j}_{\text{lineup}} + \beta_{\text{rest}} \tilde{r}_i + \beta_{\text{fatigue}} \tilde{f}_i + \beta_{\text{home}} \mathbf{1}[\text{home}]$$

**Priors (non-centred)**:

$$\mu_{\text{off}} \sim \mathcal{N}(0, 1), \quad \sigma_{\text{off}} \sim \text{HalfNormal}(0.5)$$

$$\theta^{\text{off}}_k = \mu_{\text{off}} + \sigma_{\text{off}} \cdot z^{\text{off}}_k, \quad z^{\text{off}}_k \sim \mathcal{N}(0,1)$$

$$\sigma_{\gamma} \sim \text{HalfNormal}(0.3), \quad \gamma_j = \sigma_{\gamma} \cdot z^{\gamma}_j, \quad z^{\gamma}_j \sim \mathcal{N}(0,1)$$

$$\alpha \sim \mathcal{N}(\log 22, 0.5^2), \quad \beta_{\cdot} \sim \mathcal{N}(0, 0.2^2)$$

**Likelihood**:

$$Y_i \sim \text{NegBin}(\mu_i, \alpha_{\text{nb}}), \quad \alpha_{\text{nb}} \sim \text{HalfNormal}(5)$$

The Negative Binomial accommodates the overdispersion typical of NFL scoring (variance
> mean due to blowouts, garbage time, and weather).

### Glicko-2 Update Algorithm

For a player (or team) with rating $\mu$, deviation $\phi$, and volatility $\sigma$
after facing $m$ opponents $(\mu_j, \phi_j)$ with scores $s_j \in [0,1]$:

$$g(\phi_j) = \frac{1}{\sqrt{1 + 3\phi_j^2/\pi^2}}$$

$$E(\mu, \mu_j, \phi_j) = \frac{1}{1 + \exp\!\left(-g(\phi_j)(\mu - \mu_j)\right)}$$

$$v = \left[\sum_j g(\phi_j)^2 E_j(1-E_j)\right]^{-1}$$

$$\Delta = v \sum_j g(\phi_j)(s_j - E_j)$$

$\sigma'$ is computed via the Illinois root-finding algorithm (Glickman, 2012).

$$\phi^* = \sqrt{\phi^2 + (\sigma')^2}, \quad \phi' = \frac{1}{\sqrt{1/(\phi^*)^2 + 1/v}}, \quad \mu' = \mu + (\phi')^2 \Delta / v$$

Win score: $s = \sigma\!\left(\frac{\Delta_{\text{score}}}{14}\right)$ where $\sigma$ is the sigmoid.

### Monte Carlo Simulation

For each simulated game:

1. Draw index $k \sim \text{Uniform}\{1, \ldots, S\}$ (posterior sample index).
2. Compute $\log \hat{\mu}^{\text{home}}_k$ and $\log \hat{\mu}^{\text{away}}_k$ using drawn parameters.
3. Sample $Y^{\text{home}} \sim \text{NegBin}(e^{\log \hat{\mu}^{\text{home}}_k}, \hat{\alpha}^k_{\text{nb}})$.

After $N$ simulations:

$$\hat{P}(\text{home wins}) = \frac{1}{N}\sum_k \mathbf{1}[Y^{\text{home}}_k > Y^{\text{away}}_k]$$

$$\hat{\mu}_{\text{spread}} = \frac{1}{N}\sum_k (Y^{\text{home}}_k - Y^{\text{away}}_k)$$

### Market Comparison

For each game:

$$\text{spread\_edge} = \hat{\mu}_{\text{spread}} - \text{market\_spread}$$

$$\text{prob\_edge} = \hat{P}(\text{home wins}) - \Phi\!\left(\frac{-\text{market\_spread}}{13.5}\right)$$

A game is **flagged** if:

$$|\text{spread\_edge}| > 1.5 \text{ pts} \quad \text{OR} \quad |\text{total\_edge}| > 2.0 \text{ pts} \quad \text{OR} \quad |\text{prob\_edge}| > 4\%$$

**Confidence** is inversely proportional to posterior spread std: $c = 1 - \text{MinMaxNorm}(\hat{\sigma}_{\text{spread}} + \hat{\sigma}_{\text{total}})$.

---

## Results

*(Populate after running the full pipeline.)*

### Posterior Team Effects

| Team | Off Effect (mean) | Off HDI 94% | Def Effect (mean) | Def HDI 94% |
|------|------------------|-------------|------------------|-------------|
| ...  | ...              | ...         | ...              | ...         |

### Glicko-2 Trajectories

Run notebook `03_glicko_ratings.ipynb` to generate rating trajectories for all teams.

### Mispricing Table

| Game | Home Team | Away Team | Spread Edge | Total Edge | Prob Edge | Confidence |
|------|-----------|-----------|-------------|------------|-----------|------------|
| ...  | ...       | ...       | ...         | ...        | ...       | ...        |

---

## Configuration

All key parameters live in `config/default.yaml`:

```yaml
seasons:
  train: [2021, 2022, 2023]
  eval:  [2024]

model:
  draws: 2000
  tune:  2000
  chains: 4
  target_accept: 0.95

glicko2:
  tau: 0.5

mispricing:
  threshold_spread: 1.5
  threshold_total: 2.0
  threshold_prob: 0.04
```

To use real closing-line data, set `data.market_lines_csv` to a path with columns:
`game_id, home_team, away_team, home_spread, total, home_moneyline, away_moneyline`.

---

## Data Sources

| Data          | Source                                  | Licence     |
|---------------|-----------------------------------------|-------------|
| Play-by-play  | [nfl_data_py](https://github.com/nflverse/nfl_data_py) (nflfastR backend) | MIT |
| Rosters       | nfl_data_py / nflverse                  | MIT         |
| Market lines  | Synthetic (default) or user-supplied CSV | —           |

All data is freely available.  No API keys are required.

---

## References

- Glickman, M. E. (2012). *Example of the Glicko-2 system.*
  [http://www.glicko.net/glicko/glicko2.pdf](http://www.glicko.net/glicko/glicko2.pdf)
- Burke, B. (2009). *Expected Points and Expected Points Added.*
  Advanced Football Analytics.
- Gelman, A., & Hill, J. (2006). *Data Analysis Using Regression and
  Multilevel/Hierarchical Models.* Cambridge University Press.
- Salvatier, J., Wiecki, T. V., & Fonnesbeck, C. (2016).
  *Probabilistic programming in Python using PyMC3.*
  PeerJ Computer Science, 2, e55.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
