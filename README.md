# Crack Spread Trading using Graph Transformers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaniyalK03/Commodity-Graph-Transformer-Project/blob/main/Crude_Oil_Graph_Transformer.ipynb)

A Graph Transformer that routes crude cargoes: given a grade's **load port, API gravity and sulphur content**, it forecasts the **refining margin (crack spread) at each refinery hub on arrival**, picks the **destination**, and picks the **product to maximise** (gasoline, jet or diesel). It is benchmarked out-of-sample against the desk's **spot netback sheet** and a **gradient-boosted** model, on grades it has seen and on grades it has never seen.

---

## 1. Problem

Traders must decide where to refine a crude grade and into which products. The margin on that decision is exposed to:

- **price moves during the voyage** (15–45 days between loading and arrival),
- **freight costs**, and
- **refining economics**: yields, complexity, desulphurisation.

Desks typically use a **spot netback sheet**: each hub's margin at *today's* prices. This project asks whether a Graph Transformer can forecast margins on arrival at least as well as the spot sheet and better than traditional ML, including for **new grades with no trading history**.

## 2. Margin model

Flat price is **hedged with Brent futures at loading**, so a cargo's P&L is crack and differential exposure only:

$$\text{Margin}_{g,h,t} = \sum_p y_p(\text{API}_g, S_g, \text{NCI}_h)\,\big(P_{p,h,t+\tau} - \text{Brent}_{t+\tau}\big) \;-\; \big(P^{crude}_{g,t} - \text{Brent}_t\big) \;-\; \big(\text{Refinery loss} + \text{Freight} + \text{Opex} + \text{Desulph}\big)$$

| Term | Meaning |
|---|---|
| Σ yield × crack on arrival | Every barrel yields all products; yields depend on the grade's API and sulphur and the hub's Nelson Complexity (NCI) |
| Grade differential | What the grade cost relative to Brent on the loading day |
| Other losses | Refinery fuel & loss (~4%), freight, opex, desulphurisation |
| *t*, τ | Loading day; voyage length in days |

- **Destination** = the hub with the highest margin on arrival.
- **Product** = the product with the highest crack on arrival at that hub.
- **Spot netback sheet** = the same formula at today's prices (τ = 0).

Sanctioned routes (Urals and ESPO into Western hubs after the 5 Dec 2022 EU embargo) are infeasible.

## 3. Graph structure

One graph per loading day.

| Nodes | Count |
|---|---|
| Crude grades | 16 (training) + 2 held out |
| Refinery hubs: USGC, NWE, MED, West India, Singapore, East China, Japan/Korea, USWC | 8 |
| Product markets (5 products × 8 hubs) | 40 |
| **Total** | **64** |

| Edges | Features | Count |
|---|---|---|
| Crude ⇄ hub (shipping route) | spot netback, freight, distance, voyage days, sanctions flag | 2 × 128 |
| Hub ⇄ product market (refinery output) | edge-type label | 2 × 40 |
| Product market ⇄ same product at another hub (arbitrage) | inter-hub distance | 280 |
| **Total** | | **616** |

Each node is a token: crude (assay, location, differential), hub (complexity, opex, season, Brent volatility, freight), and product market (crack level and momentum, plus the **regional basis**: price vs the product's global benchmark and its deviation from its 60-day and 1-year means). Features are standardised with training-period statistics only.

## 4. Architecture

A **GPS-style Graph Transformer** (Rampášek et al., 2022), written in a functional style (`nn.ModuleDict` + plain functions, no custom classes):

1. **Encoder:** one small network per node type maps each token to a 32-dimensional embedding.
2. **2 × GPS layers**, each made of three blocks:
   - **Local attention** (`TransformerConv`): attention over graph neighbours, with edge features (freight, sanctions…) in the keys and values;
   - **Global attention**: every node attends to every node in the day's graph;
   - **Feed-forward network**: per-token processing.

   Each block has a residual connection and LayerNorm.
3. **Edge head:** for each crude→hub route, [crude token, hub token, edge features, spot sheet's product pick] → **margin correction** and **product logits**.

**Key design choices**

| Choice | Why |
|---|---|
| **Relative target:** the model learns each hub's correction to the spot netback *relative to the grade's other hubs* | The common market move during a voyage is unforecastable and identical for every hub, so it can't change the routing decision. Removing it focuses learning on *which hub wins*. |
| **Regional basis features** | The benchmark part of a crack behaves like a random walk; the regional basis mean-reverts, so it is the forecastable part. |
| **Calibration (α, β)**, chosen on validation | Forecast = spot + **α** × correction; product = model scores + **β** × the spot sheet's pick. The Graph Transformer keeps **α = 0.8** of its correction (gradient boosting: 0.5), with a mild pull towards the spot sheet's product (β = 0.5). |
| **3-seed ensemble, grade dropout** (random 12 of 16 grades per training graph) | Reduces noise; trains the model to handle unfamiliar sets of grades |
| **Purge gap** of 33 trading days (the longest voyage) between periods | Labels look ahead by the voyage length, so the gap prevents look-ahead leakage |

## 5. Data

| Real market data (`yfinance`) | Synthetic, calibrated to realistic levels |
|---|---|
| Brent, WTI, RBOB gasoline, ULSD diesel futures (historical daily) | Dubai (Brent − simulated Brent–Dubai spread) |
| | Naphtha, jet, fuel oil benchmarks |
| | Regional product differentials: mean + hub shock + product-hub noise (mean-reverting Ornstein–Uhlenbeck processes) |
| | Grade quality differentials (API, sulphur), freight index, refinery yields and costs |
| | 2022 Russian crude discount and EU embargo |

If `yfinance` is unavailable, the notebook falls back to a fully simulated market.

## 6. Training and evaluation

| Period | Dates |
|---|---|
| Training | Mar 2018 – Nov 2023 |
| Validation | Jan 2024 – Nov 2024 |
| Test (out-of-sample) | Jan 2025 – Oct 2026 |

1. **Round 1:** train on the training period, early-stop on validation margin loss, then calibrate α and β on validation.
2. **Round 2 (final model):** retrain from scratch on training + validation with all settings frozen, then evaluate **once** on the test period.
3. **Unseen grades:** Liza (Guyana) and CPC Blend (Kazakhstan) are never in training. The model sees only their assay and location.

Gradient boosting gets identical features, target, calibration and retraining, so the comparison is fair.

## 7. Results (final models, test period 2025–26)

| Grades | Model | Destination accuracy | Balanced product accuracy | Crack MAE ($/bbl) | Regret ($/bbl) | Realised ($/bbl) |
|---|---|---|---|---|---|---|
| **Seen** | Spot netback sheet | 53.1% | 52.6% | 3.01 | **1.40** | **21.31** |
| | Gradient boosting | 52.5% | 41.3% | 2.93 | 1.48 | 21.23 |
| | **Graph Transformer** | 52.5% | **57.4%** | **2.88** | 1.45 | 21.26 |
| **Unseen** | Spot netback sheet | 38.8% | **41.5%** | 3.38 | 2.09 | 18.38 |
| | Gradient boosting | 38.0% | 39.0% | 3.35 | 2.14 | 18.33 |
| | **Graph Transformer** | 37.6% | 40.6% | **3.26** | **2.08** | **18.39** |

- **Realised:** margin actually earned at the chosen hub.
- **Regret:** perfect-foresight margin − realised. It isolates decision quality from the market's crack level.
- **Crack MAE:** error of the forecast margin at the chosen hub.
- **Balanced product accuracy:** average per-class accuracy, so the less common gasoline class counts.

**Significance** (Graph Transformer uplift in realised $/bbl; block bootstrap, 20-day blocks, 5,000 resamples):

| Grades | vs | Uplift | 95% interval | P(uplift > 0) |
|---|---|---|---|---|
| Seen | Spot netback sheet | −0.05 | [−0.20, +0.05] | 0.14 |
| Seen | Gradient boosting | +0.03 | [−0.02, +0.08] | 0.81 |
| Unseen | Spot netback sheet | +0.01 | [−0.14, +0.09] | 0.36 |
| Unseen | Gradient boosting | +0.06 | [−0.07, +0.14] | 0.70 |

## 8. Key findings

1. **Routing matches the desk's spot netback sheet.** All strategies capture about 94% of the perfect-foresight margin; the differences are not statistically significant.
2. **Ahead of gradient boosting** on regret, realised margin, crack MAE and product accuracy, for seen and unseen grades. The uplift is consistent in direction but not yet statistically significant.
3. **Most accurate crack-spread forecasts:** about 4% lower error than the spot sheet, for seen and unseen grades.
4. **Best product selection** for seen grades: 57.4% vs 52.6% balanced accuracy.
5. **Generalises to unseen grades** from assay and location alone. Attention concentrates on the economically relevant hubs for each grade (e.g. Americas grades → USGC/USWC, Middle East grades → West India).

Exact-hub accuracy is about 53% for every strategy because competing hubs are often within cents of each other and voyage price moves reorder them. The misses are near-misses.

## 9. Use on a desk

- **Pricing new grades:** a first view of where a grade clears, and its expected crack, from its assay and load port alone.
- **Margin estimates:** more accurate crack forecasts for pricing and hedging.
- **Product guidance:** better at calling the margin-driving product.

## 10. Limitations

- Regional product prices, freight, grade differentials and yields are synthetic. Only Brent, WTI, RBOB and ULSD are real market data.
- No refinery capacity limits: every cargo can go to its best hub, so popular hubs are over-used.
- Futures are used as physical price references (no Dated Brent or Platts assessments, no pricing windows); front-month roll jumps are not adjusted.
- Sea distance = great-circle distance × 1.35 (no Suez/Panama/Cape routing); WCS is priced as if loading at the US Gulf.
- One test period; uplifts are not yet statistically significant.

## 11. Next steps

- **Refinery capacity limits:** allocate all cargoes jointly across limited hub intake (predict-then-optimise), using the model's full hub ranking.
- **Mid-voyage rerouting:** value the option to divert a cargo as prices move.
- **Real data:** regional price assessments, real freight, futures-curve spreads (M1–M2).
- **Crude-dependent product choice:** factor each grade's yields into the product decision.
- **Walk-forward evaluation** across several test years.

## 12. Run it

Open the notebook in Google Colab (badge above) → *Runtime → Run all*. It runs on CPU in about 15 minutes, and a GPU speeds up training. Dependencies: `torch` (preinstalled in Colab), `torch_geometric`, `yfinance`, `scikit-learn`, `pandas`, `matplotlib`.

## References

1. Rampášek et al. (2022), *Recipe for a General, Powerful, Scalable Graph Transformer*, arXiv:2205.12454
2. PyTorch Geometric documentation: Graph Transformer / `TransformerConv`
3. suenot, *graph-transformer-trading* (GitHub)
4. *LLM-Augmented Enhanced Graph Transformer for Stock Movement Prediction*, IEEE
5. *GrifFinNet: A Graph-Relation Integrated Transformer for Financial Predictions*, arXiv:2510.10387
