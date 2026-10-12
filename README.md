# Commodity Graph Transformer: Crude → Refinery → Product Routing

A Graph Transformer that takes a crude cargo's **geographic origin, API gravity (grade) and sulphur content (sweetness)** and outputs:

| Output | Meaning |
|---|---|
| **Destination** | The refinery/demand hub with the highest *forward* netback after freight, opex, desulphurisation and sanctions |
| **Product** | The refined product to maximise at that hub (gasoline / jet / diesel mode) |
| **Crack spread** | The grade-specific refining margin ($/bbl) expected on arrival, with flat price hedged in Brent |

## Why a graph?
Physical oil is a network. Crude grades link to refinery hubs through shipping routes, hubs link to regional product markets through their yields, and product markets link to each other through arbitrage. A Graph Transformer passes price signals along these links. Grades are described by **assay + location, not an ID**, so the model can price grades it has never seen (tested on Guyana's Liza and Kazakhstan's CPC Blend, both held out of training).

## Architecture
- Heterogeneous daily graph: 16 to 18 crude nodes, 8 hub nodes, 40 product-market nodes, ~620 edges
- GPS-style layers: local `TransformerConv` (edge-aware attention) + global multi-head self-attention + FFN
- Link-level heads on crude→hub edges: margin correction (Huber), destination (softmax over feasible hubs), product (CE)
- ML learns the **forward correction to the desk's spot netback sheet**: margin = spot netback + predicted move in cracks during the voyage

## Data
- **Real:** Brent, WTI, RBOB, ULSD futures (`yfinance`)
- **Synthetic, calibrated:** regional product differentials (OU + seasonality), grade quality differentials, freight index, yields by API/S/complexity
- **Real regime:** the 2022 Russian crude discount and the EU embargo (5 Dec 2022) as infeasible links
- Falls back to a fully simulated market if `yfinance` is unavailable

## Evaluation (out-of-time: train ≤2023, validate 2024, test 2025+)
Benchmarks: spot netback sheet, historical-route rule, gradient-boosted trees.
Metrics: destination accuracy/top-2, product accuracy, crack MAE, **margin capture vs perfect foresight**, and a weekly cargo P&L backtest.

## Run
Open `Crude_Graph_Transformer.ipynb` in Google Colab → Runtime → Run all (CPU is fine, ~5 min).

## Limitations
Synthetic regional differentials and freight; great-circle sea distances; linear yields; no refinery capacity constraints. See the notebook's final section for extensions (LP allocation, quantile heads, diversion optionality).
