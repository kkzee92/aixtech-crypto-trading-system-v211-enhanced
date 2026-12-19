# AIxTech Crypto Trading System v211-Enhanced

> Enhanced paper-only automated cryptocurrency trading information system with advanced multi-factor adaptive strategies per asset class, refined indicators (Mass Index proxy, Detrended Price Oscillator (DPO) proxy, enhanced multi-horizon adaptive weighting with volume-price confluence), advanced anomaly detection, and strengthened zero-trust cyber/data security architecture. Research and educational purposes only. Builds on v210 and prior + modular patterns from zeekiankok92.

**Disclaimer:** No live order execution, no withdrawal permissions, no financial advice. Cryptocurrency trading involves substantial risk of loss. This is a paper-only information and signal system.

## Overview
Further enhancements over v210:

- Added Mass Index proxy for range expansion/contraction signals
- Added Detrended Price Oscillator (DPO) proxy for cycle identification
- Refined multi-horizon trend confluence with further adaptive weighting, volume influence, and price-volume divergence checks
- Improved anomaly detection incorporating new indicators (Mass Index extremes, DPO extremes)
- Strengthened zero-trust security: expanded secret redaction (Sui, Movement, newer AI-agent and modular patterns), tighter OHLC volume entropy and continuity checks, refined AuditLog key rotation and integrity
- Synthetic data mode by default for CI and safe development; maintained AI/modular/RWA asset class scales
- Modular structure for extensibility, inspired by zeekiankok92 AI harness patterns

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m crypto_trading demo
PYTHONPATH=src python -m crypto_trading demo --asset-class defi
PYTHONPATH=src python -m crypto_trading demo --asset-class perp
PYTHONPATH=src python -m crypto_trading demo --asset-class layer2
PYTHONPATH=src python -m crypto_trading demo --asset-class meme
PYTHONPATH=src python -m crypto_trading demo --asset-class high_vol
PYTHONPATH=src python -m crypto_trading demo --asset-class ai
```

## Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Strategies
See [docs/trading-strategies.md](docs/trading-strategies.md).

## Security
See [SECURITY.md](SECURITY.md).

## Licence
MIT
