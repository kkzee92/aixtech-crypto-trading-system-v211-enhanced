# Trading Strategies - v211 Enhanced

## Overview
Multi-factor adaptive strategies tailored per asset class. Combines trend, momentum, volatility, volume, and regime information into a scored signal (buy/sell/hold).

## Key Indicators (implemented)
- RSI, MACD histogram, Bollinger %B, Stochastic, ATR, ADX, MFI proxy, OBV proxy, Heikin-Ashi direction proxy
- Stochastic RSI, Ultimate Oscillator, Supertrend proxy, Hull MA, TEMA (from prior)
- Ichimoku cloud proxy, Parabolic SAR proxy, TSI proxy
- Keltner Channel proxy, Williams %R, Commodity Channel Index (CCI) proxy
- CMF proxy, Force Index proxy, ROC proxy, Volume Profile POC proxy
- Aroon oscillator proxy, Vortex indicator proxy, Ease of Movement (EOM) proxy
- CMO proxy, RVI proxy, A/D line proxy
- VWAP proxy, Chaikin Oscillator proxy, Know Sure Thing (KST) proxy
- Coppock Curve proxy, Balance of Power (BOP) proxy, Elder Impulse System proxy (from v210)
- **New in v211:** Mass Index proxy, Detrended Price Oscillator (DPO) proxy
- Multi-horizon trend (5/10/20/50/100/200) with SMA/EMA + adaptive weighting per regime/asset class + volume influence + price-volume confluence
- Regime classification (trending / volatile_trending / high_vol / ranging)
- Anomaly detection with z-score, mass, extremes across indicators including new ones

## Asset-Class Specific Weighting
Refined weights emphasizing:
- Higher trend + Supertrend/Donchian/HA/POC/Aroon/Vortex/RVI/VWAP/KST/Coppock/Elder/Mass/DPO for major/perp/layer
- Higher momentum + Stochastic / Williams / MFI / Force / ROC / EOM / CMO / A/D / Chaikin / BOP for high_vol/meme/ai
- Higher mean-reversion + volume/CMF/A/D for stable
- Elevated volume factor across classes
- Dedicated weights for AI and modular asset classes

## Scoring & Signals
Composite tanh-normalized score with adaptive thresholds and anomaly dampening (now including Mass Index/DPO extremes).

All signals informational only. Paper-trading focused. No execution.
