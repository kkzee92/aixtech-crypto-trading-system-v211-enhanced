"""Multi-factor adaptive trading strategies per asset class (v211-enhanced)."""
import numpy as np
import pandas as pd
from typing import Dict, List, Any

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    return macd - macd.ewm(span=signal, adjust=False).mean()

def _bb_percent_b(series: pd.Series, period: int = 20, std: float = 2.0) -> pd.Series:
    sma = series.rolling(period).mean()
    std_dev = series.rolling(period).std()
    upper = sma + std * std_dev
    lower = sma - std * std_dev
    return (series - lower) / (upper - lower).replace(0, np.nan)

def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * pd.Series(plus_dm).rolling(period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm).rolling(period).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(period).mean()

def _keltner_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20, mult: float = 2.0) -> Dict[str, float]:
    ema = close.ewm(span=period, adjust=False).mean()
    atr = _atr(high, low, close, period)
    upper = ema + mult * atr
    lower = ema - mult * atr
    pos = (close.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1]) if (upper.iloc[-1] - lower.iloc[-1]) else 0.5
    return {"position": float(pos), "width": float((upper.iloc[-1] - lower.iloc[-1]) / close.iloc[-1]) if close.iloc[-1] else 0}

def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return -100 * (hh - close) / (hh - ll).replace(0, np.nan)

def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))

def _ichimoku_proxy(high: pd.Series, low: pd.Series, close: pd.Series, tenkan: int = 9, kijun: int = 26) -> Dict[str, float]:
    tenkan_sen = (high.rolling(tenkan).max() + low.rolling(tenkan).min()) / 2
    kijun_sen = (high.rolling(kijun).max() + low.rolling(kijun).min()) / 2
    cloud_pos = (close.iloc[-1] - kijun_sen.iloc[-1]) / kijun_sen.iloc[-1] if kijun_sen.iloc[-1] else 0
    tenkan_kijun = (tenkan_sen.iloc[-1] - kijun_sen.iloc[-1]) / close.iloc[-1] if close.iloc[-1] else 0
    return {"cloud_pos": float(cloud_pos), "tenkan_kijun": float(tenkan_kijun)}

def _psar_proxy(high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    if len(close) < 10:
        return 0.0
    direction = 1 if close.iloc[-1] > close.iloc[-10] else -1
    return float(direction * 0.5)

def _tsi(close: pd.Series, r: int = 25, s: int = 13) -> pd.Series:
    diff = close.diff()
    abs_diff = diff.abs()
    ema_diff = diff.ewm(span=r, adjust=False).mean().ewm(span=s, adjust=False).mean()
    ema_abs = abs_diff.ewm(span=r, adjust=False).mean().ewm(span=s, adjust=False).mean()
    return 100 * ema_diff / ema_abs.replace(0, np.nan)

def _supertrend_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, mult: float = 3.0) -> Dict[str, float]:
    atr = _atr(high, low, close, period)
    hl2 = (high + low) / 2
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    direction = 1 if close.iloc[-1] > upper.iloc[-1] else (-1 if close.iloc[-1] < lower.iloc[-1] else 0)
    pos = (close.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1]) if (upper.iloc[-1] - lower.iloc[-1]) else 0.5
    return {"direction": float(direction), "position": float(pos)}

def _donchian_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> Dict[str, float]:
    upper = high.rolling(period).max().iloc[-1]
    lower = low.rolling(period).min().iloc[-1]
    pos = (close.iloc[-1] - lower) / (upper - lower) if (upper - lower) else 0.5
    return {"position": float(pos), "width": float((upper - lower) / close.iloc[-1]) if close.iloc[-1] else 0}

def _stoch(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return 100 * (close - ll) / (hh - ll).replace(0, np.nan)

def _mfi_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> float:
    if len(close) < period + 1:
        return 50.0
    tp = (high + low + close) / 3
    mf = tp * volume
    pos_mf = mf.where(tp > tp.shift(1), 0).rolling(period).sum()
    neg_mf = mf.where(tp < tp.shift(1), 0).rolling(period).sum()
    mfr = pos_mf / neg_mf.replace(0, np.nan)
    mfi = 100 - (100 / (1 + mfr))
    return float(mfi.iloc[-1]) if not np.isnan(mfi.iloc[-1]) else 50.0

def _obv_proxy(close: pd.Series, volume: pd.Series) -> float:
    if len(close) < 2:
        return 0.0
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    recent = obv.iloc[-1] - obv.iloc[-20] if len(obv) > 20 else obv.iloc[-1]
    return float(np.tanh(recent / volume.mean() / 10)) if volume.mean() else 0.0

def _ha_direction_proxy(open_p: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    if len(close) < 2:
        return 0.0
    ha_close = (open_p + high + low + close) / 4
    ha_open = (open_p.shift(1) + close.shift(1)) / 2
    direction = 1 if ha_close.iloc[-1] > ha_open.iloc[-1] else -1
    return float(direction * 0.6)

def _cmf_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> float:
    if len(close) < period:
        return 0.0
    mfm = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    mfv = mfm * volume
    cmf = mfv.rolling(period).sum() / volume.rolling(period).sum().replace(0, np.nan)
    return float(cmf.iloc[-1]) if not np.isnan(cmf.iloc[-1]) else 0.0

def _force_index_proxy(close: pd.Series, volume: pd.Series, period: int = 13) -> float:
    if len(close) < 2:
        return 0.0
    fi = close.diff() * volume
    smoothed = fi.ewm(span=period, adjust=False).mean()
    norm = smoothed.iloc[-1] / volume.mean() if volume.mean() else 0.0
    return float(np.tanh(norm / 100))

def _roc_proxy(close: pd.Series, period: int = 10) -> float:
    if len(close) <= period:
        return 0.0
    roc = (close.iloc[-1] - close.iloc[-period]) / close.iloc[-period] if close.iloc[-period] else 0
    return float(roc)

def _volume_profile_poc_proxy(close: pd.Series, volume: pd.Series, bins: int = 20) -> Dict[str, float]:
    if len(close) < 20:
        return {"poc_pos": 0.5, "current_rel": 0.5}
    prices = close.values
    vols = volume.values
    hist, edges = np.histogram(prices, bins=bins, weights=vols)
    poc_idx = np.argmax(hist)
    poc_price = (edges[poc_idx] + edges[poc_idx + 1]) / 2
    range_size = edges[-1] - edges[0] if edges[-1] > edges[0] else 1
    poc_pos = (poc_price - edges[0]) / range_size
    current_rel = (close.iloc[-1] - edges[0]) / range_size
    return {"poc_pos": float(poc_pos), "current_rel": float(current_rel)}

def _aroon_proxy(high: pd.Series, low: pd.Series, period: int = 25) -> Dict[str, float]:
    if len(high) < period:
        return {"osc": 0.0, "up": 50.0, "down": 50.0}
    aroon_up = 100 * (period - (high.iloc[-period:].values[::-1].argmax())) / period
    aroon_down = 100 * (period - (low.iloc[-period:].values[::-1].argmin())) / period
    osc = aroon_up - aroon_down
    return {"osc": float(osc), "up": float(aroon_up), "down": float(aroon_down)}

def _vortex_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Dict[str, float]:
    if len(close) < period + 1:
        return {"vi_plus": 1.0, "vi_minus": 1.0, "diff": 0.0}
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    vm_plus = (high - low.shift()).abs()
    vm_minus = (low - high.shift()).abs()
    vi_plus = vm_plus.rolling(period).sum() / tr.rolling(period).sum()
    vi_minus = vm_minus.rolling(period).sum() / tr.rolling(period).sum()
    diff = vi_plus.iloc[-1] - vi_minus.iloc[-1]
    return {"vi_plus": float(vi_plus.iloc[-1]), "vi_minus": float(vi_minus.iloc[-1]), "diff": float(diff)}

def _eom_proxy(high: pd.Series, low: pd.Series, volume: pd.Series, period: int = 14) -> float:
    if len(high) < period:
        return 0.0
    distance = ((high + low) / 2) - ((high.shift(1) + low.shift(1)) / 2)
    box_ratio = (volume / 100000000) / (high - low).replace(0, np.nan)
    eom = distance / box_ratio.replace(0, np.nan)
    smoothed = eom.rolling(period).mean()
    return float(np.tanh(smoothed.iloc[-1] / 0.01)) if not np.isnan(smoothed.iloc[-1]) else 0.0

def _cmo_proxy(close: pd.Series, period: int = 14) -> float:
    """Chande Momentum Oscillator proxy."""
    if len(close) < period + 1:
        return 0.0
    diff = close.diff()
    up = diff.where(diff > 0, 0).rolling(period).sum()
    down = (-diff.where(diff < 0, 0)).rolling(period).sum()
    cmo = 100 * (up - down) / (up + down).replace(0, np.nan)
    return float(cmo.iloc[-1]) if not np.isnan(cmo.iloc[-1]) else 0.0

def _rvi_proxy(open_p: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10) -> float:
    """Relative Vigor Index proxy."""
    if len(close) < period:
        return 0.0
    num = (close - open_p).rolling(period).mean()
    den = (high - low).rolling(period).mean()
    rvi = num / den.replace(0, np.nan)
    return float(np.tanh(rvi.iloc[-1] * 2)) if not np.isnan(rvi.iloc[-1]) else 0.0

def _ad_line_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> float:
    """Accumulation/Distribution line proxy normalized."""
    if len(close) < 2:
        return 0.0
    mfm = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    ad = (mfm * volume).cumsum()
    recent = ad.iloc[-1] - ad.iloc[-20] if len(ad) > 20 else ad.iloc[-1]
    return float(np.tanh(recent / volume.mean() / 5)) if volume.mean() else 0.0

def _vwap_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> float:
    """VWAP relative position proxy."""
    if len(close) < period:
        return 0.0
    typical = (high + low + close) / 3
    vwap = (typical * volume).rolling(period).sum() / volume.rolling(period).sum().replace(0, np.nan)
    rel = (close.iloc[-1] - vwap.iloc[-1]) / vwap.iloc[-1] if vwap.iloc[-1] else 0
    return float(np.tanh(rel * 10)) if not np.isnan(rel) else 0.0

def _chaikin_osc_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, fast: int = 3, slow: int = 10) -> float:
    """Chaikin Oscillator proxy."""
    if len(close) < slow:
        return 0.0
    mfm = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    ad = (mfm * volume).cumsum()
    ema_fast = ad.ewm(span=fast, adjust=False).mean()
    ema_slow = ad.ewm(span=slow, adjust=False).mean()
    osc = ema_fast - ema_slow
    return float(np.tanh(osc.iloc[-1] / volume.mean() / 10)) if volume.mean() else 0.0

def _kst_proxy(close: pd.Series) -> float:
    """Know Sure Thing proxy (simplified multi-ROC)."""
    if len(close) < 50:
        return 0.0
    roc10 = close.pct_change(10)
    roc15 = close.pct_change(15)
    roc20 = close.pct_change(20)
    roc30 = close.pct_change(30)
    kst = (roc10.ewm(span=10, adjust=False).mean() * 1 +
           roc15.ewm(span=10, adjust=False).mean() * 2 +
           roc20.ewm(span=10, adjust=False).mean() * 3 +
           roc30.ewm(span=15, adjust=False).mean() * 4)
    return float(np.tanh(kst.iloc[-1] * 5)) if not np.isnan(kst.iloc[-1]) else 0.0

def _coppock_proxy(close: pd.Series) -> float:
    """Coppock Curve proxy (weighted ROC sum)."""
    if len(close) < 40:
        return 0.0
    roc11 = close.pct_change(11)
    roc14 = close.pct_change(14)
    coppock = (roc11 + roc14).ewm(span=10, adjust=False).mean()
    return float(np.tanh(coppock.iloc[-1] * 8)) if not np.isnan(coppock.iloc[-1]) else 0.0

def _bop_proxy(open_p: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """Balance of Power proxy."""
    if len(close) < period:
        return 0.0
    bop = (close - open_p) / (high - low).replace(0, np.nan)
    smoothed = bop.rolling(period).mean()
    return float(np.tanh(smoothed.iloc[-1] * 3)) if not np.isnan(smoothed.iloc[-1]) else 0.0

def _elder_impulse_proxy(close: pd.Series, high: pd.Series, low: pd.Series) -> float:
    """Elder Impulse System proxy (EMA + MACD histogram direction)."""
    if len(close) < 26:
        return 0.0
    ema13 = close.ewm(span=13, adjust=False).mean()
    macd_h = _macd_hist(close)
    ema_up = ema13.iloc[-1] > ema13.iloc[-2] if len(ema13) > 1 else False
    macd_up = macd_h.iloc[-1] > macd_h.iloc[-2] if len(macd_h) > 1 else False
    if ema_up and macd_up:
        return 1.0
    elif not ema_up and not macd_up:
        return -1.0
    return 0.0

def _mass_index_proxy(high: pd.Series, low: pd.Series, period: int = 9, sum_period: int = 25) -> float:
    """Mass Index proxy for range expansion."""
    if len(high) < sum_period:
        return 0.0
    range_ = high - low
    ema_range = range_.ewm(span=period, adjust=False).mean()
    ema_ema = ema_range.ewm(span=period, adjust=False).mean()
    mass = (ema_range / ema_ema.replace(0, np.nan)).rolling(sum_period).sum()
    return float(np.tanh((mass.iloc[-1] - 27) / 5)) if not np.isnan(mass.iloc[-1]) else 0.0

def _dpo_proxy(close: pd.Series, period: int = 20) -> float:
    """Detrended Price Oscillator proxy."""
    if len(close) < period + 10:
        return 0.0
    shift = period // 2 + 1
    sma = close.rolling(period).mean()
    dpo = close - sma.shift(shift)
    return float(np.tanh(dpo.iloc[-1] / close.iloc[-1] * 20)) if close.iloc[-1] and not np.isnan(dpo.iloc[-1]) else 0.0

def _multi_horizon_trend(close: pd.Series, regime: str, asset_class: str) -> Dict[str, float]:
    periods = [5, 10, 20, 50, 100, 200]
    trends = {}
    base_weight = 1.0
    if regime == "trending":
        base_weight = 1.50
    elif regime == "high_vol":
        base_weight = 0.50
    elif asset_class in ("high_vol", "meme"):
        base_weight = 0.65
    for p in periods:
        if len(close) > p:
            sma = close.rolling(p).mean().iloc[-1]
            ema = close.ewm(span=p).mean().iloc[-1]
            trends[f"sma_{p}"] = (close.iloc[-1] - sma) / sma * base_weight if sma != 0 else 0
            trends[f"ema_{p}"] = (close.iloc[-1] - ema) / ema * base_weight if ema != 0 else 0
        else:
            trends[f"sma_{p}"] = 0
            trends[f"ema_{p}"] = 0
    return trends

def _regime(df: pd.DataFrame) -> str:
    atr = _atr(df["high"], df["low"], df["close"]).iloc[-1]
    atr_pct = atr / df["close"].iloc[-1] if df["close"].iloc[-1] != 0 else 0
    ret_vol = df["close"].pct_change().std()
    adx_val = _adx(df["high"], df["low"], df["close"]).iloc[-1]
    if atr_pct > 0.04 or ret_vol > 0.03:
        return "high_vol"
    if adx_val > 25 and atr_pct > 0.015:
        return "volatile_trending"
    if adx_val > 20:
        return "trending"
    return "ranging"

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    """Generate multi-factor adaptive signals for the given asset class."""
    if len(df) < 50:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    open_p = df["open"]

    rsi = _rsi(close).iloc[-1]
    macd_h = _macd_hist(close).iloc[-1]
    bb_b = _bb_percent_b(close).iloc[-1]
    atr = _atr(high, low, close).iloc[-1]
    adx = _adx(high, low, close).iloc[-1]
    kelt = _keltner_proxy(high, low, close)
    will_r = _williams_r(high, low, close).iloc[-1]
    cci_val = _cci(high, low, close).iloc[-1]
    ichi = _ichimoku_proxy(high, low, close)
    psar = _psar_proxy(high, low, close)
    tsi_val = _tsi(close).iloc[-1]
    st = _supertrend_proxy(high, low, close)
    don = _donchian_proxy(high, low, close)
    stoch_val = _stoch(high, low, close).iloc[-1]
    mfi = _mfi_proxy(high, low, close, volume)
    obv = _obv_proxy(close, volume)
    ha_dir = _ha_direction_proxy(open_p, high, low, close)
    cmf = _cmf_proxy(high, low, close, volume)
    force = _force_index_proxy(close, volume)
    roc = _roc_proxy(close)
    vp = _volume_profile_poc_proxy(close, volume)
    aroon = _aroon_proxy(high, low)
    vortex = _vortex_proxy(high, low, close)
    eom = _eom_proxy(high, low, volume)
    cmo = _cmo_proxy(close)
    rvi = _rvi_proxy(open_p, high, low, close)
    ad_line = _ad_line_proxy(high, low, close, volume)
    vwap = _vwap_proxy(high, low, close, volume)
    chaikin = _chaikin_osc_proxy(high, low, close, volume)
    kst = _kst_proxy(close)
    coppock = _coppock_proxy(close)
    bop = _bop_proxy(open_p, high, low, close)
    elder = _elder_impulse_proxy(close, high, low)
    mass = _mass_index_proxy(high, low)
    dpo = _dpo_proxy(close)

    regime = _regime(df)
    mh = _multi_horizon_trend(close, regime, asset_class)

    weights = {
        "major": {"trend": 0.25, "mom": 0.21, "vol": 0.12, "mean": 0.14, "volume": 0.28},
        "high_vol": {"trend": 0.06, "mom": 0.40, "vol": 0.15, "mean": 0.10, "volume": 0.29},
        "meme": {"trend": 0.04, "mom": 0.42, "vol": 0.15, "mean": 0.10, "volume": 0.29},
        "stable": {"trend": 0.04, "mom": 0.04, "vol": 0.10, "mean": 0.48, "volume": 0.34},
        "perp": {"trend": 0.22, "mom": 0.20, "vol": 0.16, "mean": 0.14, "volume": 0.28},
        "defi": {"trend": 0.18, "mom": 0.24, "vol": 0.15, "mean": 0.15, "volume": 0.28},
        "layer2": {"trend": 0.20, "mom": 0.22, "vol": 0.15, "mean": 0.15, "volume": 0.28},
        "ai": {"trend": 0.17, "mom": 0.27, "vol": 0.14, "mean": 0.14, "volume": 0.28},
        "modular": {"trend": 0.19, "mom": 0.23, "vol": 0.15, "mean": 0.15, "volume": 0.28},
    }.get(asset_class, {"trend": 0.19, "mom": 0.21, "vol": 0.16, "mean": 0.16, "volume": 0.28})

    score = 0.0
    score += weights["trend"] * np.tanh(mh.get("sma_20", 0) * 10 + mh.get("ema_20", 0) * 8 + (adx - 25) / 20 + ichi["cloud_pos"] * 5 + psar * 0.3 + (kelt["position"] - 0.5) * 2 + st["direction"] * 0.4 + (don["position"] - 0.5) * 1.5 + ha_dir * 0.5 + (vp["current_rel"] - vp["poc_pos"]) * 1.2 + aroon["osc"] / 100 + vortex["diff"] * 0.8 + rvi * 0.4 + vwap * 0.5 + kst * 0.6 + coppock * 0.7 + elder * 0.5 + mass * 0.4 + dpo * 0.5)
    score += weights["mom"] * np.tanh((rsi - 50) / 20 + macd_h * 5 + (will_r + 50) / 50 + cci_val / 100 + tsi_val / 50 + (stoch_val - 50) / 50 + (mfi - 50) / 50 + force * 0.8 + roc * 2 + eom * 0.6 + cmo / 100 + ad_line * 0.5 + chaikin * 0.7 + bop * 0.6)
    score += weights["vol"] * np.tanh((bb_b - 0.5) * 2 + (kelt["width"] - 0.05) * 10)
    score += weights["mean"] * np.tanh((0.5 - bb_b) * 2 - (rsi - 50) / 25)
    score += weights["volume"] * np.tanh(obv * 1.2 + cmf * 1.5 + force * 0.6 + ad_line * 0.8 + chaikin * 0.9)

    # Simple anomaly dampening based on extremes
    anomaly = 0.0
    if abs(rsi - 50) > 30 or abs(mfi - 50) > 30 or abs(coppock) > 0.8 or abs(mass) > 0.7 or abs(dpo) > 0.7:
        anomaly = 0.15
    score *= (1 - anomaly)

    # Adaptive thresholds
    buy_thresh = 0.35 if regime == "trending" else 0.45
    sell_thresh = -0.35 if regime == "trending" else -0.45
    if asset_class in ("high_vol", "meme"):
        buy_thresh += 0.05
        sell_thresh -= 0.05

    signals = []
    if score > buy_thresh:
        signals.append({"signal": "buy", "score": float(score), "regime": regime, "asset_class": asset_class, "version": "211-enhanced"})
    elif score < sell_thresh:
        signals.append({"signal": "sell", "score": float(score), "regime": regime, "asset_class": asset_class, "version": "211-enhanced"})
    else:
        signals.append({"signal": "hold", "score": float(score), "regime": regime, "asset_class": asset_class, "version": "211-enhanced"})

    return signals
