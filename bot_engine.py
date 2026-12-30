"""
Trading Bot Engine — BB + EMA 9 Multi-Timeframe Strategy (v2.1)
Instruments: NAS100, US30, SPX500, BTCUSD via TradeLocker
Strategy: 4H bias → 30m confirm → 5m breakout → 1m entry

Built against the verified TradeLocker Python API (v0.56):
  - get_price_history() → DataFrame[t,o,h,l,c,v]
  - get_all_positions() → DataFrame[id, tradableInstrumentId, side, qty, avgPrice, unrealizedPl, ...]
  - get_all_orders(history=True) → DataFrame[id, status, filledQty, avgPrice, positionId, ...]
  - create_order(..., stop_loss_type="absolute", take_profit_type="absolute")
  - close_position(position_id=, close_quantity=) for partials
  - get_access_token() auto-refreshes the JWT

Features: fill verification, bot-managed 50% partial at TP1 with broker-side TP2
safety net, duplicate-trade prevention, state persistence across restarts,
daily-reset VWAP, direction-aware 30m level logic, DST-aware session hours,
crash-safe key-level storage.
"""

import time
import json
import threading
import shutil
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field, asdict
from typing import Optional
from pathlib import Path
from zoneinfo import ZoneInfo

from tradelocker import TLAPI
from tradelocker.exceptions import TLAPIException, TLAPIOrderException

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("bot.log", mode="a"),
    ],
)
logger = logging.getLogger("TradingBot")

ET = ZoneInfo("America/New_York")


# ─── OIDC-AWARE TRADELOCKER CLIENT ───────────────────────────────────────────
# Some brokers sign users into TradeLocker through an OpenID identity provider
# (authorization_code + PKCE, client "frontend-web-live"). Those accounts can't use
# the email/password API route, and their refresh tokens must be renewed at the
# OpenID token endpoint — not TradeLocker's /auth/jwt/refresh. This subclass
# derives the endpoint + client id from the token's own `iss` / `azp` claims and
# overrides the refresh so the library's auto-refresh keeps working (≈30 days).

def decode_jwt_claims(token: str) -> dict:
    try:
        import jwt as _jwt
        return _jwt.decode(token, options={"verify_signature": False})
    except Exception:
        return {}


def oidc_endpoint_from_token(token: str) -> tuple[str, str]:
    """Returns (token_endpoint_url, client_id) or ('', '') when not an OIDC token."""
    c = decode_jwt_claims(token)
    iss = str(c.get("iss") or "").rstrip("/")
    azp = str(c.get("azp") or "")
    if iss and "/realms/" in iss:
        return f"{iss}/protocol/openid-connect/token", azp or "frontend-web-live"
    return "", azp


class OIDCTLAPI(TLAPI):
    """TLAPI that refreshes OpenID tokens at the identity provider."""
    oidc_token_url: str = ""
    oidc_client_id: str = ""

    def refresh_access_tokens(self) -> None:  # type: ignore[override]
        if not self.oidc_token_url:
            return super().refresh_access_tokens()
        import requests as _rq
        r = _rq.post(self.oidc_token_url, data={
            "grant_type": "refresh_token",
            "client_id": self.oidc_client_id or "frontend-web-live",
            "refresh_token": self._refresh_token,
        }, timeout=(10, 30))
        if r.status_code != 200:
            raise TLAPIException(f"Cannot fetch or refresh authentication tokens via OpenID "
                                 f"({r.status_code}): {r.text[:200]}")
        j = r.json()
        self._access_token = j["access_token"]
        # Keycloak usually rotates the refresh token; keep the new one if given
        self._refresh_token = j.get("refresh_token") or self._refresh_token
        self.log.info("Refreshed TradeLocker session via OpenID")
        try:
            on_rotate = getattr(self, "_on_token_rotate", None)
            if on_rotate:
                on_rotate(self._access_token, self._refresh_token)
        except Exception:
            pass


def make_tl_client(environment: str, username: str = "", password: str = "", server: str = "",
                   access_token: str = "", refresh_token: str = "", account_id: int = 0,
                   log_level: str = "warning") -> TLAPI:
    """Build the right client for the credentials given (password vs. tokens / OpenID)."""
    kw: dict = dict(environment=environment, log_level=log_level)
    if account_id:
        kw["account_id"] = int(account_id)
    if access_token and refresh_token and not password:
        kw.update(access_token=access_token.strip(), refresh_token=refresh_token.strip())
        url, cid = oidc_endpoint_from_token(access_token.strip())
        if url:
            cls = type("OIDCTLAPIBound", (OIDCTLAPI,), {"oidc_token_url": url, "oidc_client_id": cid})
            return cls(**kw)
        return TLAPI(**kw)
    kw.update(username=username, password=password, server=server)
    return TLAPI(**kw)

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

@dataclass
class InstrumentConfig:
    symbol: str
    lot_size: float = 0.01
    bb_extension_pips: float = 150.0
    key_level_proximity_pips: float = 50.0
    stop_loss_dollars: float = 20.0
    # Dollar value of 1 point of price movement for 1.0 lot. The bot tries to
    # derive this from the broker's instrument details on connect (tickCost/tickSize);
    # set pip_value_auto=False to force the manual value below.
    pip_value_per_lot: float = 1.0
    pip_value_auto: bool = True
    # Indices are closed Fri 5pm → Sun 6pm ET; crypto trades through.
    trades_weekends: bool = False
    # "Respecting a level" tolerance for the 1H/30m confirmation, in points.
    # 0 = fall back to the strategy-wide value. 10 points is 0.05% on NAS100 but
    # 0.17% on SPX500, so each instrument should have its own.
    confirm_proximity_pips: float = 0.0
    # The symbol actually traded at the broker (e.g. "NAS100.mini", "US100m").
    # Empty = same as the strategy name. Lets the NAS100 logic trade the mini contract.
    broker_symbol: str = ""
    # How the stop is sized. "dollars": fixed $ risk, distance in points follows from lot size
    # (the original rule). "points": fixed distance in points, $ risk follows from lot size —
    # the only workable mode for a small account on a mini contract at the broker's minimum lot.
    stop_mode: str = "dollars"
    stop_loss_points: float = 150.0
    # Scan/trade this instrument at all. Off = not scanned, not backtested, hidden from the scanner.
    enabled: bool = True
    # Broker contract limits, learned on connect (also used by the backtest and tier sizing)
    min_lot: float = 0.0
    lot_step: float = 0.0


@dataclass
class StrategyConfig:
    """Strategy-level tunables (formerly hardcoded in SignalEngine)."""
    ema_period: int = 9
    bb_period: int = 20
    bb_std_dev: float = 2.0
    confirmation_proximity_pips: float = 10.0   # fallback "respecting a level" distance (points)
    require_1h_confirmation: bool = True        # 4H bias → 1H confirm → 30m confirm (the chain as described)
    min_reward_risk: float = 0.5                # skip if distance to TP2 < this × stop distance
    consolidation_window: int = 4               # 5m candles that define the range
    tp1_partial_fraction: float = 0.5           # close 50% at TP1
    # Order fill verification
    fill_poll_seconds: float = 2.0
    fill_timeout_seconds: float = 30.0
    # Only act on COMPLETED candles for the 30m / 5m / 1m "close" rules
    use_completed_candles: bool = True
    # How often each timeframe is re-fetched (seconds) — keeps us under rate limits
    refresh_4h: int = 900
    refresh_30m: int = 300
    refresh_5m: int = 60
    refresh_1m: int = 0
    # ── Bias timeframes ────────────────────────────────────────────────────
    # "4h"     : 4H sets the bias (original behaviour)
    # "1h"     : 1H sets the bias
    # "tiered" : both are evaluated; conflict = no trade; size scales with agreement
    bias_mode: str = "4h"
    size_mult_both: float = 1.0       # 4H and 1H agree (A-setup)
    size_mult_1h_only: float = 0.5    # 1H bias, 4H neutral (B-setup)
    size_mult_4h_only: float = 0.5    # 4H bias, 1H neutral (C-setup)


@dataclass
class BotConfig:
    environment: str = "https://demo.tradelocker.com"
    username: str = ""
    password: str = ""
    server: str = ""
    # Alternative to email/password: tokens copied from the TradeLocker web app
    # (needed when the broker signs you in through OAuth/SSO and the password
    # endpoint rejects the login). The library refreshes them automatically.
    access_token: str = ""
    refresh_token: str = ""
    # Which account on the login to trade (0 = first one TradeLocker lists)
    account_id: int = 0
    max_trades_per_day: int = 5
    # Kill-switch: stop opening new trades once equity has fallen this far below
    # the day's starting equity. 0 disables it.
    max_daily_loss_dollars: float = 100.0
    # Sanity cap: refuse an entry whose stop would sit further than this % of
    # price away (a $20 stop at 0.01 lots on NAS100 is ~20,000 points — not a stop).
    max_stop_pct_of_price: float = 1.5
    # Pre-trade affordability: a new position's estimated margin may use at most this
    # share of availableFunds. Keeps a small account from being margin-called by one trade.
    max_margin_pct_of_funds: float = 40.0
    # Session: 4 AM – 3 AM ET (only 3-4 AM off)
    session_start_hour_et: int = 4
    session_end_hour_et: int = 3
    scan_interval_seconds: int = 60
    state_file: str = "state.json"
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    instruments: dict = field(default_factory=lambda: {
        "NAS100": InstrumentConfig(
            symbol="NAS100", lot_size=0.01,
            bb_extension_pips=150.0, key_level_proximity_pips=50.0,
            stop_loss_dollars=20.0, pip_value_per_lot=0.10, confirm_proximity_pips=10.0,
        ),
        "US30": InstrumentConfig(
            symbol="US30", lot_size=0.01,
            bb_extension_pips=100.0, key_level_proximity_pips=35.0,
            stop_loss_dollars=20.0, pip_value_per_lot=0.10, confirm_proximity_pips=20.0,
        ),
        "SPX500": InstrumentConfig(
            symbol="SPX500", lot_size=0.01,
            bb_extension_pips=30.0, key_level_proximity_pips=10.0,
            stop_loss_dollars=20.0, pip_value_per_lot=0.10, confirm_proximity_pips=3.0,
        ),
        "BTCUSD": InstrumentConfig(
            symbol="BTCUSD", lot_size=0.001,
            bb_extension_pips=500.0, key_level_proximity_pips=200.0,
            stop_loss_dollars=20.0, pip_value_per_lot=1.0,
            trades_weekends=True, confirm_proximity_pips=60.0,
        ),
    })
    key_levels: dict = field(default_factory=lambda: {
        "NAS100": {"support": [], "resistance": []},
        "US30": {"support": [], "resistance": []},
        "SPX500": {"support": [], "resistance": []},
        "BTCUSD": {"support": [], "resistance": []},
    })


# ─── KEY LEVELS PERSISTENCE (crash-safe) ─────────────────────────────────────

KEY_LEVELS_FILE = Path("key_levels.json")
KEY_LEVELS_BACKUP = Path("key_levels.json.bak")


def save_key_levels(levels: dict) -> None:
    """Atomic write: write to temp, then rename. Keeps a backup."""
    tmp = KEY_LEVELS_FILE.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(levels, indent=2))
        # Keep the previous good copy as the backup…
        if KEY_LEVELS_FILE.exists():
            shutil.copy2(KEY_LEVELS_FILE, KEY_LEVELS_BACKUP)
        tmp.replace(KEY_LEVELS_FILE)
        # …and make sure a backup exists even after the very first save
        if not KEY_LEVELS_BACKUP.exists():
            shutil.copy2(KEY_LEVELS_FILE, KEY_LEVELS_BACKUP)
    except Exception as e:
        logger.error(f"Failed to save key levels: {e}")
        if tmp.exists():
            tmp.unlink()


def load_key_levels() -> dict:
    """Load key levels, falling back to backup if main file is corrupted."""
    for path in [KEY_LEVELS_FILE, KEY_LEVELS_BACKUP]:
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    return data
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Failed to load {path}: {e}")
    return {
        "NAS100": {"support": [], "resistance": []},
        "US30": {"support": [], "resistance": []},
        "SPX500": {"support": [], "resistance": []},
        "BTCUSD": {"support": [], "resistance": []},
    }


# ─── INDICATOR CALCULATIONS ──────────────────────────────────────────────────

def calc_ema(closes: np.ndarray, period: int = 9) -> np.ndarray:
    """Exponential Moving Average."""
    ema = np.empty_like(closes)
    k = 2.0 / (period + 1)
    ema[0] = closes[0]
    for i in range(1, len(closes)):
        ema[i] = closes[i] * k + ema[i - 1] * (1 - k)
    return ema


def calc_bb(closes: np.ndarray, period: int = 20, num_std: float = 2.0):
    """Bollinger Bands → (upper, middle, lower) arrays. NaN-padded at start."""
    n = len(closes)
    upper = np.full(n, np.nan)
    middle = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    for i in range(period - 1, n):
        window = closes[i - period + 1 : i + 1]
        m = np.mean(window)
        s = np.std(window, ddof=0)
        middle[i] = m
        upper[i] = m + num_std * s
        lower[i] = m - num_std * s
    return upper, middle, lower


def calc_vwap_daily(timestamps: np.ndarray, highs: np.ndarray, lows: np.ndarray,
                    closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """
    VWAP with daily reset. Timestamps are Unix ms.
    Resets cumulative sums at each new trading day (ET midnight).
    """
    n = len(closes)
    vwap = np.full(n, np.nan)
    if n == 0 or np.sum(volumes) == 0:
        return vwap

    cum_tp_vol = 0.0
    cum_vol = 0.0
    prev_day = None

    for i in range(n):
        # Convert timestamp (ms) to ET date
        try:
            dt = datetime.fromtimestamp(timestamps[i] / 1000.0, tz=timezone.utc)
            et_date = dt.astimezone(ET).date()
        except (OSError, ValueError):
            et_date = prev_day  # fallback

        # Reset on new day
        if prev_day is not None and et_date != prev_day:
            cum_tp_vol = 0.0
            cum_vol = 0.0
        prev_day = et_date

        tp = (highs[i] + lows[i] + closes[i]) / 3.0
        vol = max(volumes[i], 1.0)  # avoid zero volume
        cum_tp_vol += tp * vol
        cum_vol += vol
        vwap[i] = cum_tp_vol / cum_vol

    return vwap


# ─── TIMEFRAME DATA ──────────────────────────────────────────────────────────

@dataclass
class TFData:
    """Holds OHLCV + computed indicators for one timeframe."""
    timestamps: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    ema9: np.ndarray = field(default_factory=lambda: np.array([]))
    bb_upper: np.ndarray = field(default_factory=lambda: np.array([]))
    bb_middle: np.ndarray = field(default_factory=lambda: np.array([]))
    bb_lower: np.ndarray = field(default_factory=lambda: np.array([]))
    vwap: np.ndarray = field(default_factory=lambda: np.array([]))

    def compute(self, strategy: Optional["StrategyConfig"] = None):
        s = strategy or StrategyConfig()
        self.ema9 = calc_ema(self.closes, s.ema_period)
        self.bb_upper, self.bb_middle, self.bb_lower = calc_bb(self.closes, s.bb_period, s.bb_std_dev)
        self.vwap = calc_vwap_daily(self.timestamps, self.highs, self.lows,
                                    self.closes, self.volumes)

    @property
    def price(self) -> float:
        return float(self.closes[-1])

    def valid(self) -> bool:
        return (len(self.closes) >= 20
                and len(self.bb_lower) > 0
                and not np.isnan(self.bb_lower[-1])
                and not np.isnan(self.ema9[-1]))


# ─── SIGNAL ENGINE ───────────────────────────────────────────────────────────

class SignalEngine:
    """Evaluates the multi-timeframe strategy with detailed scan reports."""

    def __init__(self, config: BotConfig):
        self.config = config

    def check_4h_bias(self, tf: TFData, instrument: str) -> dict:
        """
        Returns detailed scan dict for 4H bias.
        Checks: price near key support/resistance OR overextended beyond BB.
        """
        result = {"bias": None, "reasons": [], "no_reasons": [], "details": {}}
        if not tf.valid():
            result["status"] = "NO DATA"
            return result

        price = tf.price
        icfg = self.config.instruments[instrument]
        key = self.config.key_levels.get(instrument, {"support": [], "resistance": []})

        dist_upper = round(price - tf.bb_upper[-1], 2)
        dist_lower = round(price - tf.bb_lower[-1], 2)
        bb_range = tf.bb_upper[-1] - tf.bb_lower[-1]
        bb_pct = round((price - tf.bb_lower[-1]) / bb_range * 100, 1) if bb_range > 0 else 50

        # Find nearest key levels
        nearest_sup, nearest_sup_dist = None, None
        for lvl in key["support"]:
            d = abs(price - lvl)
            if nearest_sup_dist is None or d < nearest_sup_dist:
                nearest_sup, nearest_sup_dist = lvl, round(d, 1)

        nearest_res, nearest_res_dist = None, None
        for lvl in key["resistance"]:
            d = abs(price - lvl)
            if nearest_res_dist is None or d < nearest_res_dist:
                nearest_res, nearest_res_dist = lvl, round(d, 1)

        result["details"] = {
            "price": round(price, 2),
            "ema9": round(float(tf.ema9[-1]), 2),
            "bb_upper": round(float(tf.bb_upper[-1]), 2),
            "bb_middle": round(float(tf.bb_middle[-1]), 2),
            "bb_lower": round(float(tf.bb_lower[-1]), 2),
            "bb_width": round(float(bb_range), 1),
            "bb_pct": bb_pct,
            "dist_ema": round(price - tf.ema9[-1], 1),
            "price_vs_ema": "ABOVE" if price > tf.ema9[-1] else "BELOW",
            "nearest_support": nearest_sup,
            "nearest_support_dist": nearest_sup_dist,
            "nearest_resistance": nearest_res,
            "nearest_resistance_dist": nearest_res_dist,
        }

        # Check LONG conditions
        # 1. Near key support
        if nearest_sup_dist is not None and nearest_sup_dist <= icfg.key_level_proximity_pips:
            result["bias"] = "LONG"
            result["reasons"].append(f"Within {nearest_sup_dist}p of support @ {nearest_sup}")

        # 2. Overextended below lower BB
        if price < tf.bb_lower[-1] - icfg.bb_extension_pips:
            result["bias"] = "LONG"
            result["reasons"].append(f"Overextended {abs(dist_lower):.0f}p below lower BB")

        # Check SHORT conditions
        if result["bias"] is None:
            if nearest_res_dist is not None and nearest_res_dist <= icfg.key_level_proximity_pips:
                result["bias"] = "SHORT"
                result["reasons"].append(f"Within {nearest_res_dist}p of resistance @ {nearest_res}")
            if price > tf.bb_upper[-1] + icfg.bb_extension_pips:
                result["bias"] = "SHORT"
                result["reasons"].append(f"Overextended {abs(dist_upper):.0f}p above upper BB")

        # Explain why no bias
        if result["bias"] is None:
            if nearest_sup_dist is not None:
                result["no_reasons"].append(
                    f"Nearest S: {nearest_sup} ({nearest_sup_dist}p away, need ≤{icfg.key_level_proximity_pips})")
            elif not key["support"]:
                result["no_reasons"].append("No support levels set")
            if nearest_res_dist is not None:
                result["no_reasons"].append(
                    f"Nearest R: {nearest_res} ({nearest_res_dist}p away, need ≤{icfg.key_level_proximity_pips})")
            elif not key["resistance"]:
                result["no_reasons"].append("No resistance levels set")
            result["no_reasons"].append(
                f"BB ext: {abs(dist_lower):.0f}p from lower (need ≥{icfg.bb_extension_pips}), "
                f"{abs(dist_upper):.0f}p from upper")

        result["status"] = result["bias"] or "NEUTRAL"
        return result

    def resolve_bias(self, h4: dict, h1: Optional[dict]) -> dict:
        """
        Combine the 4H and 1H bias checks per strategy.bias_mode.
        Returns {"bias", "tier", "size_mult", "status"}.
        """
        s = self.config.strategy
        b4 = h4.get("bias") if h4 else None
        b1 = h1.get("bias") if h1 else None
        if s.bias_mode == "4h":
            return {"bias": b4, "tier": "4H" if b4 else None, "size_mult": 1.0,
                    "status": b4 or "NEUTRAL"}
        if s.bias_mode == "1h":
            return {"bias": b1, "tier": "1H" if b1 else None, "size_mult": 1.0,
                    "status": b1 or "NEUTRAL"}
        # tiered
        if b4 and b1 and b4 != b1:
            return {"bias": None, "tier": "CONFLICT", "size_mult": 0.0,
                    "status": f"CONFLICT — 4H {b4} vs 1H {b1}: no trade"}
        if b4 and b1:
            return {"bias": b4, "tier": "A (4H+1H)", "size_mult": s.size_mult_both,
                    "status": f"{b4} · A-setup (4H + 1H agree) · size ×{s.size_mult_both:g}"}
        if b1:
            return {"bias": b1, "tier": "B (1H only)", "size_mult": s.size_mult_1h_only,
                    "status": f"{b1} · B-setup (1H only) · size ×{s.size_mult_1h_only:g}"}
        if b4:
            return {"bias": b4, "tier": "C (4H only)", "size_mult": s.size_mult_4h_only,
                    "status": f"{b4} · C-setup (4H only) · size ×{s.size_mult_4h_only:g}"}
        return {"bias": None, "tier": None, "size_mult": 0.0, "status": "NEUTRAL"}

    def check_30m_confirmation(self, tf: TFData, bias: str, instrument: str = "", label: str = "30m") -> dict:
        """
        Confirmation (used for the 1H and the 30m): the last completed candle must be
        respecting a DIRECTIONALLY APPROPRIATE level and close in the bias direction.
        LONG : candle low within tolerance of lower BB / middle BB / EMA 9 / VWAP, bullish close.
        SHORT: candle high within tolerance of upper BB / middle BB / EMA 9 / VWAP, bearish close.
        Tolerance is per instrument (confirm_proximity_pips), falling back to the strategy value.
        """
        result = {"confirmed": False, "details": {}, "status": "NO DATA", "label": label}
        if not tf.valid() or len(tf.closes) < 2:
            return result

        price = tf.price
        candle_open = float(tf.opens[-1])
        is_bullish = price > candle_open          # the candle's own body, not vs. previous close
        candle_low = float(tf.lows[-1])
        candle_high = float(tf.highs[-1])
        icfg = self.config.instruments.get(instrument) if instrument else None
        proximity = (icfg.confirm_proximity_pips if icfg and icfg.confirm_proximity_pips > 0
                     else self.config.strategy.confirmation_proximity_pips)

        # Build reference levels with their directional role
        ref_levels = {}
        level_map = {
            "EMA 9": float(tf.ema9[-1]),
            "Middle BB": float(tf.bb_middle[-1]),
            "Upper BB": float(tf.bb_upper[-1]),
            "Lower BB": float(tf.bb_lower[-1]),
        }
        if len(tf.vwap) > 0 and not np.isnan(tf.vwap[-1]):
            level_map["VWAP"] = float(tf.vwap[-1])

        # For longs: support-side = lower BB, middle BB, EMA 9, VWAP (not upper BB)
        # For shorts: resistance-side = upper BB, middle BB, EMA 9, VWAP (not lower BB)
        support_levels = {"Lower BB", "Middle BB", "EMA 9", "VWAP"}
        resistance_levels = {"Upper BB", "Middle BB", "EMA 9", "VWAP"}

        respecting = []
        for name, val in level_map.items():
            if np.isnan(val):
                continue
            dist = round(price - val, 1)
            is_respecting = False

            if bias == "LONG" and name in support_levels:
                # For long: candle low should be near the level, and candle should close bullish
                if abs(candle_low - val) <= proximity and is_bullish:
                    is_respecting = True
            elif bias == "SHORT" and name in resistance_levels:
                # For short: candle high should be near the level, and candle should close bearish
                if abs(candle_high - val) <= proximity and not is_bullish:
                    is_respecting = True

            ref_levels[name] = {
                "value": round(val, 2),
                "dist": dist,
                "respecting": is_respecting,
            }
            if is_respecting:
                respecting.append(name)

        result["details"] = {
            "price": round(price, 2),
            "candle": "BULLISH" if is_bullish else "BEARISH",
            "levels": ref_levels,
            "respecting": respecting,
        }
        result["confirmed"] = len(respecting) > 0

        if result["confirmed"]:
            result["status"] = f"CONFIRMED — respecting {', '.join(respecting)}"
        else:
            needed_candle = "bullish" if bias == "LONG" else "bearish"
            if (bias == "LONG" and not is_bullish) or (bias == "SHORT" and is_bullish):
                result["status"] = f"NOT CONFIRMED — candle is {'bullish' if is_bullish else 'bearish'} (need {needed_candle})"
            else:
                closest_name, closest_dist = None, None
                applicable = support_levels if bias == "LONG" else resistance_levels
                for name, info in ref_levels.items():
                    if name not in applicable:
                        continue
                    d = abs(info["dist"])
                    if closest_dist is None or d < closest_dist:
                        closest_dist, closest_name = d, name
                result["status"] = f"NOT CONFIRMED — nearest: {closest_name} ({closest_dist}p away, need ≤{proximity:g})"

        return result

    def check_5m_trigger(self, tf: TFData, bias: str) -> dict:
        """5m: break above/below 4-candle consolidation range."""
        result = {"triggered": False, "breakout_level": None, "details": {}, "status": "NO DATA"}
        w = self.config.strategy.consolidation_window
        if len(tf.closes) < w + 1:
            return result

        price = float(tf.closes[-1])
        # The `w` candles BEFORE the current one define the range
        consol_h = tf.highs[-(w + 1):-1]
        consol_l = tf.lows[-(w + 1):-1]
        range_high = float(np.max(consol_h))
        range_low = float(np.min(consol_l))
        range_size = round(range_high - range_low, 1)
        inside = range_low <= price <= range_high

        result["details"] = {
            "price": round(price, 2),
            "range_high": round(range_high, 2),
            "range_low": round(range_low, 2),
            "range_size": range_size,
            "inside_range": inside,
            "dist_above_range": round(price - range_high, 1),
            "dist_below_range": round(range_low - price, 1),
        }

        if bias == "LONG" and price > range_high:
            result["triggered"] = True
            result["breakout_level"] = round(range_high, 2)
            result["status"] = f"BREAKOUT above @ {range_high:.2f}"
        elif bias == "SHORT" and price < range_low:
            result["triggered"] = True
            result["breakout_level"] = round(range_low, 2)
            result["status"] = f"BREAKOUT below @ {range_low:.2f}"
        elif bias == "LONG":
            gap = round(range_high - price, 1)
            result["status"] = f"CONSOLIDATING — need close above {range_high:.2f} ({gap}p away)"
        elif bias == "SHORT":
            gap = round(price - range_low, 1)
            result["status"] = f"CONSOLIDATING — need close below {range_low:.2f} ({gap}p away)"
        else:
            result["status"] = f"Range: {range_low:.2f}–{range_high:.2f} ({range_size}p)"

        return result

    def check_1m_entry(self, tf: TFData, bias: str, breakout_level: float) -> dict:
        """1m: candle closes beyond the 5m breakout level."""
        result = {"confirmed": False, "details": {}, "status": "NO DATA"}
        if len(tf.closes) < 2:
            return result

        price = float(tf.closes[-1])
        prev = float(tf.closes[-2])
        result["details"] = {
            "price": round(price, 2),
            "candle": "BULLISH" if price > prev else "BEARISH",
        }

        if bias == "LONG" and price > breakout_level:
            result["confirmed"] = True
            result["status"] = f"ENTRY — closed {price:.2f} above {breakout_level}"
        elif bias == "SHORT" and price < breakout_level:
            result["confirmed"] = True
            result["status"] = f"ENTRY — closed {price:.2f} below {breakout_level}"
        elif bias == "LONG":
            gap = round(breakout_level - price, 1)
            result["status"] = f"WAITING — need close above {breakout_level} ({gap}p away)"
        else:
            gap = round(price - breakout_level, 1)
            result["status"] = f"WAITING — need close below {breakout_level} ({gap}p away)"

        return result


# ─── ACTIVE TRADE TRACKING ──────────────────────────────────────────────────

@dataclass
class ActiveTrade:
    instrument: str
    side: str
    entry_price: float
    lot_size: float
    stop_loss: float
    tp1: float       # middle BB on 30m
    tp2: float       # opposite BB or VWAP on 30m
    order_id: int
    position_id: Optional[int] = None
    tp1_hit: bool = False
    entry_time: str = ""
    pnl: float = 0.0

    def to_dict(self):
        return asdict(self)


# ─── TRADE MANAGER ────────────────────────────────────────────────────────────

class TradeManager:
    """Handles TradeLocker API interaction with verified method signatures."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.tl: Optional[TLAPI] = None
        self.connected = False
        self.instrument_ids: dict[str, int] = {}  # symbol → tradableInstrumentId
        self.active_trades: list[ActiveTrade] = []
        self.trade_history: list[dict] = []
        self.trades_today_count: int = 0
        self.last_trade_date: Optional[str] = self._today_et()
        self.account_info: dict = {}
        self.unresolved_instruments: dict[str, str] = {}   # symbol → reason
        self.instrument_specs: dict[str, dict] = {}         # symbol → raw broker details
        self.day_start_equity: Optional[float] = None
        self.halted_reason: Optional[str] = None
        self._candle_cache: dict[tuple, tuple[float, "TFData"]] = {}  # (sym,res) → (fetched_at, data)
        self._load_state()

    # ─── STATE PERSISTENCE (survives restarts) ───────────────────────────────

    @staticmethod
    def _today_et() -> str:
        return datetime.now(ET).date().isoformat()

    def _load_state(self) -> None:
        """Restore tracked trades + daily counter so a restart doesn't lose them."""
        path = Path(self.config.state_file)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text())
            self.last_trade_date = data.get("last_trade_date", self._today_et())
            self.trades_today_count = int(data.get("trades_today_count", 0))
            self.day_start_equity = data.get("day_start_equity")
            self.active_trades = [ActiveTrade(**t) for t in data.get("active_trades", [])]
            self.trade_history = data.get("trade_history", [])
            if self.active_trades:
                logger.warning(
                    f"Restored {len(self.active_trades)} tracked trade(s) from {path} — "
                    "will reconcile against broker positions on connect")
        except Exception as e:
            logger.error(f"Failed to load state: {e}")

    def _persist(self) -> None:
        """Atomic write of trade state."""
        path = Path(self.config.state_file)
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps({
                "last_trade_date": self.last_trade_date,
                "trades_today_count": self.trades_today_count,
                "day_start_equity": self.day_start_equity,
                "active_trades": [t.to_dict() for t in self.active_trades],
                "trade_history": self.trade_history[-500:],
            }, indent=2))
            tmp.replace(path)
        except Exception as e:
            logger.error(f"Failed to persist state: {e}")
            if tmp.exists():
                tmp.unlink()

    def maybe_roll_day(self) -> None:
        """Reset the daily trade counter / loss baseline when the ET date changes."""
        today = self._today_et()
        if today != self.last_trade_date:
            logger.info(f"New trading day (ET {today}) — resetting daily counter "
                        f"(was {self.trades_today_count})")
            self.trades_today_count = 0
            self.last_trade_date = today
            self.halted_reason = None
            self.day_start_equity = None   # re-baselined on next check
            self._persist()

    def check_daily_loss(self, account: dict) -> bool:
        """
        Kill-switch. Baselines equity at the first check of each ET day and halts
        new entries once equity drops by max_daily_loss_dollars. Returns True if halted.
        """
        limit = self.config.max_daily_loss_dollars
        equity = float(account.get("equity") or 0)
        if limit <= 0 or equity <= 0:
            return False
        if self.day_start_equity is None:
            self.day_start_equity = equity
            self._persist()
            logger.info(f"Day-start equity baseline: ${equity:,.2f} (max daily loss ${limit:,.0f})")
        drawdown = self.day_start_equity - equity
        if drawdown >= limit and not self.halted_reason:
            self.halted_reason = (f"Daily loss limit hit: down ${drawdown:,.2f} "
                                  f"(limit ${limit:,.0f}) — no new entries until tomorrow")
            logger.critical(self.halted_reason)
        return self.halted_reason is not None

    # ─── MARKET HOURS ────────────────────────────────────────────────────────

    @staticmethod
    def market_open_for(icfg: InstrumentConfig) -> bool:
        """Index CFDs: closed Fri 17:00 ET → Sun 18:00 ET. Crypto: always."""
        if icfg.trades_weekends:
            return True
        now = datetime.now(ET)
        wd, h = now.weekday(), now.hour  # Mon=0 … Sun=6
        if wd == 5:                       # Saturday
            return False
        if wd == 4 and h >= 17:           # Friday after 5pm
            return False
        if wd == 6 and h < 18:            # Sunday before 6pm
            return False
        return True

    def connect(self) -> bool:
        """Connect to TradeLocker using verified TLAPI constructor."""
        try:
            use_tokens = bool(self.config.access_token and self.config.refresh_token
                              and not self.config.password)
            self.tl = make_tl_client(
                environment=self.config.environment,
                username=self.config.username, password=self.config.password,
                server=self.config.server,
                access_token=self.config.access_token, refresh_token=self.config.refresh_token,
                account_id=self.config.account_id,
            )
            auth_mode = ("openid" if getattr(self.tl, "oidc_token_url", "") else "tokens") if use_tokens else "password"
            if use_tokens:
                # Keep rotated tokens so a restart doesn't need a fresh paste
                def _rotate(at, rt, cfg=self.config):
                    cfg.access_token, cfg.refresh_token = at, rt
                    cb = getattr(cfg, "_persist_tokens", None)
                    if cb:
                        cb(at, rt)
                self.tl._on_token_rotate = _rotate
                exp = decode_jwt_claims(self.config.refresh_token).get("exp")
                if exp:
                    days = (exp - time.time()) / 86400
                    logger.info(f"Session refresh token valid for ~{days:.1f} more days")
            logger.info(f"Authenticated with TradeLocker via {auth_mode}")
            # TLAPI sets .account_id, .acc_num, .account_name on init
            self.account_info = {
                "account_id": self.tl.account_id,
                "acc_num": self.tl.acc_num,
                "account_name": getattr(self.tl, "account_name", ""),
                "server": self.config.server,
                "environment": self.config.environment,
                "username": self.config.username,
                "auth_mode": auth_mode,
            }

            # Resolve instrument IDs (and say why when one isn't available)
            all_instruments: pd.DataFrame = self.tl.get_all_instruments()
            names_at_broker = set(all_instruments["name"].astype(str)) if not all_instruments.empty else set()
            for name in self.config.instruments:
                self.resolve_instrument(name, names_at_broker)

            # Sync existing positions from broker
            self._sync_positions()

            self.connected = True
            logger.info(
                f"Connected to TradeLocker — Account #{self.tl.account_id} "
                f"({self.account_info.get('account_name', '')}) on {self.config.server}"
            )
            return True
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            self.connected = False
            return False

    def resolve_instrument(self, name: str, names_at_broker: set | None = None) -> bool:
        """Map a strategy instrument to its broker symbol (broker_symbol or the name itself)."""
        icfg = self.config.instruments[name]
        sym = icfg.broker_symbol or name
        try:
            iid = self.tl.get_instrument_id_from_symbol_name(sym)
            self.instrument_ids[name] = iid
            self.unresolved_instruments.pop(name, None)
            self._candle_cache = {k: v for k, v in self._candle_cache.items() if k[0] != name}
            logger.info(f"Resolved {name} → {sym} (ID {iid})")
            self._calibrate_pip_value(name, iid, icfg)
            return True
        except Exception:
            if names_at_broker is None:
                try:
                    df = self.tl.get_all_instruments()
                    names_at_broker = set(df["name"].astype(str)) if df is not None and not df.empty else set()
                except Exception:
                    names_at_broker = set()
            similar = [n for n in names_at_broker if sym[:3].upper() in n.upper()][:5]
            hint = f" — similar symbols at this broker: {', '.join(similar)}" if similar else ""
            reason = f"'{sym}' not offered by this broker/account{hint}"
            self.unresolved_instruments[name] = reason
            self.instrument_ids.pop(name, None)
            logger.warning(f"Could not resolve {name}: {reason}")
            return False

    def _calibrate_pip_value(self, name: str, iid: int, icfg: InstrumentConfig) -> None:
        """
        Pull the broker's instrument details and, when they expose tick size/cost,
        derive the $ value of a 1-point move for 1.0 lot. Always logs the raw numbers
        so the user can sanity-check them against the platform.
        """
        try:
            d = self.tl.get_instrument_details(iid) or {}
        except Exception as e:
            logger.warning(f"{name}: could not fetch instrument details ({e}) — "
                           f"using manual pip_value_per_lot={icfg.pip_value_per_lot}")
            return

        keys = ("lotSize", "minLotSize", "lotStep", "maxLotSize", "tickSize", "tickCost", "contractSize",
                "quoteCurrency", "baseCurrency", "leverage", "marginRate")
        spec = {k: d.get(k) for k in keys if d.get(k) is not None}
        spec["broker_symbol"] = icfg.broker_symbol or name
        self.instrument_specs[name] = spec
        # Snap the configured lot to the broker's min/step so orders aren't rejected
        try:
            min_lot = float(d.get("minLotSize") or 0); step = float(d.get("lotStep") or 0)
            if min_lot > 0:
                icfg.min_lot = min_lot
            if step > 0:
                icfg.lot_step = step
            if min_lot > 0 and icfg.lot_size < min_lot:
                logger.warning(f"{name}: lot_size {icfg.lot_size} below broker minimum {min_lot} — raised to minimum")
                icfg.lot_size = min_lot
            if step > 0:
                snapped = round(round(icfg.lot_size / step) * step, 6)
                if abs(snapped - icfg.lot_size) > 1e-9:
                    logger.warning(f"{name}: lot_size {icfg.lot_size} not a multiple of lotStep {step} — snapped to {snapped}")
                    icfg.lot_size = snapped
        except Exception:
            pass
        logger.info(f"{name} broker spec: {spec}")

        if not icfg.pip_value_auto:
            return
        try:
            tick_size = float(d.get("tickSize") or 0)
            tick_cost = float(d.get("tickCost") or 0)
            if tick_size > 0 and tick_cost > 0:
                derived = round(tick_cost / tick_size, 6)   # $ per 1.0 price point per 1 lot
                if abs(derived - icfg.pip_value_per_lot) > 1e-9:
                    logger.info(f"{name}: pip_value_per_lot auto-set {icfg.pip_value_per_lot} → {derived} "
                                f"(tickCost {tick_cost} / tickSize {tick_size})")
                    icfg.pip_value_per_lot = derived
                # Surface what a $-stop means in points at the configured lot size
                pts = icfg.stop_loss_dollars / (icfg.lot_size * derived)
                logger.info(f"{name}: ${icfg.stop_loss_dollars:.0f} stop at {icfg.lot_size} lots ≈ {pts:,.1f} points")
            else:
                logger.warning(f"{name}: broker did not expose tickSize/tickCost — "
                               f"keeping manual pip_value_per_lot={icfg.pip_value_per_lot}. "
                               "Verify this in Settings before trading live.")
        except Exception as e:
            logger.warning(f"{name}: pip value calibration skipped ({e})")

    def _sync_positions(self):
        """
        Reconcile tracked trades against the broker on startup:
          - tracked trades whose position is gone → move to history
          - broker positions we don't track → adopt (SL/TP unknown, but still managed)
        """
        try:
            positions: pd.DataFrame = self.tl.get_all_positions()
            broker_ids = set(int(x) for x in positions["id"].values) if not positions.empty else set()

            # 1. Drop tracked trades that no longer exist at the broker
            still_open = []
            for t in self.active_trades:
                if t.position_id is not None and int(t.position_id) in broker_ids:
                    still_open.append(t)
                else:
                    logger.info(f"Tracked {t.instrument} position {t.position_id} closed while offline — archiving")
                    self.trade_history.append({**t.to_dict(), "exit_time": "closed while offline"})
            self.active_trades = still_open
            tracked_ids = {int(t.position_id) for t in self.active_trades if t.position_id is not None}

            # 2. Adopt broker positions we aren't tracking
            if not positions.empty:
                for _, pos in positions.iterrows():
                    pid = int(pos["id"])
                    if pid in tracked_ids:
                        continue
                    symbol = next((n for n, iid in self.instrument_ids.items()
                                   if iid == pos["tradableInstrumentId"]), None)
                    if not symbol:
                        continue
                    self.active_trades.append(ActiveTrade(
                        instrument=symbol, side=pos["side"],
                        entry_price=float(pos["avgPrice"]), lot_size=float(pos["qty"]),
                        stop_loss=0, tp1=0, tp2=0, order_id=0, position_id=pid,
                        entry_time="pre-existing", pnl=float(pos.get("unrealizedPl", 0)),
                    ))
                    logger.info(f"Adopted broker position: {symbol} {pos['side']} {pos['qty']} @ {pos['avgPrice']}")

            self._persist()
        except Exception as e:
            logger.warning(f"Failed to sync positions: {e}")

    _RES_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
               "1H": 3_600_000, "4H": 14_400_000, "1D": 86_400_000}

    def _refresh_seconds(self, resolution: str) -> int:
        s = self.config.strategy
        return {"4H": s.refresh_4h, "1H": s.refresh_4h, "30m": s.refresh_30m,
                "5m": s.refresh_5m, "1m": s.refresh_1m}.get(resolution, 0)

    def get_candles(self, instrument: str, resolution: str, lookback: str,
                    completed_only: Optional[bool] = None) -> Optional[TFData]:
        """
        Fetch candles → TFData with indicators.
          - Caches per (instrument, resolution) for strategy.refresh_* seconds so
            higher timeframes aren't re-pulled every scan (rate limits).
          - When completed_only (default: strategy.use_completed_candles), the still-
            forming last bar is dropped so "candle closes above X" means a real close.
        """
        if not self.connected or instrument not in self.instrument_ids:
            return None
        if completed_only is None:
            completed_only = self.config.strategy.use_completed_candles

        key = (instrument, resolution, completed_only)
        ttl = self._refresh_seconds(resolution)
        cached = self._candle_cache.get(key)
        if cached and ttl > 0 and (time.monotonic() - cached[0]) < ttl:
            return cached[1]

        try:
            self.tl.get_access_token()   # auto-refreshes the JWT if < 30 min left
            df: pd.DataFrame = self.tl.get_price_history(
                instrument_id=self.instrument_ids[instrument],
                resolution=resolution,
                lookback_period=lookback,
            )
            if df is None or df.empty:
                return None

            # Drop the forming bar: its window hasn't closed yet
            if completed_only and len(df) > 1:
                res_ms = self._RES_MS.get(resolution)
                last_t = float(df["t"].iloc[-1])
                now_ms = time.time() * 1000
                if res_ms and last_t + res_ms > now_ms:
                    df = df.iloc[:-1]

            tf = TFData(
                timestamps=df["t"].values.astype(float),
                opens=df["o"].values.astype(float),
                highs=df["h"].values.astype(float),
                lows=df["l"].values.astype(float),
                closes=df["c"].values.astype(float),
                volumes=df["v"].values.astype(float),
            )
            tf.compute(self.config.strategy)
            self._candle_cache[key] = (time.monotonic(), tf)
            return tf
        except Exception as e:
            logger.error(f"Candle fetch error {instrument} {resolution}: {e}")
            # Serve stale data rather than nothing if we have it (e.g. transient 429)
            return cached[1] if cached else None

    def has_open_position(self, instrument: str) -> bool:
        """Check if we already have an open trade on this instrument."""
        return any(t.instrument == instrument for t in self.active_trades)

    @staticmethod
    def snap_lot(icfg: "InstrumentConfig", lots: float) -> float:
        """Round a lot size to the broker's lot step and never below its minimum."""
        step = icfg.lot_step or 0.0
        if step > 0:
            lots = round(round(lots / step) * step, 6)
        if icfg.min_lot > 0 and lots < icfg.min_lot:
            lots = icfg.min_lot
        return max(lots, 0.0)

    # ── Affordability / contract discovery ──────────────────────────────────
    @staticmethod
    def _contract_size(spec: dict) -> float:
        for k in ("lotSize", "contractSize"):
            try:
                v = float(spec.get(k) or 0)
                if v > 0:
                    return v
            except Exception:
                pass
        return 1.0

    def estimate_margin(self, name: str, lots: float, price: float) -> dict:
        """
        Estimated margin to open `lots` at `price`:  notional / leverage  (or notional × marginRate).
        Returns {margin, notional, leverage, contract_size, known}; known=False when the broker
        exposes neither leverage nor marginRate (then we fall back to 1:100 and say so).
        """
        spec = self.instrument_specs.get(name, {})
        cs = self._contract_size(spec)
        notional = price * lots * cs
        lev = 0.0; known = True
        try:
            lev = float(spec.get("leverage") or 0)
        except Exception:
            lev = 0.0
        mr = None
        try:
            mr = float(spec.get("marginRate")) if spec.get("marginRate") is not None else None
        except Exception:
            mr = None
        if lev > 0:
            margin = notional / lev
        elif mr and mr > 0:
            margin = notional * (mr if mr < 1 else mr / 100.0)
            lev = 1 / (mr if mr < 1 else mr / 100.0)
        else:
            known = False; lev = 100.0; margin = notional / lev
        return {"margin": round(margin, 2), "notional": round(notional, 2), "leverage": lev,
                "contract_size": cs, "known": known}

    def affordability(self, name: str, lots: float, price: float) -> dict:
        """Can the account carry this position? Compares estimated margin with availableFunds."""
        bal = self.get_account_state()
        funds = float(bal.get("free_margin") or bal.get("balance") or 0)
        est = self.estimate_margin(name, lots, price)
        cap_pct = self.config.max_margin_pct_of_funds
        allowed = funds * cap_pct / 100.0
        ok = est["margin"] <= allowed and funds > 0
        spec = self.instrument_specs.get(name, {})
        min_lot = float(spec.get("minLotSize") or 0) or None
        out = {"ok": ok, "funds": round(funds, 2), "margin": est["margin"], "margin_pct": round(est["margin"] / funds * 100, 1) if funds else None,
               "cap_pct": cap_pct, "leverage": est["leverage"], "contract_size": est["contract_size"],
               "leverage_known": est["known"], "min_lot": min_lot, "lots": lots,
               "symbol": spec.get("broker_symbol", name)}
        if not ok:
            # Largest lot that would fit (snapped down to lotStep), so the UI can suggest it
            step = float(spec.get("lotStep") or 0.01)
            per_lot = est["margin"] / lots if lots else 0
            fit = (allowed / per_lot) if per_lot else 0
            fit = max(0.0, (int(fit / step) * step) if step else fit)
            out["max_affordable_lots"] = round(fit, 4)
            out["reason"] = (f"{lots} lots of {out['symbol']} needs ≈${est['margin']:,.0f} margin "
                             f"({out['margin_pct']}% of ${funds:,.0f} available; cap {cap_pct:g}%)")
            if min_lot and fit < min_lot:
                out["reason"] += f" — even the minimum {min_lot} lot doesn't fit; use a mini contract"
        return out

    def search_instruments(self, query: str, price_hint: float = 0.0, limit: int = 12) -> list:
        """
        Find broker instruments whose name/description contains `query` (e.g. "NAS", "US30"),
        with contract size, min lot and estimated margin for the minimum lot — so the user can
        pick the mini/micro contract their balance can carry.
        """
        if not self.tl:
            return []
        df = self.tl.get_all_instruments()
        if df is None or df.empty:
            return []
        q = query.upper()
        m = df[df["name"].astype(str).str.upper().str.contains(q, regex=False) |
               df["description"].astype(str).str.upper().str.contains(q, regex=False)]
        bal = self.get_account_state()
        funds = float(bal.get("free_margin") or bal.get("balance") or 0)
        out = []
        for _, row in m.head(limit).iterrows():
            iid = int(row["tradableInstrumentId"])
            item = {"name": str(row["name"]), "description": str(row.get("description", "")),
                    "type": str(row.get("type", "")), "id": iid}
            try:
                d = self.tl.get_instrument_details(iid) or {}
                spec = {k: d.get(k) for k in ("lotSize", "minLotSize", "lotStep", "tickSize", "tickCost",
                                              "contractSize", "leverage", "marginRate") if d.get(k) is not None}
                item.update(spec)
                price = price_hint
                if not price:
                    try:
                        h = self.tl.get_price_history(iid, resolution="1m", lookback_period="2H")
                        if h is not None and len(h):
                            price = float(h["c"].iloc[-1])
                    except Exception:
                        price = 0.0
                if price:
                    saved = self.instrument_specs.get(item["name"])
                    self.instrument_specs[item["name"]] = {**spec, "broker_symbol": item["name"]}
                    est = self.estimate_margin(item["name"], float(spec.get("minLotSize") or 0.01), price)
                    if saved is None:
                        self.instrument_specs.pop(item["name"], None)
                    item["price"] = price
                    item["margin_min_lot"] = est["margin"]
                    item["leverage_known"] = est["known"]
                    item["fits"] = funds > 0 and est["margin"] <= funds * self.config.max_margin_pct_of_funds / 100.0
                    ts, tc = float(spec.get("tickSize") or 0), float(spec.get("tickCost") or 0)
                    if ts > 0 and tc > 0:
                        item["point_value_per_lot"] = round(tc / ts, 6)
            except Exception as e:
                item["error"] = str(e)[:80]
            out.append(item)
        out.sort(key=lambda x: (x.get("margin_min_lot") is None, x.get("margin_min_lot") or 0))
        return {"funds": funds, "cap_pct": self.config.max_margin_pct_of_funds, "results": out}

    def get_account_state(self) -> dict:
        """Fetch account balance/equity using verified get_account_state()."""
        if not self.connected:
            return {"balance": 0, "equity": 0, "free_margin": 0, "used_margin": 0, "currency": "USD"}
        try:
            self.tl.get_access_token()
            state = self.tl.get_account_state()
            # Column names come from config — common ones:
            # Verified TradeLocker accountDetailsConfig columns: balance, projectedBalance,
            # availableFunds, initialMarginReq, openNetPnL ... (older names kept as fallbacks)
            def pick(*keys, default=0.0):
                for k in keys:
                    if state.get(k) is not None:
                        try:
                            return float(state[k])
                        except Exception:
                            continue
                return default
            balance = pick("balance", "accountBalance")
            equity = pick("projectedBalance", "equity", default=balance)
            return {
                "balance": balance,
                "equity": equity,
                "free_margin": pick("availableFunds", "availableForTrading", "freeMargin", default=balance),
                "used_margin": pick("initialMarginReq", "usedMargin", "margin"),
                "open_pnl": pick("openNetPnL", "openGrossPnL"),
                "today_pnl": pick("todayNet", "todayGross"),
                "currency": state.get("currency", "USD"),
            }
        except Exception as e:
            logger.error(f"Account state error: {e}")
            return {"balance": 0, "equity": 0, "free_margin": 0, "used_margin": 0, "currency": "USD"}

    def execute_trade(self, instrument: str, side: str, lot_size: float,
                      entry_price: float, stop_loss: float, tp1: float, tp2: float) -> Optional[ActiveTrade]:
        """Place a market order with SL and TP1 via verified create_order()."""
        if not self.connected:
            return None

        self.maybe_roll_day()

        if self.trades_today_count >= self.config.max_trades_per_day:
            logger.warning(f"Max trades ({self.config.max_trades_per_day}) reached for today")
            return None

        # DUPLICATE PREVENTION
        if self.has_open_position(instrument):
            logger.info(f"Already have open position on {instrument} — skipping")
            return None

        try:
            self.tl.get_access_token()
            order_id = self.tl.create_order(
                instrument_id=self.instrument_ids[instrument],
                quantity=lot_size,
                side=side,
                type_="market",
                stop_loss=stop_loss,
                stop_loss_type="absolute",
                # Broker-side TP is TP2 (the final target) so the position is always
                # protected even if the bot goes down. The bot itself handles the
                # 50% partial close at TP1 in manage_positions().
                take_profit=tp2,
                take_profit_type="absolute",
            )
            if not order_id:
                logger.error(f"Order creation returned None for {instrument}")
                return None

            # Verify the fill before trusting it
            fill = self._verify_fill(order_id, lot_size)
            if fill["status"] == "rejected":
                logger.error(f"Order {order_id} REJECTED for {instrument}: {fill.get('reason')}")
                return None
            if fill["status"] == "unknown":
                logger.error(f"Order {order_id} for {instrument} did not confirm within "
                             f"{self.config.strategy.fill_timeout_seconds:.0f}s — NOT tracking. "
                             "Reconcile manually; next sync will adopt it if it filled.")
                return None

            trade = ActiveTrade(
                instrument=instrument,
                side=side,
                entry_price=fill.get("fill_price") or entry_price,
                lot_size=fill.get("filled_qty") or lot_size,
                stop_loss=stop_loss,
                tp1=tp1,
                tp2=tp2,
                order_id=int(order_id),
                position_id=fill.get("position_id"),
                entry_time=datetime.now(timezone.utc).isoformat(),
            )
            self.active_trades.append(trade)
            self.trades_today_count += 1
            self._persist()

            logger.info(
                f"EXECUTED {side.upper()} {instrument} @ {trade.entry_price:.2f} "
                f"({fill['status']}, qty={trade.lot_size}) | SL: {stop_loss:.2f} | "
                f"TP1: {tp1:.2f} | TP2: {tp2:.2f} | Order: {order_id} | Position: {trade.position_id}"
            )
            return trade
        except (TLAPIException, TLAPIOrderException) as e:
            logger.error(f"Order rejected: {e}")
            return None
        except Exception as e:
            logger.error(f"Trade execution error: {e}")
            return None

    def _verify_fill(self, order_id: int, expected_qty: float) -> dict:
        """
        Poll ordersHistory (verified API: get_all_orders(history=True)) until the
        order reaches a terminal state or the timeout elapses.
        Returns {"status": filled|partial|rejected|unknown, fill_price, filled_qty, position_id}.
        """
        s = self.config.strategy
        deadline = time.monotonic() + s.fill_timeout_seconds
        last_partial = None

        while time.monotonic() < deadline:
            try:
                hist: pd.DataFrame = self.tl.get_all_orders(history=True)
                rows = hist[hist["id"] == order_id] if not hist.empty else hist
                if not rows.empty:
                    row = rows.iloc[0]
                    status = str(row.get("status", "")).lower()
                    filled_qty = float(row.get("filledQty", 0) or 0)
                    avg_price = row.get("avgPrice")
                    pos_id = row.get("positionId")
                    pos_id = int(pos_id) if pos_id is not None and not pd.isna(pos_id) and int(pos_id) != 0 else None
                    fill_price = float(avg_price) if avg_price is not None and not pd.isna(avg_price) and float(avg_price) > 0 else None

                    if status in ("rejected", "cancelled", "canceled", "expired"):
                        return {"status": "rejected", "reason": status}
                    if status == "filled" or filled_qty >= expected_qty * 0.999:
                        return {"status": "filled", "fill_price": fill_price,
                                "filled_qty": filled_qty or expected_qty, "position_id": pos_id}
                    if 0 < filled_qty < expected_qty:
                        last_partial = {"fill_price": fill_price, "filled_qty": filled_qty, "position_id": pos_id}
            except Exception as e:
                logger.debug(f"fill poll error: {e}")
            time.sleep(s.fill_poll_seconds)

        if last_partial:
            return {"status": "partial", **last_partial}
        return {"status": "unknown"}

    def manage_positions(self):
        """
        Position management — runs every scan cycle.
          - Drops trades whose position is gone (SL/TP2 hit, or closed manually)
          - Refreshes unrealized P&L
          - When price reaches TP1, closes `tp1_partial_fraction` of the position
            (the remainder rides to the broker-side TP2 / SL)
        """
        if not self.connected or not self.active_trades:
            return

        try:
            self.tl.get_access_token()
            broker_positions: pd.DataFrame = self.tl.get_all_positions()
        except Exception as e:
            logger.error(f"Position sync error: {e}")
            return

        changed = False
        trades_to_remove = []
        frac = self.config.strategy.tp1_partial_fraction

        for trade in self.active_trades:
            if trade.position_id is None:
                try:
                    if trade.order_id:
                        trade.position_id = self.tl.get_position_id_from_order_id(trade.order_id)
                        changed = True
                except Exception:
                    pass
                if trade.position_id is None:
                    continue

            pos_rows = (broker_positions[broker_positions["id"] == trade.position_id]
                        if not broker_positions.empty else pd.DataFrame())

            if pos_rows.empty:
                exit_info = self._lookup_exit(trade)
                logger.info(f"Position {trade.position_id} ({trade.instrument}) closed "
                            f"{exit_info.get('exit_reason', '')} @ {exit_info.get('exit_price', '?')} "
                            f"— last P&L {trade.pnl:+.2f}")
                self.trade_history.append({**trade.to_dict(), **exit_info,
                                           "exit_time": datetime.now(timezone.utc).isoformat()})
                trades_to_remove.append(trade)
                changed = True
                continue

            pos = pos_rows.iloc[0]
            new_pnl = float(pos.get("unrealizedPl", 0) or 0)
            if abs(new_pnl - trade.pnl) > 1e-9:
                trade.pnl = new_pnl
                changed = True
            current_qty = float(pos["qty"])

            # ── TP1 partial close (bot-managed) ────────────────────────────
            if not trade.tp1_hit and trade.tp1 and trade.tp1 > 0:
                try:
                    iid = self.instrument_ids[trade.instrument]
                    # A long exits at the bid; a short exits at the ask
                    mkt = (self.tl.get_latest_bid_price(iid) if trade.side == "buy"
                           else self.tl.get_latest_asking_price(iid))
                    reached = (mkt >= trade.tp1) if trade.side == "buy" else (mkt <= trade.tp1)
                    if reached:
                        icfg_t = self.config.instruments[trade.instrument]
                        close_qty = round(current_qty * frac, 6)
                        step = icfg_t.lot_step or 0.0
                        if step > 0:
                            close_qty = round(int(close_qty / step) * step, 6)   # floor to step
                        min_lot = icfg_t.min_lot or 0.0
                        remainder = round(current_qty - close_qty, 6)
                        if close_qty <= 0 or (min_lot and (close_qty < min_lot or remainder < min_lot)):
                            # Can't split this position at the broker. Protect the trade instead:
                            # stop to breakeven so TP1 still "banks" something — no loss from here.
                            try:
                                ok = self.tl.modify_position(int(trade.position_id),
                                                             {"stopLoss": float(trade.entry_price), "stopLossType": "absolute"})
                            except Exception as e:
                                ok = False
                                logger.warning(f"breakeven move failed on {trade.instrument}: {e}")
                            logger.info(f"TP1 reached on {trade.instrument} but position ({current_qty}) can't be split "
                                        f"at min lot {min_lot or '?'} — {'stop moved to breakeven' if ok else 'riding to TP2'}")
                            if ok:
                                trade.stop_loss = float(trade.entry_price)
                            trade.tp1_hit = True
                        else:
                            ok = self.tl.close_position(position_id=int(trade.position_id),
                                                        close_quantity=close_qty)
                            if ok:
                                trade.tp1_hit = True
                                logger.info(f"TP1 HIT {trade.instrument} @ {mkt:.2f} — closed {close_qty} "
                                            f"({frac:.0%}), remainder rides to TP2 {trade.tp2:.2f}")
                            else:
                                logger.warning(f"TP1 partial close on {trade.instrument} returned False — will retry")
                        changed = True
                except Exception as e:
                    logger.error(f"TP1 management error on {trade.instrument}: {e}")

        for t in trades_to_remove:
            self.active_trades.remove(t)
        if changed:
            self._persist()

    def _lookup_exit(self, trade: "ActiveTrade") -> dict:
        """
        Find the closing fill(s) for a position in ordersHistory and return
        exit_price (qty-weighted) and a best-effort exit_reason (SL / TP / manual).
        """
        out: dict = {}
        if not trade.position_id:
            return out
        try:
            hist: pd.DataFrame = self.tl.get_all_orders(history=True)
            if hist.empty:
                return out
            closing_side = "sell" if trade.side == "buy" else "buy"
            rows = hist[(hist["positionId"] == int(trade.position_id)) &
                        (hist["side"] == closing_side) &
                        (hist["status"].astype(str).str.lower() == "filled")]
            if rows.empty:
                return out
            qty = rows["filledQty"].astype(float)
            px = rows["avgPrice"].astype(float)
            if qty.sum() > 0:
                out["exit_price"] = round(float((qty * px).sum() / qty.sum()), 2)
            # Infer reason from where the last fill landed relative to SL / TP2
            last_px = float(px.iloc[-1])
            tol = 0.0015 * last_px
            if trade.stop_loss and abs(last_px - trade.stop_loss) <= tol:
                out["exit_reason"] = "(stop loss)"
            elif trade.tp2 and abs(last_px - trade.tp2) <= tol:
                out["exit_reason"] = "(TP2)"
            else:
                out["exit_reason"] = "(manual/other)"
        except Exception as e:
            logger.debug(f"exit lookup failed: {e}")
        return out

    def calculate_stop_loss(self, instrument: str, side: str, entry_price: float,
                            lot_size: Optional[float] = None,
                            risk_dollars: Optional[float] = None) -> float:
        """SL price from the $ risk: distance = dollars / (lots * pip_value).
        Tiered entries pass both a scaled lot AND a scaled $ risk, so the stop
        distance in points is the same as a full-size trade."""
        icfg = self.config.instruments[instrument]
        lots = lot_size or icfg.lot_size
        if icfg.stop_mode == "points":
            sl_points = float(icfg.stop_loss_points)
        else:
            dollars = risk_dollars if risk_dollars is not None else icfg.stop_loss_dollars
            if icfg.pip_value_per_lot <= 0:
                logger.warning(f"pip_value_per_lot is 0 for {instrument} — using 100 point default SL")
                return entry_price - 100 if side == "buy" else entry_price + 100
            sl_points = dollars / (lots * icfg.pip_value_per_lot)
        if side == "buy":
            return round(entry_price - sl_points, 2)
        else:
            return round(entry_price + sl_points, 2)

    def get_status(self) -> dict:
        account = self.get_account_state()
        return {
            "connected": self.connected,
            "trades_today": self.trades_today_count,
            "max_trades": self.config.max_trades_per_day,
            "active_trades": [t.to_dict() for t in self.active_trades],
            "trade_history": self.trade_history[-50:],
            "account": account,
            "account_info": self.account_info,
            "unresolved_instruments": self.unresolved_instruments,
            "instrument_specs": self.instrument_specs,
            "day_start_equity": self.day_start_equity,
            "daily_pnl": (round(float(account.get("equity") or 0) - self.day_start_equity, 2)
                          if self.day_start_equity and account.get("equity") else None),
            "halted_reason": self.halted_reason,
            "market_closed": [n for n, c in self.config.instruments.items()
                              if not self.market_open_for(c)],
        }


# ─── MAIN BOT ────────────────────────────────────────────────────────────────

class TradingBot:
    """Main loop: scan → signal → execute → manage positions."""

    # (resolution, lookback). Sized to comfortably cover BB(20)/EMA(9) + the
    # consolidation window without blowing the broker's QUOTES_HISTORY_BARS limit.
    TF_MAP = {
        "4H": ("4H", "30D"),    # ~180 bars
        "1H": ("1H", "7D"),     # ~168 bars
        "30m": ("30m", "5D"),   # ~240 bars
        "5m":  ("5m", "12H"),   # ~144 bars
        "1m":  ("1m", "3H"),    # ~180 bars
    }

    def __init__(self, config: BotConfig):
        self.config = config
        self.signals = SignalEngine(config)
        self.trades = TradeManager(config)
        self.running = False
        self.scan_results: dict = {}
        self.error_count: int = 0
        self.max_consecutive_errors = 10
        self._wake = threading.Event()   # set by request_rescan() to cut the sleep short

    def request_rescan(self, instruments: Optional[list] = None, reason: str = "settings changed"):
        """Drop cached candles and stale scan output for `instruments` (all if None) and
        wake the loop so the scanner reflects new settings within a second or two."""
        names = list(instruments or self.config.instruments.keys())
        for n, c in self.config.instruments.items():
            if not c.enabled:
                self.scan_results.pop(n, None)
        for n in names:
            if not self.config.instruments[n].enabled:
                continue
            self.trades._candle_cache = {k: v for k, v in self.trades._candle_cache.items() if k[0] != n}
            if n in self.scan_results:
                self.scan_results[n]["overall"] = "RESCANNING…"
                self.scan_results[n]["note"] = reason
        logger.info(f"Rescan requested ({reason}) for {', '.join(names)}")
        self._wake.set()

    def start(self):
        if not self.trades.connect():
            logger.error("Cannot start — connection failed")
            raise ConnectionError("TradeLocker connection failed")
        self.running = True
        self.error_count = 0
        logger.info("Bot started")
        self._run_loop()

    def stop(self):
        self.running = False
        logger.info("Bot stopped")

    def _is_in_session(self) -> bool:
        """DST-aware session check using zoneinfo."""
        now_et = datetime.now(ET)
        hour = now_et.hour
        start = self.config.session_start_hour_et  # 4
        end = self.config.session_end_hour_et      # 3
        # Wraps: active when NOT in [end, start) = [3, 4)
        if start > end:
            return not (end <= hour < start)
        return start <= hour < end

    def _run_loop(self):
        while self.running:
            try:
                if not self._is_in_session():
                    time.sleep(60)
                    continue

                self.trades.maybe_roll_day()
                # Manage existing positions EVERY cycle (even when halted)
                self.trades.manage_positions()

                # Kill-switch check
                halted = self.trades.check_daily_loss(self.trades.get_account_state())

                # Scan for new entries
                if not halted and self.trades.trades_today_count < self.config.max_trades_per_day:
                    for instrument, icfg_i in self.config.instruments.items():
                        if not icfg_i.enabled:
                            self.scan_results.pop(instrument, None)
                            continue
                        self._scan_instrument(instrument)
                else:
                    # Keep the dashboard honest about why nothing is being scanned
                    why = self.trades.halted_reason or "Max trades for today reached"
                    for instrument in [k for k, v in self.config.instruments.items() if v.enabled]:
                        self.scan_results[instrument] = {
                            "instrument": instrument,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "price": self.scan_results.get(instrument, {}).get("price", 0),
                            "4h": {"status": "PAUSED", "bias": None},
                            "30m": {"status": "PAUSED", "confirmed": False},
                            "5m": {"status": "PAUSED", "triggered": False, "breakout_level": None},
                            "1m": {"status": "PAUSED", "confirmed": False},
                            "overall": "PAUSED", "note": why,
                        }

                self.error_count = 0
                self._wake.wait(self.config.scan_interval_seconds)
                self._wake.clear()

            except KeyboardInterrupt:
                self.stop()
                break
            except Exception as e:
                self.error_count += 1
                msg = str(e)
                if "Cannot fetch or refresh authentication tokens" in msg or "refresh token" in msg.lower():
                    self.trades.halted_reason = ("TradeLocker session expired — paste fresh access/refresh "
                                                 "tokens in Settings and restart the bot")
                    logger.critical(self.trades.halted_reason)
                    self.stop()
                    break
                logger.error(f"Loop error ({self.error_count}/{self.max_consecutive_errors}): {msg}")
                if self.error_count >= self.max_consecutive_errors:
                    logger.critical("Too many consecutive errors — stopping bot")
                    self.stop()
                    break
                time.sleep(30)

    def _scan_instrument(self, instrument: str):
        """Full MTF scan — always fetches ALL timeframes for dashboard display."""
        scan = {
            "instrument": instrument,
            "broker_symbol": self.config.instruments[instrument].broker_symbol or instrument,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "price": 0,
            "4h": {"status": "NO DATA", "bias": None},
            "30m": {"status": "NO DATA", "confirmed": False},
            "5m": {"status": "NO DATA", "triggered": False, "breakout_level": None},
            "1m": {"status": "NO DATA", "confirmed": False},
            "overall": "SCANNING",
        }

        # Instrument not offered by the broker → say so, don't spin
        if instrument in self.trades.unresolved_instruments:
            scan["overall"] = "UNAVAILABLE"
            scan["note"] = self.trades.unresolved_instruments[instrument]
            for k in ("4h", "30m", "5m", "1m"):
                scan[k]["status"] = "UNAVAILABLE"
            self.scan_results[instrument] = scan
            return

        # Market closed for this instrument (indices on the weekend)
        icfg = self.config.instruments[instrument]
        if not self.trades.market_open_for(icfg):
            scan["overall"] = "MARKET CLOSED"
            scan["note"] = "Index CFDs are closed Fri 5pm – Sun 6pm ET"
            scan["price"] = self.scan_results.get(instrument, {}).get("price", 0)
            for k in ("4h", "30m", "5m", "1m"):
                scan[k]["status"] = "MARKET CLOSED"
            self.scan_results[instrument] = scan
            return

        # ─── 4H (current price matters here, so include the forming bar) ──
        tf_4h = self.trades.get_candles(instrument, *self.TF_MAP["4H"], completed_only=False)
        if tf_4h and tf_4h.valid():
            scan["price"] = round(tf_4h.price, 2)
            h4 = self.signals.check_4h_bias(tf_4h, instrument)
            scan["4h"] = h4
        else:
            scan["note"] = "No 4H candle data returned — check the log for rate-limit or symbol errors"
            self.scan_results[instrument] = scan
            return

        # ─── 1H (only when the bias mode uses it) ────────────────────────
        h1 = None
        if self.config.strategy.bias_mode in ("1h", "tiered"):
            tf_1h = self.trades.get_candles(instrument, *self.TF_MAP["1H"], completed_only=False)
            if tf_1h and tf_1h.valid():
                h1 = self.signals.check_4h_bias(tf_1h, instrument)   # same rules, 1H data
                scan["1h"] = h1
        resolved = self.signals.resolve_bias(scan["4h"], h1)
        scan["bias"] = resolved
        bias = resolved["bias"]
        size_mult = resolved["size_mult"]

        # ─── 1H confirmation (the chain: 4H bias → 1H → 30m) ─────────────
        need_1h = self.config.strategy.require_1h_confirmation and self.config.strategy.bias_mode != "1h"
        scan["1h_confirm"] = {"confirmed": not need_1h,
                              "status": "not required" if self.config.strategy.bias_mode != "1h" else "not required (1H is the bias timeframe)",
                              "details": {}}
        if need_1h:
            tf_1hc = self.trades.get_candles(instrument, *self.TF_MAP["1H"])
            if tf_1hc and tf_1hc.valid():
                if bias:
                    scan["1h_confirm"] = self.signals.check_30m_confirmation(tf_1hc, bias, instrument, "1H")
                else:
                    scan["1h_confirm"] = {"confirmed": False, "status": "WAITING — no bias", "details": {}}
            else:
                scan["1h_confirm"] = {"confirmed": False, "status": "NO DATA", "details": {}}
        h1_ok = scan["1h_confirm"]["confirmed"]

        # ─── 30m (always fetch) ──────────────────────────────────────────
        tf_30m = self.trades.get_candles(instrument, *self.TF_MAP["30m"])
        if tf_30m and tf_30m.valid():
            if bias and h1_ok:
                m30 = self.signals.check_30m_confirmation(tf_30m, bias, instrument, "30m")
            elif bias:
                m30 = {"confirmed": False, "status": "WAITING — 1H not confirmed", "details": {}}
            else:
                m30 = {"confirmed": False, "status": "WAITING — no bias", "details": {}}
            scan["30m"] = m30
        else:
            scan["30m"] = {"confirmed": False, "status": "NO DATA", "details": {}}

        # ─── 5m (always fetch) ───────────────────────────────────────────
        tf_5m = self.trades.get_candles(instrument, *self.TF_MAP["5m"])
        w = self.config.strategy.consolidation_window
        if tf_5m and len(tf_5m.closes) >= w + 1:
            if bias and scan["30m"].get("confirmed"):
                m5 = self.signals.check_5m_trigger(tf_5m, bias)
            else:
                # Still show range info even when not confirmed
                price_5 = float(tf_5m.closes[-1])
                rh = float(np.max(tf_5m.highs[-(w + 1):-1]))
                rl = float(np.min(tf_5m.lows[-(w + 1):-1]))
                m5 = {
                    "triggered": False, "breakout_level": None,
                    "status": f"WAITING — Range: {rl:.2f}–{rh:.2f} ({round(rh-rl,1)}p)",
                    "details": {
                        "price": round(price_5, 2), "range_high": round(rh, 2),
                        "range_low": round(rl, 2), "range_size": round(rh - rl, 1),
                        "inside_range": rl <= price_5 <= rh,
                        "dist_above_range": round(price_5 - rh, 1),
                        "dist_below_range": round(rl - price_5, 1),
                    }
                }
            scan["5m"] = m5

        # ─── 1m (always fetch) ───────────────────────────────────────────
        tf_1m = self.trades.get_candles(instrument, *self.TF_MAP["1m"])
        breakout = scan["5m"].get("breakout_level")
        if tf_1m and len(tf_1m.closes) >= 2:
            if bias and scan["30m"].get("confirmed") and scan["5m"].get("triggered") and breakout:
                m1 = self.signals.check_1m_entry(tf_1m, bias, breakout)
            else:
                price_1 = float(tf_1m.closes[-1])
                prev_1 = float(tf_1m.closes[-2])
                m1 = {
                    "confirmed": False,
                    "status": "WAITING — no 5m breakout" if not scan["5m"].get("triggered") else "WAITING",
                    "details": {"price": round(price_1, 2), "candle": "BULLISH" if price_1 > prev_1 else "BEARISH"},
                }
            scan["1m"] = m1

        # ─── OVERALL STATUS ──────────────────────────────────────────────
        if scan["1m"].get("confirmed"):
            scan["overall"] = "EXECUTING"
        elif scan["5m"].get("triggered"):
            scan["overall"] = "TRIGGER — watching 1m"
        elif scan["30m"].get("confirmed"):
            scan["overall"] = "CONFIRMED — watching 5m"
        elif bias and scan["1h_confirm"].get("confirmed"):
            scan["overall"] = f"BIAS {bias} — 1H ok, watching 30m"
        elif bias:
            scan["overall"] = f"BIAS {bias} — watching 1H"
        elif resolved.get("tier") == "CONFLICT":
            scan["overall"] = "CONFLICT — 4H vs 1H"
        else:
            scan["overall"] = "SCANNING"

        # ─── EXECUTE IF ALL CONFIRMED ─────────────────────────────────────
        if scan["1m"].get("confirmed") and bias and tf_30m:
            side = "buy" if bias == "LONG" else "sell"
            entry_price = float(tf_1m.closes[-1])

            raw_lot = round(icfg.lot_size * size_mult, 6)
            lot = self.trades.snap_lot(icfg, raw_lot)
            if lot <= 0:
                scan["note"] = f"Tier size ×{size_mult:g} gives {raw_lot} lots — nothing to send, skipped"
                self.scan_results[instrument] = scan
                return
            if abs(lot - raw_lot) > 1e-9:
                scan["size_note"] = (f"tier ×{size_mult:g} = {raw_lot} lots, snapped to broker minimum/step → {lot}")
            sl = self.trades.calculate_stop_loss(instrument, side, entry_price, lot_size=lot,
                                                 risk_dollars=icfg.stop_loss_dollars * size_mult)
            scan["risk_dollars"] = round(abs(entry_price - sl) * lot * icfg.pip_value_per_lot, 2)
            tp1 = float(tf_30m.bb_middle[-1]) if not np.isnan(tf_30m.bb_middle[-1]) else entry_price

            if side == "buy":
                tp2_bb = float(tf_30m.bb_upper[-1]) if not np.isnan(tf_30m.bb_upper[-1]) else tp1
            else:
                tp2_bb = float(tf_30m.bb_lower[-1]) if not np.isnan(tf_30m.bb_lower[-1]) else tp1

            tp2_vwap = float(tf_30m.vwap[-1]) if (len(tf_30m.vwap) > 0 and not np.isnan(tf_30m.vwap[-1])) else tp2_bb

            # Pick whichever TP2 target is closer to entry
            if side == "buy":
                tp2 = min(tp2_bb, tp2_vwap) if tp2_vwap > entry_price else tp2_bb
            else:
                tp2 = max(tp2_bb, tp2_vwap) if tp2_vwap < entry_price else tp2_bb

            # ── Target sanity: both targets must sit on the profitable side ──
            favorable = (lambda p: p > entry_price) if side == "buy" else (lambda p: p < entry_price)
            if not favorable(tp2):
                scan["note"] = (f"Setup valid but no room to TP2 ({tp2:.2f} vs entry {entry_price:.2f}) "
                                "— skipped")
                logger.info(f"{instrument}: {scan['note']}")
                self.scan_results[instrument] = scan
                return
            if not favorable(tp1):
                # Middle BB already behind price: no partial, ride the whole position to TP2
                logger.info(f"{instrument}: TP1 {tp1:.2f} not beyond entry {entry_price:.2f} — "
                            "no partial, full size to TP2")
                tp1 = 0.0
            # Refuse absurdly wide stops (lot size too small for the $ risk)
            risk = abs(entry_price - sl)
            cap = self.config.max_stop_pct_of_price
            if cap > 0 and risk > entry_price * cap / 100.0:
                scan["note"] = (f"Stop would be {risk:,.0f}p away ({risk/entry_price*100:.1f}% of price, cap {cap}%) "
                                f"— ${icfg.stop_loss_dollars:.0f} risk at {icfg.lot_size} lots is too wide. "
                                "Raise lot size or lower the $ stop in Settings. Skipped.")
                logger.warning(f"{instrument}: {scan['note']}")
                self.scan_results[instrument] = scan
                return
            # Require a sensible reward relative to the stop
            reward = abs(tp2 - entry_price)
            mrr = self.config.strategy.min_reward_risk
            if risk > 0 and mrr > 0 and reward < risk * mrr:
                scan["note"] = (f"Reward {reward:.1f}p < {mrr:g}× risk {risk:.1f}p to TP2 — skipped")
                logger.info(f"{instrument}: {scan['note']}")
                self.scan_results[instrument] = scan
                return

            # Can the account actually carry this position?
            aff = self.trades.affordability(instrument, lot, entry_price)
            scan["affordability"] = aff
            if not aff["ok"]:
                scan["note"] = "Balance check failed: " + aff.get("reason", "insufficient funds") + ". Skipped."
                logger.warning(f"{instrument}: {scan['note']}")
                self.scan_results[instrument] = scan
                return

            logger.info(f"{instrument}: entry tier {resolved.get('tier')} → {lot} lots")
            self.trades.execute_trade(
                instrument=instrument, side=side, lot_size=lot,
                entry_price=entry_price, stop_loss=sl, tp1=tp1, tp2=tp2,
            )

        self.scan_results[instrument] = scan

    def get_chart_data(self, instrument: str, resolution: str, bars: int = 120) -> Optional[dict]:
        """Candles + indicators for the popup chart. Served from the engine's cache when fresh."""
        res_map = {"4H": "4H", "1H": "1H", "30m": "30m", "5m": "5m", "1m": "1m"}
        if resolution not in res_map or instrument not in self.config.instruments:
            return None
        lookback = dict(self.TF_MAP.values()).get(resolution) or self.TF_MAP.get(resolution, (None, "2D"))[1]
        tf = self.trades.get_candles(instrument, resolution, lookback, completed_only=False)
        if not tf or len(tf.closes) < 5:
            return None
        n = min(bars, len(tf.closes))
        sl = slice(len(tf.closes) - n, len(tf.closes))
        f = lambda a: [None if (x is None or (isinstance(x, float) and np.isnan(x))) else round(float(x), 4) for x in a[sl]]
        out = {
            "instrument": instrument, "resolution": resolution,
            "t": [int(x) for x in tf.timestamps[sl]],
            "o": f(tf.opens), "h": f(tf.highs), "l": f(tf.lows), "c": f(tf.closes),
            "ema9": f(tf.ema9), "bb_upper": f(tf.bb_upper), "bb_middle": f(tf.bb_middle), "bb_lower": f(tf.bb_lower),
            "vwap": f(tf.vwap) if len(tf.vwap) else [],
            "key_levels": self.config.key_levels.get(instrument, {"support": [], "resistance": []}),
        }
        w = self.config.strategy.consolidation_window
        if resolution == "5m" and len(tf.closes) >= w + 1:
            out["consolidation"] = {"high": round(float(np.max(tf.highs[-(w + 1):-1])), 4),
                                    "low": round(float(np.min(tf.lows[-(w + 1):-1])), 4), "bars": w}
        return out

    def suggest_key_levels(self, instrument: str, left: int = 5, right: int = 5, max_each: int = 8) -> dict:
        """Fractal swing highs/lows on the 4H, nearest to current price first. Proposals only."""
        tf = self.trades.get_candles(instrument, "4H", "120D", completed_only=True)
        if not tf or len(tf.closes) < left + right + 5:
            return {"support": [], "resistance": [], "note": "not enough 4H history"}
        h, l = tf.highs, tf.lows
        px = float(tf.closes[-1])
        sup, res = set(), set()
        for i in range(left, len(h) - right):
            if h[i] == max(h[i - left:i + right + 1]):
                res.add(round(float(h[i]), 2))
            if l[i] == min(l[i - left:i + right + 1]):
                sup.add(round(float(l[i]), 2))
        have = self.config.key_levels.get(instrument, {"support": [], "resistance": []})
        tol = px * 0.001
        sup = [v for v in sup if v < px and not any(abs(v - x) < tol for x in have["support"])]
        res = [v for v in res if v > px and not any(abs(v - x) < tol for x in have["resistance"])]
        sup.sort(key=lambda v: px - v); res.sort(key=lambda v: v - px)
        return {"support": sup[:max_each], "resistance": res[:max_each], "price": round(px, 2),
                "note": f"4H swing lows/highs over ~120 days, {left}/{right}-bar fractals, nearest to price first"}

    def get_dashboard_data(self) -> dict:
        return {
            "running": self.running,
            "session_active": self._is_in_session(),
            "scan_results": self.scan_results,
            "trade_status": self.trades.get_status(),
            "config": {
                "instruments": {k: asdict(v) for k, v in self.config.instruments.items()},
                "max_trades_per_day": self.config.max_trades_per_day,
                "session": f"{self.config.session_start_hour_et}:00 AM – {self.config.session_end_hour_et}:00 AM ET",
                "strategy": asdict(self.config.strategy),
            },
            "key_levels": self.config.key_levels,
        }
