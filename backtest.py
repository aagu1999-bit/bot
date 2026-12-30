"""
Backtester — replays the live strategy (same SignalEngine, same config) over
historical TradeLocker candles.

Design notes
- Decisions are made on COMPLETED bars, exactly like the live bot:
    4H bias uses the latest completed 4H bands + the current price
    30m confirm / 5m breakout use the last completed bar of each timeframe
    1m entry = a completed 1m close beyond the 5m breakout level
- Entry fills at the NEXT 1m open plus half the spread. SL / TP are checked
  against each subsequent 1m bar's high/low (conservative: if both SL and TP
  are touched in the same bar, the stop is assumed to hit first).
- Exits replicate the live management: 50% (configurable) closed at TP1, the
  remainder at TP2 or the stop. One open position per instrument. Daily trade
  cap, daily loss kill-switch, session hours and weekend rules all apply.
- Key levels: if the user has none saved for an instrument, swing highs/lows
  on the 4H (fractal pivots) are used and the report says so.
- Costs: spread (points) and commission ($ per lot per side) are configurable.
"""

from __future__ import annotations

import math
import time
import json
import logging
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from bot_engine import (
    BotConfig, SignalEngine, TFData, TradeManager, ET, calc_bb,
)

logger = logging.getLogger("Backtest")
CACHE_DIR = Path("bt_cache")
RES_MS = {"1m": 60_000, "5m": 300_000, "30m": 1_800_000, "1H": 3_600_000, "4H": 14_400_000}


# ─── DATA ────────────────────────────────────────────────────────────────────

def fetch_history(tm: TradeManager, instrument: str, resolution: str,
                  days: int, progress=None) -> pd.DataFrame:
    """
    Pull `days` of candles in chunks that respect the broker's per-request bar
    limit; cache to disk so re-runs are instant.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    # Cache as pickle: needs no optional engine (pyarrow isn't always installed on Replit).
    cache = CACHE_DIR / f"{instrument}_{resolution}_{days}d.pkl"
    if cache.exists() and (time.time() - cache.stat().st_mtime) < 6 * 3600:
        try:
            return pd.read_pickle(cache)
        except Exception:
            cache.unlink(missing_ok=True)

    iid = tm.instrument_ids[instrument]
    try:
        max_rows = int(tm.tl.max_price_history_rows())
    except Exception:
        max_rows = 5000
    step_ms = RES_MS[resolution]
    chunk_ms = int(step_ms * max(100, max_rows - 50))
    end = int(time.time() * 1000)
    start = end - days * 86_400_000
    frames = []
    t0 = start
    n_chunks = math.ceil((end - start) / chunk_ms)
    i = 0
    while t0 < end:
        t1 = min(t0 + chunk_ms, end)
        try:
            tm.tl.get_access_token()
            df = tm.tl.get_price_history(instrument_id=iid, resolution=resolution,
                                         start_timestamp=t0, end_timestamp=t1)
            if df is not None and not df.empty:
                frames.append(df)
        except Exception as e:
            logger.warning(f"{instrument} {resolution} chunk {i+1}/{n_chunks} failed: {e}")
            time.sleep(2)
        i += 1
        if progress:
            progress(f"{instrument} {resolution}: {i}/{n_chunks} chunks")
        t0 = t1
        time.sleep(0.25)   # be gentle with the rate limit
    if not frames:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c", "v"])
    out = (pd.concat(frames).drop_duplicates("t").sort_values("t").reset_index(drop=True))
    for c in ("t", "o", "h", "l", "c", "v"):
        out[c] = out[c].astype(float)
    try:
        out.to_pickle(cache)
    except Exception as e:   # caching is a convenience, never a reason to fail
        logger.warning(f"could not cache {instrument} {resolution}: {e}")
    return out


def tf_from_df(df: pd.DataFrame, strategy) -> TFData:
    tf = TFData(timestamps=df["t"].values, opens=df["o"].values, highs=df["h"].values,
                lows=df["l"].values, closes=df["c"].values, volumes=df["v"].values)
    tf.compute(strategy)
    return tf


def slice_tf(full: TFData, upto_idx: int, lookback: int = 120) -> TFData:
    """A TFData view ending at (and including) bar `upto_idx`."""
    a = max(0, upto_idx - lookback + 1)
    b = upto_idx + 1
    t = TFData(timestamps=full.timestamps[a:b], opens=full.opens[a:b], highs=full.highs[a:b],
               lows=full.lows[a:b], closes=full.closes[a:b], volumes=full.volumes[a:b])
    t.ema9 = full.ema9[a:b]; t.bb_upper = full.bb_upper[a:b]
    t.bb_middle = full.bb_middle[a:b]; t.bb_lower = full.bb_lower[a:b]; t.vwap = full.vwap[a:b]
    return t


def auto_key_levels(df4h: pd.DataFrame, left: int = 5, right: int = 5) -> dict:
    """Fractal swing highs/lows on the 4H as stand-in key levels."""
    h, l = df4h["h"].values, df4h["l"].values
    sup, res = [], []
    for i in range(left, len(h) - right):
        if h[i] == max(h[i - left:i + right + 1]):
            res.append(round(float(h[i]), 2))
        if l[i] == min(l[i - left:i + right + 1]):
            sup.append(round(float(l[i]), 2))
    return {"support": sorted(set(sup)), "resistance": sorted(set(res))}


# ─── SIMULATION ──────────────────────────────────────────────────────────────

@dataclass
class SimTrade:
    instrument: str
    side: str
    entry_time: str
    entry_price: float
    lots: float
    stop_loss: float
    tp1: float
    tp2: float
    exit_time: str = ""
    exit_price: float = 0.0
    exit_reason: str = ""
    tp1_hit: bool = False
    pnl: float = 0.0
    bars_held: int = 0
    tier: str = ""


@dataclass
class BacktestParams:
    instruments: list[str]
    days: int = 90
    starting_equity: float = 1000.0
    spread_points: dict = field(default_factory=dict)     # per instrument
    commission_per_lot: float = 0.0                        # $ per lot per side
    use_auto_levels_if_missing: bool = True
    bias_mode: str = ""                                    # "", "4h", "1h", "tiered" — "" = use saved setting


class Backtester:
    def __init__(self, config: BotConfig, tm: TradeManager):
        self.config = config
        self.tm = tm
        self.signals = SignalEngine(config)
        self.status: dict = {"state": "idle", "progress": "", "result": None, "error": None}
        self._thread: Optional[threading.Thread] = None

    # ── public ───────────────────────────────────────────────────────────────
    def start(self, params: BacktestParams) -> bool:
        if self._thread and self._thread.is_alive():
            return False
        self.status = {"state": "running", "progress": "starting", "result": None, "error": None,
                       "started": datetime.now(timezone.utc).isoformat()}
        self._thread = threading.Thread(target=self._run_safe, args=(params,), daemon=True)
        self._thread.start()
        return True

    def _run_safe(self, params):
        try:
            self.status["result"] = self.run(params)
            self.status["state"] = "done"
        except Exception as e:
            logger.exception("backtest failed")
            self.status["state"] = "error"
            self.status["error"] = str(e)

    def _prog(self, msg):
        self.status["progress"] = msg

    # ── core ─────────────────────────────────────────────────────────────────
    def run(self, p: BacktestParams) -> dict:
        self.funnel: dict = {}
        strategy = self.config.strategy
        saved_mode = strategy.bias_mode
        if p.bias_mode in ("4h", "1h", "tiered"):
            strategy.bias_mode = p.bias_mode
        all_trades: list[SimTrade] = []
        per_instrument: dict = {}
        notes: list[str] = []

        for inst in p.instruments:
            if not self.config.instruments[inst].enabled:
                notes.append(f"{inst}: disabled in Settings — skipped"); continue
            if inst not in self.tm.instrument_ids:
                notes.append(f"{inst}: not available at broker — skipped")
                continue
            icfg = self.config.instruments[inst]
            self._prog(f"{inst}: loading candles")
            d1 = fetch_history(self.tm, inst, "1m", p.days, self._prog)
            d5 = fetch_history(self.tm, inst, "5m", p.days + 2, self._prog)
            d30 = fetch_history(self.tm, inst, "30m", p.days + 10, self._prog)
            d4 = fetch_history(self.tm, inst, "4H", p.days + 60, self._prog)
            d1h = fetch_history(self.tm, inst, "1H", p.days + 20, self._prog) if (strategy.bias_mode in ("1h", "tiered") or (strategy.require_1h_confirmation and strategy.bias_mode != "1h")) else None
            if len(d1) < 500 or len(d5) < 100 or len(d30) < 50 or len(d4) < 30:
                notes.append(f"{inst}: not enough history returned "
                             f"(1m={len(d1)}, 5m={len(d5)}, 30m={len(d30)}, 4H={len(d4)}) — skipped")
                continue

            # key levels: user's if present, else auto
            kl = self.config.key_levels.get(inst, {"support": [], "resistance": []})
            if not (kl["support"] or kl["resistance"]) and p.use_auto_levels_if_missing:
                kl = auto_key_levels(d4)
                notes.append(f"{inst}: no saved key levels — used {len(kl['support'])} auto swing-lows / "
                             f"{len(kl['resistance'])} swing-highs from the 4H as stand-ins")
            saved_kl = self.config.key_levels.get(inst)
            self.config.key_levels[inst] = kl

            self._prog(f"{inst}: computing indicators")
            f1, f5, f30, f4 = (tf_from_df(d1, strategy), tf_from_df(d5, strategy),
                               tf_from_df(d30, strategy), tf_from_df(d4, strategy))
            f1h = tf_from_df(d1h, strategy) if d1h is not None and len(d1h) > 30 else None
            t1, t5, t30, t4 = f1.timestamps, f5.timestamps, f30.timestamps, f4.timestamps
            spread = float(p.spread_points.get(inst, 0.0))

            trades = self._simulate(inst, icfg, spread, p, f1, f5, f30, f4, t1, t5, t30, t4, f1h)
            all_trades.extend(trades)
            per_instrument[inst] = self._stats(trades, p.starting_equity)
            if saved_kl is not None:
                self.config.key_levels[inst] = saved_kl   # restore user's levels

        all_trades.sort(key=lambda t: t.entry_time)
        # equity curve across all instruments (sequential by exit time)
        eq, curve = p.starting_equity, []
        for t in sorted(all_trades, key=lambda t: t.exit_time or t.entry_time):
            eq += t.pnl
            curve.append({"t": t.exit_time or t.entry_time, "equity": round(eq, 2)})
        summary = self._stats(all_trades, p.starting_equity)
        summary["ending_equity"] = round(p.starting_equity + sum(t.pnl for t in all_trades), 2)
        summary["bias_mode"] = strategy.bias_mode
        strategy.bias_mode = saved_mode
        return {
            "params": asdict(p), "summary": summary, "per_instrument": per_instrument,
            "equity_curve": curve, "trades": [asdict(t) for t in all_trades][-500:],
            "notes": notes, "funnel": self.funnel, "diagnosis": self._diagnose(),
            "finished": datetime.now(timezone.utc).isoformat(),
        }

    def _diagnose(self) -> list[str]:
        """Plain-English reasons when the funnel narrows to nothing."""
        out = []
        for inst, F in self.funnel.items():
            cap = self.config.max_stop_pct_of_price
            ex = F.get("sl_points_example")
            if F["entered"] == 0:
                if F["skip_stop_cap"] > 0 and ex:
                    out.append(f"{inst}: {F['skip_stop_cap']} valid signal(s) were SKIPPED because the stop was too wide — "
                               f"{ex['points']:,} points ({ex['pct_of_price']}% of price) at {ex['lots']} lots, cap is {cap}%. "
                               f"Fix in Settings: raise lot size, lower the $ stop, or switch stop sizing to 'Fixed points'.")
                elif F["skip_reward_risk"] > 0:
                    out.append(f"{inst}: {F['skip_reward_risk']} signal(s) skipped because TP2 was closer than "
                               f"{self.config.strategy.min_reward_risk:g}× the stop distance — the stop is too wide for the targets.")
                elif F["bias"] == 0:
                    out.append(f"{inst}: the bias stage never fired — price was never within {self.config.instruments[inst].key_level_proximity_pips:g} pts "
                               f"of a key level or {self.config.instruments[inst].bb_extension_pips:g} pts beyond the 4H band. Check your key levels / proximity.")
                elif F["1h_confirmed"] == 0:
                    out.append(f"{inst}: bias fired {F['bias']}× but the 1H confirmation never passed. Try a larger 1H/30m tolerance for {inst}, or turn 1H confirmation off to compare.")
                elif F["30m_confirmed"] == 0:
                    out.append(f"{inst}: 1H passed {F['1h_confirmed']}× but the 30m confirmation never did — widen the 30m tolerance for {inst}.")
                elif F["5m_triggered"] == 0:
                    out.append(f"{inst}: 30m confirmed {F['30m_confirmed']}× but no 5m breakout of a {self.config.strategy.consolidation_window}-candle range followed.")
                elif F["1m_confirmed"] == 0:
                    out.append(f"{inst}: {F['5m_triggered']} breakout(s) armed but no 1m close beyond the breakout level within the window.")
                elif F["skip_target_behind"] > 0:
                    out.append(f"{inst}: {F['skip_target_behind']} signal(s) skipped because TP2 was behind the entry price (band already crossed).")
        return out

    def _simulate(self, inst, icfg, spread, p, f1, f5, f30, f4, t1, t5, t30, t4, f1h=None) -> list[SimTrade]:
        t1h = f1h.timestamps if f1h is not None else None
        RES_1H = 3_600_000
        s = self.config.strategy
        w = s.consolidation_window
        trades: list[SimTrade] = []
        open_trade: Optional[SimTrade] = None
        day_key, day_count, day_start_eq, halted = None, 0, p.starting_equity, False
        equity = p.starting_equity
        pip = icfg.pip_value_per_lot if icfg.pip_value_per_lot > 0 else 1.0
        lot = icfg.lot_size
        n = len(t1)
        last_scan_5m_idx = -1
        pending = None  # (side, breakout_level, tp1, tp2) armed from the 5m trigger
        F = self.funnel.setdefault(inst, {"5m_bars_in_session": 0, "bias": 0, "1h_confirmed": 0, "30m_confirmed": 0,
                                           "5m_triggered": 0, "1m_confirmed": 0, "entered": 0,
                                           "skip_stop_cap": 0, "skip_reward_risk": 0, "skip_target_behind": 0,
                                           "skip_daily_cap": 0, "skip_lot": 0, "bias_conflict": 0,
                                           "sl_points_example": None})

        for i in range(60, n - 1):
            ts = t1[i]
            dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).astimezone(ET)

            # new ET day → reset counters
            dk = dt.date().isoformat()
            if dk != day_key:
                day_key, day_count, day_start_eq, halted = dk, 0, equity, False

            # ── manage open position on this 1m bar ───────────────────────
            if open_trade:
                hi, lo = f1.highs[i], f1.lows[i]
                open_trade.bars_held += 1
                exit_px, reason = None, ""
                if open_trade.side == "buy":
                    if lo <= open_trade.stop_loss:
                        exit_px, reason = open_trade.stop_loss, "stop"
                    else:
                        if not open_trade.tp1_hit and open_trade.tp1 and hi >= open_trade.tp1:
                            frac = s.tp1_partial_fraction
                            pnl1 = (open_trade.tp1 - open_trade.entry_price) * open_trade.lots * frac * pip
                            open_trade.pnl += pnl1; open_trade.tp1_hit = True
                        if hi >= open_trade.tp2:
                            exit_px, reason = open_trade.tp2, "tp2"
                else:
                    if hi >= open_trade.stop_loss:
                        exit_px, reason = open_trade.stop_loss, "stop"
                    else:
                        if not open_trade.tp1_hit and open_trade.tp1 and lo <= open_trade.tp1:
                            frac = s.tp1_partial_fraction
                            pnl1 = (open_trade.entry_price - open_trade.tp1) * open_trade.lots * frac * pip
                            open_trade.pnl += pnl1; open_trade.tp1_hit = True
                        if lo <= open_trade.tp2:
                            exit_px, reason = open_trade.tp2, "tp2"
                if exit_px is not None:
                    remaining = open_trade.lots * (1 - s.tp1_partial_fraction) if open_trade.tp1_hit else open_trade.lots
                    sign = 1 if open_trade.side == "buy" else -1
                    open_trade.pnl += sign * (exit_px - open_trade.entry_price) * remaining * pip
                    open_trade.pnl -= p.commission_per_lot * open_trade.lots * 2
                    open_trade.pnl = round(open_trade.pnl, 2)
                    open_trade.exit_price = exit_px
                    open_trade.exit_reason = reason + (" (after TP1)" if open_trade.tp1_hit and reason == "stop" else "")
                    open_trade.exit_time = dt.isoformat()
                    equity += open_trade.pnl
                    trades.append(open_trade)
                    open_trade = None
                    if self.config.max_daily_loss_dollars > 0 and (day_start_eq - equity) >= self.config.max_daily_loss_dollars:
                        halted = True
                continue  # one position at a time; no new entry on an exit bar

            # ── gates ──────────────────────────────────────────────────────
            if halted or day_count >= self.config.max_trades_per_day:
                F["skip_daily_cap"] += 1
                continue
            hour = dt.hour
            st, en = self.config.session_start_hour_et, self.config.session_end_hour_et
            in_session = (not (en <= hour < st)) if st > en else (st <= hour < en)
            if not in_session:
                continue
            if not icfg.trades_weekends:
                wd = dt.weekday()
                if wd == 5 or (wd == 4 and hour >= 17) or (wd == 6 and hour < 18):
                    continue

            # ── higher-timeframe context as of this 1m close ───────────────
            i4 = int(np.searchsorted(t4, ts - RES_MS["4H"], side="right")) - 1   # last COMPLETED 4H
            i30 = int(np.searchsorted(t30, ts - RES_MS["30m"], side="right")) - 1
            i5 = int(np.searchsorted(t5, ts - RES_MS["5m"], side="right")) - 1
            if i4 < 25 or i30 < 25 or i5 < w + 1:
                continue

            # only re-evaluate the 5m trigger when a new 5m bar has completed
            if i5 != last_scan_5m_idx:
                last_scan_5m_idx = i5
                pending = None
                F["5m_bars_in_session"] += 1
                tf4 = slice_tf(f4, i4, 60)
                # live bot's 4H bias uses the current price → substitute this 1m close
                tf4.closes = np.append(tf4.closes[:-1], f1.closes[i])
                h4 = self.signals.check_4h_bias(tf4, inst)
                h1 = None
                if f1h is not None and s.bias_mode in ("1h", "tiered"):
                    i1h = int(np.searchsorted(t1h, ts - RES_1H, side="right")) - 1
                    if i1h >= 25:
                        tf1h = slice_tf(f1h, i1h, 60)
                        tf1h.closes = np.append(tf1h.closes[:-1], f1.closes[i])
                        h1 = self.signals.check_4h_bias(tf1h, inst)
                resolved = self.signals.resolve_bias(h4, h1)
                bias = resolved["bias"]
                size_mult = resolved["size_mult"]
                tier = resolved.get("tier")
                if tier == "CONFLICT":
                    F["bias_conflict"] += 1
                if bias:
                    F["bias"] += 1
                h1_ok = True
                if bias and s.require_1h_confirmation and s.bias_mode != "1h" and f1h is not None:
                    i1h = int(np.searchsorted(t1h, ts - RES_1H, side="right")) - 1
                    h1_ok = i1h >= 25 and self.signals.check_30m_confirmation(slice_tf(f1h, i1h, 60), bias, inst, "1H")["confirmed"]
                if bias and h1_ok:
                    F["1h_confirmed"] += 1
                    m30 = self.signals.check_30m_confirmation(slice_tf(f30, i30, 60), bias, inst, "30m")
                    if m30["confirmed"]:
                        F["30m_confirmed"] += 1
                        m5 = self.signals.check_5m_trigger(slice_tf(f5, i5, w + 2), bias)
                        if m5["triggered"]:
                            F["5m_triggered"] += 1
                            tf30 = slice_tf(f30, i30, 60)
                            tp1 = float(tf30.bb_middle[-1])
                            if bias == "LONG":
                                tp2_bb = float(tf30.bb_upper[-1])
                            else:
                                tp2_bb = float(tf30.bb_lower[-1])
                            tp2_v = float(tf30.vwap[-1]) if len(tf30.vwap) and not np.isnan(tf30.vwap[-1]) else tp2_bb
                            pending = (bias, float(m5["breakout_level"]), tp1, tp2_bb, tp2_v, size_mult, tier)

            if not pending:
                continue
            bias, lvl, tp1, tp2_bb, tp2_v, size_mult, tier = pending
            m1 = self.signals.check_1m_entry(slice_tf(f1, i, 3), bias, lvl)
            if not m1["confirmed"]:
                continue
            F["1m_confirmed"] += 1

            # ── enter at next 1m open (+ half spread) ─────────────────────
            side = "buy" if bias == "LONG" else "sell"
            raw_open = f1.opens[i + 1]
            entry = raw_open + spread / 2 if side == "buy" else raw_open - spread / 2
            lot = TradeManager.snap_lot(icfg, round(icfg.lot_size * size_mult, 6))
            if lot <= 0:
                F["skip_lot"] += 1; pending = None; continue
            sl_pts = float(icfg.stop_loss_points) if icfg.stop_mode == "points" else (icfg.stop_loss_dollars * size_mult) / (lot * pip)
            if F["sl_points_example"] is None:
                F["sl_points_example"] = {"points": round(sl_pts, 1), "pct_of_price": round(sl_pts / entry * 100, 2),
                                          "lots": lot, "pip_value_per_lot": pip, "mode": icfg.stop_mode}
            sl = entry - sl_pts if side == "buy" else entry + sl_pts
            if side == "buy":
                tp2 = min(tp2_bb, tp2_v) if tp2_v > entry else tp2_bb
            else:
                tp2 = max(tp2_bb, tp2_v) if tp2_v < entry else tp2_bb
            fav = (lambda x: x > entry) if side == "buy" else (lambda x: x < entry)
            if not fav(tp2):
                F["skip_target_behind"] += 1; pending = None; continue
            if not fav(tp1):
                tp1 = 0.0
            cap = self.config.max_stop_pct_of_price
            if cap > 0 and sl_pts > entry * cap / 100:
                F["skip_stop_cap"] += 1; pending = None; continue
            if s.min_reward_risk > 0 and abs(tp2 - entry) < sl_pts * s.min_reward_risk:
                F["skip_reward_risk"] += 1; pending = None; continue
            F["entered"] += 1

            open_trade = SimTrade(instrument=inst, side=side,
                                  entry_time=datetime.fromtimestamp(t1[i + 1] / 1000, tz=timezone.utc).astimezone(ET).isoformat(),
                                  entry_price=round(entry, 2), lots=lot, stop_loss=round(sl, 2),
                                  tp1=round(tp1, 2), tp2=round(tp2, 2), tier=tier or "")
            day_count += 1
            pending = None

        # close anything still open at the end at last close
        if open_trade:
            last = f1.closes[-1]
            remaining = open_trade.lots * (1 - s.tp1_partial_fraction) if open_trade.tp1_hit else open_trade.lots
            sign = 1 if open_trade.side == "buy" else -1
            open_trade.pnl = round(open_trade.pnl + sign * (last - open_trade.entry_price) * remaining * pip, 2)
            open_trade.exit_price, open_trade.exit_reason = round(float(last), 2), "end of data"
            open_trade.exit_time = datetime.fromtimestamp(t1[-1] / 1000, tz=timezone.utc).astimezone(ET).isoformat()
            trades.append(open_trade)
        return trades

    @staticmethod
    def _stats(trades: list[SimTrade], start_eq: float) -> dict:
        if not trades:
            return {"trades": 0, "net_pnl": 0.0, "win_rate": None, "profit_factor": None,
                    "max_drawdown": 0.0, "avg_win": None, "avg_loss": None, "best": None, "worst": None,
                    "tp1_hit_rate": None, "return_pct": 0.0}
        pnls = np.array([t.pnl for t in trades])
        wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
        eq = start_eq + np.cumsum(pnls)
        peak = np.maximum.accumulate(np.concatenate([[start_eq], eq]))
        dd = float(np.max(peak[1:] - eq)) if len(eq) else 0.0
        gp, gl = float(wins.sum()), float(-losses.sum())
        return {
            "trades": int(len(trades)),
            "net_pnl": round(float(pnls.sum()), 2),
            "return_pct": round(float(pnls.sum()) / start_eq * 100, 2),
            "win_rate": round(len(wins) / len(trades) * 100, 1),
            "profit_factor": round(gp / gl, 2) if gl > 0 else None,
            "max_drawdown": round(dd, 2),
            "avg_win": round(float(wins.mean()), 2) if len(wins) else None,
            "avg_loss": round(float(losses.mean()), 2) if len(losses) else None,
            "best": round(float(pnls.max()), 2), "worst": round(float(pnls.min()), 2),
            "tp1_hit_rate": round(sum(1 for t in trades if t.tp1_hit) / len(trades) * 100, 1),
            "stops": int(sum(1 for t in trades if t.exit_reason.startswith("stop"))),
            "tp2s": int(sum(1 for t in trades if t.exit_reason == "tp2")),
            "by_tier": {k: {"trades": int(sum(1 for t in trades if (t.tier or "4H") == k)),
                            "net_pnl": round(float(sum(t.pnl for t in trades if (t.tier or "4H") == k)), 2)}
                        for k in sorted({(t.tier or "4H") for t in trades})},
        }
