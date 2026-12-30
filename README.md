# MTF Trading Bot — BB + EMA 9 (v2.1)

Multi-timeframe day-trading bot for **NAS100, US30, SPX500, BTCUSD** on TradeLocker, using
Bollinger Bands (20/2), EMA 9 and daily-reset VWAP.

## Strategy

| Stage | Rule |
|---|---|
| **4H bias** | Price within *N* pips of a key support/resistance you entered, **or** overextended *M* pips beyond the BB |
| **30m confirm** | Last candle respecting a direction-appropriate level (longs: lower/middle BB, EMA 9, VWAP · shorts: upper/middle BB, EMA 9, VWAP) and closing in the bias direction |
| **5m trigger** | Close beyond the 4-candle consolidation range |
| **1m entry** | Close beyond the 5m breakout level → market order |
| **Exit** | 50% closed by the bot at the 30m middle BB (TP1); remainder rides to the broker-side TP2 (30m opposite BB or VWAP, whichever is nearer). SL = fixed $ risk. |

Session: 4 AM – 3 AM ET (only 3–4 AM off), DST-aware. Max trades/day is configurable.

## Running on Replit

1. **Import this repo** (Create Repl → Import from GitHub).
2. **Secrets** (Tools → Secrets): add `TL_USERNAME`, `TL_PASSWORD`, `TL_SERVER`.
   Credentials are only ever read from these — the app never stores them.
3. **Run.** The dashboard opens in the webview.
4. **Key Levels tab** → enter your 4H/1H support & resistance per instrument.
5. **Settings tab** → check *Pip Value / Lot ($)* for each instrument against your broker's
   contract specs. This number is what turns your $ stop into a price distance — get it wrong
   and your risk is wrong.
6. Press **Start**. Test on **demo** first.

## What the dashboard shows

- **Overview** — balance / equity / margin, account ID & server (confirms you're on the right
  account), trades today, session state, a per-instrument pipeline (4H → 30m → 5m → 1m), and the
  live bot log.
- **MTF Scanner** — for every instrument and timeframe: the indicator values, exact distances to
  each level, and *why* a stage is or isn't confirmed.
- **Trades** — open positions with TP1 status and live P&L; closed-trade history.
- **Key Levels** — add/remove levels (saved atomically with a `.bak` fallback).
- **Settings** — per-instrument lot/thresholds, strategy tunables, scan interval.

## Files

```
server.py          Flask API + dashboard host, watchdog that restarts a crashed bot thread
bot_engine.py      Strategy, signal engine, TradeLocker trade manager, position management
static/index.html  Dashboard
bot_config.json    Non-secret settings (tracked)
key_levels.json    Your levels   (local, git-ignored)
state.json         Open trades / daily counter (local, git-ignored — survives restarts)
bot.log            Rolling log   (local, git-ignored)
```

## Notes

- Built against the verified `tradelocker` Python client v0.56 API surface
  (`get_price_history` → DataFrame `t,o,h,l,c,v`; `get_all_positions`; `get_all_orders(history=True)`
  for fill verification; `create_order(..., stop_loss_type="absolute")`; `close_position(position_id=, close_quantity=)`).
- Orders are verified as filled (via `ordersHistory`) before being tracked. Rejected/unconfirmed
  orders are not counted.
- One open position per instrument at a time. On startup the bot reconciles its saved state
  against the broker's open positions.
- Replit's free tier may sleep the Repl; use Always-On / a deployment for 24×5 operation.
