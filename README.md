# MTF Trading Bot — BB + EMA 9 (v2.2)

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

1. **Import this repo** (Create Repl → Import from GitHub) and press **Run**.
2. **Protect the dashboard.** The Repl URL is public, so add a Replit Secret
   (Tools → Secrets) called `DASHBOARD_PASSWORD` and restart. You'll be asked for it when the
   page opens. Without it the dashboard still works but shows a warning banner.
3. **Settings tab → TradeLocker Connection.** Pick Demo/Live, enter your server name
   (shown under the account switcher in the TradeLocker app), email and password, click
   **Test connection** — it logs in and lists your accounts — then **Save credentials**.
   They're stored in a private file on the server (`credentials.json`, mode 600, git-ignored),
   never in the repo. (Replit Secrets `TL_USERNAME` / `TL_PASSWORD` / `TL_SERVER` still work
   as a fallback if you'd rather not store them in the app.)
4. **Key Levels tab** → enter your 4H/1H support & resistance per instrument.
5. **Settings tab** → check each instrument's *Pip Value / Lot*. The bot auto-fills it from the
   broker's tick spec on connect and shows what your $ stop means in points; if that line is
   red, the stop is wider than the cap and entries on that instrument will be skipped until
   you raise the lot size or lower the $ risk.
6. Press **Start**. Test on **demo** first.

## What the dashboard shows

- **Overview** — balance / equity / margin, account ID & server (confirms you're on the right
  account), trades today, session state, a per-instrument pipeline (4H → 30m → 5m → 1m), and the
  live bot log.
- **MTF Scanner** — for every instrument and timeframe: the indicator values, exact distances to
  each level, and *why* a stage is or isn't confirmed.
- **Trades** — open positions with TP1 status and live P&L; closed-trade history.
- **Key Levels** — add/remove levels (saved atomically with a `.bak` fallback).
- **Settings** — broker credentials (with Test connection), per-instrument lot/thresholds and
  pip value, strategy tunables, daily-loss and max-stop caps, scan interval.

## Files

```
server.py          Flask API + dashboard host, watchdog that restarts a crashed bot thread
bot_engine.py      Strategy, signal engine, TradeLocker trade manager, position management
static/index.html  Dashboard
bot_config.json    Non-secret settings (tracked)
credentials.json   Broker login saved from the dashboard (local, mode 600, git-ignored)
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
