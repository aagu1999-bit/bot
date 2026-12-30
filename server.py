"""
Flask Server — Dashboard API + Bot Control (v2.1)
Includes: watchdog thread for crash recovery, atomic config saves.
"""

import os
import json
import shutil
import time
import threading
import logging
from pathlib import Path
from dataclasses import asdict
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from bot_engine import (
    TradingBot, BotConfig, InstrumentConfig,
    load_key_levels, save_key_levels,
)

app = Flask(__name__, static_folder="static")
app.json.sort_keys = False   # keep instrument order as configured
CORS(app)
logger = logging.getLogger("Server")

# ─── GLOBAL STATE ─────────────────────────────────────────────────────────────

bot_config = BotConfig()
bot: TradingBot = None
bot_thread: threading.Thread = None
watchdog_thread: threading.Thread = None
CONFIG_FILE = Path("bot_config.json")
bot_lock = threading.Lock()


def load_config():
    """Load non-secret settings. Credentials come ONLY from env vars (Replit Secrets)."""
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text())
            bot_config.environment = data.get("environment", bot_config.environment)
            bot_config.max_trades_per_day = data.get("max_trades_per_day", 5)
            bot_config.scan_interval_seconds = data.get("scan_interval_seconds", 60)
            bot_config.max_daily_loss_dollars = float(data.get("max_daily_loss_dollars", 100.0))
            bot_config.max_stop_pct_of_price = float(data.get("max_stop_pct_of_price", 1.5))
            for k, v in data.get("strategy", {}).items():
                if hasattr(bot_config.strategy, k):
                    setattr(bot_config.strategy, k, v)
            for name, icfg in data.get("instruments", {}).items():
                if name in bot_config.instruments:
                    for k, v in icfg.items():
                        if hasattr(bot_config.instruments[name], k):
                            setattr(bot_config.instruments[name], k, v)
        except Exception as e:
            logger.error(f"Config load error: {e}")


def save_config():
    """Atomic config save with backup. Never writes credentials to disk."""
    data = {
        "environment": bot_config.environment,
        "max_trades_per_day": bot_config.max_trades_per_day,
        "scan_interval_seconds": bot_config.scan_interval_seconds,
        "max_daily_loss_dollars": bot_config.max_daily_loss_dollars,
        "max_stop_pct_of_price": bot_config.max_stop_pct_of_price,
        "strategy": asdict(bot_config.strategy),
        "instruments": {
            name: {
                "lot_size": icfg.lot_size,
                "bb_extension_pips": icfg.bb_extension_pips,
                "key_level_proximity_pips": icfg.key_level_proximity_pips,
                "stop_loss_dollars": icfg.stop_loss_dollars,
                "pip_value_per_lot": icfg.pip_value_per_lot,
                "pip_value_auto": icfg.pip_value_auto,
                "trades_weekends": icfg.trades_weekends,
            }
            for name, icfg in bot_config.instruments.items()
        },
    }
    tmp = CONFIG_FILE.with_name(CONFIG_FILE.name + ".tmp")
    backup = CONFIG_FILE.with_name(CONFIG_FILE.name + ".bak")
    try:
        tmp.write_text(json.dumps(data, indent=2))
        if CONFIG_FILE.exists():
            shutil.copy2(CONFIG_FILE, backup)
        tmp.replace(CONFIG_FILE)
    except Exception as e:
        logger.error(f"Config save error: {e}")
        if tmp.exists():
            tmp.unlink()


# ─── WATCHDOG ─────────────────────────────────────────────────────────────────

def watchdog_loop():
    """Monitors the bot thread and restarts if it crashes."""
    global bot, bot_thread
    restart_delay = 30
    max_restarts = 5
    restart_count = 0

    while True:
        time.sleep(10)
        with bot_lock:
            if bot is None or not bot.running:
                continue
            if bot_thread is not None and not bot_thread.is_alive():
                restart_count += 1
                if restart_count > max_restarts:
                    logger.critical(f"Bot crashed {restart_count} times — stopping watchdog")
                    bot.running = False
                    break
                logger.warning(f"Bot thread died — restarting (attempt {restart_count}/{max_restarts}) in {restart_delay}s")
                time.sleep(restart_delay)
                try:
                    bot = TradingBot(bot_config)
                    bot_thread = threading.Thread(target=bot.start, daemon=True, name="BotEngine")
                    bot_thread.start()
                    logger.info("Bot restarted by watchdog")
                except Exception as e:
                    logger.error(f"Watchdog restart failed: {e}")


# ─── ROUTES: DASHBOARD ───────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/dashboard")
def dashboard():
    if bot:
        return jsonify(bot.get_dashboard_data())
    return jsonify({
        "running": False,
        "session_active": False,
        "scan_results": {},
        "trade_status": {
            "connected": False,
            "trades_today": 0,
            "max_trades": bot_config.max_trades_per_day,
            "active_trades": [],
            "trade_history": [],
            "account": {"balance": 0, "equity": 0, "free_margin": 0, "used_margin": 0, "currency": "USD"},
            "account_info": {},
            "unresolved_instruments": {}, "instrument_specs": {}, "halted_reason": None,
            "daily_pnl": None, "market_closed": [],
        },
        "config": {
            "instruments": {k: {"symbol": v.symbol, "lot_size": v.lot_size} for k, v in bot_config.instruments.items()},
            "max_trades_per_day": bot_config.max_trades_per_day,
            "session": f"{bot_config.session_start_hour_et}:00 AM – {bot_config.session_end_hour_et}:00 AM ET",
        },
        "key_levels": bot_config.key_levels,
    })


# ─── ROUTES: BOT CONTROL ─────────────────────────────────────────────────────

@app.route("/api/bot/start", methods=["POST"])
def start_bot():
    global bot, bot_thread, watchdog_thread
    with bot_lock:
        if bot and bot.running:
            return jsonify({"status": "already_running"})
        if not (bot_config.username and bot_config.password and bot_config.server):
            return jsonify({"status": "error",
                            "error": "Set TL_USERNAME, TL_PASSWORD and TL_SERVER in Replit Secrets first"}), 400

        bot_config.key_levels = load_key_levels()
        bot = TradingBot(bot_config)
        bot_thread = threading.Thread(target=bot.start, daemon=True, name="BotEngine")
        bot_thread.start()

        # Start watchdog if not already running
        if watchdog_thread is None or not watchdog_thread.is_alive():
            watchdog_thread = threading.Thread(target=watchdog_loop, daemon=True, name="Watchdog")
            watchdog_thread.start()

        return jsonify({"status": "started"})


@app.route("/api/bot/stop", methods=["POST"])
def stop_bot():
    global bot
    with bot_lock:
        if bot and bot.running:
            bot.stop()
            return jsonify({"status": "stopped"})
        return jsonify({"status": "not_running"})


# ─── ROUTES: CONFIG ──────────────────────────────────────────────────────────

@app.route("/api/config", methods=["GET"])
def get_config():
    return jsonify({
        "environment": bot_config.environment,
        # Read-only: credentials are set via Replit Secrets, never through the API
        "username": bot_config.username,
        "server": bot_config.server,
        "credentials_set": bool(bot_config.username and bot_config.password and bot_config.server),
        "max_trades_per_day": bot_config.max_trades_per_day,
        "scan_interval_seconds": bot_config.scan_interval_seconds,
        "max_daily_loss_dollars": bot_config.max_daily_loss_dollars,
        "max_stop_pct_of_price": bot_config.max_stop_pct_of_price,
        "strategy": asdict(bot_config.strategy),
        "instruments": {
            name: {
                "symbol": icfg.symbol,
                "lot_size": icfg.lot_size,
                "bb_extension_pips": icfg.bb_extension_pips,
                "key_level_proximity_pips": icfg.key_level_proximity_pips,
                "stop_loss_dollars": icfg.stop_loss_dollars,
                "pip_value_per_lot": icfg.pip_value_per_lot,
                "pip_value_auto": icfg.pip_value_auto,
                "trades_weekends": icfg.trades_weekends,
            }
            for name, icfg in bot_config.instruments.items()
        },
    })


@app.route("/api/config", methods=["POST"])
def update_config():
    data = request.json or {}
    if any(k in data for k in ("username", "password", "server")):
        return jsonify({"error": "Credentials must be set via TL_USERNAME / TL_PASSWORD / TL_SERVER "
                                 "in Replit Secrets, not through the API"}), 400
    if "environment" in data:
        bot_config.environment = data["environment"]
    if "max_trades_per_day" in data:
        bot_config.max_trades_per_day = int(data["max_trades_per_day"])
    if "scan_interval_seconds" in data:
        bot_config.scan_interval_seconds = max(10, int(data["scan_interval_seconds"]))
    if "max_daily_loss_dollars" in data:
        bot_config.max_daily_loss_dollars = max(0.0, float(data["max_daily_loss_dollars"]))
    if "max_stop_pct_of_price" in data:
        bot_config.max_stop_pct_of_price = max(0.0, float(data["max_stop_pct_of_price"]))
    if "strategy" in data:
        for k, v in data["strategy"].items():
            if hasattr(bot_config.strategy, k):
                cur = getattr(bot_config.strategy, k)
                setattr(bot_config.strategy, k, type(cur)(v))
    if "instruments" in data:
        for name, vals in data["instruments"].items():
            if name in bot_config.instruments:
                for k, v in vals.items():
                    if hasattr(bot_config.instruments[name], k):
                        cur = getattr(bot_config.instruments[name], k)
                        if isinstance(cur, bool):
                            v = bool(v)
                        elif isinstance(cur, (int, float)):
                            v = float(v)
                        setattr(bot_config.instruments[name], k, v)
    save_config()
    return jsonify({"status": "updated"})


# ─── ROUTES: KEY LEVELS ──────────────────────────────────────────────────────

@app.route("/api/key-levels", methods=["GET"])
def get_key_levels():
    return jsonify(bot_config.key_levels)


@app.route("/api/key-levels", methods=["POST"])
def update_key_levels():
    data = request.json
    for instrument, levels in data.items():
        if instrument in bot_config.key_levels:
            bot_config.key_levels[instrument] = levels
    save_key_levels(bot_config.key_levels)
    if bot:
        bot.config.key_levels = bot_config.key_levels
    return jsonify({"status": "updated", "key_levels": bot_config.key_levels})


@app.route("/api/key-levels/<instrument>", methods=["POST"])
def add_key_level(instrument):
    if instrument not in bot_config.key_levels:
        return jsonify({"error": f"Unknown instrument: {instrument}"}), 400
    data = request.json
    level_type = data.get("type")
    price = float(data.get("price", 0))
    if level_type in ("support", "resistance") and price > 0:
        levels = bot_config.key_levels[instrument][level_type]
        if any(abs(float(p) - price) < 1e-9 for p in levels):
            return jsonify({"status": "exists", "key_levels": bot_config.key_levels[instrument]})
        levels.append(price)
        levels.sort()
        save_key_levels(bot_config.key_levels)
        if bot:
            bot.config.key_levels = bot_config.key_levels
        return jsonify({"status": "added", "key_levels": bot_config.key_levels[instrument]})
    return jsonify({"error": "Invalid type or price"}), 400


@app.route("/api/key-levels/<instrument>/<level_type>/<int:idx>", methods=["DELETE"])
def delete_key_level(instrument, level_type, idx):
    if instrument in bot_config.key_levels and level_type in bot_config.key_levels[instrument]:
        levels = bot_config.key_levels[instrument][level_type]
        if 0 <= idx < len(levels):
            levels.pop(idx)
            save_key_levels(bot_config.key_levels)
            if bot:
                bot.config.key_levels = bot_config.key_levels
            return jsonify({"status": "deleted"})
    return jsonify({"error": "Not found"}), 404


# ─── ROUTES: LOGS ────────────────────────────────────────────────────────────

@app.route("/api/logs")
def get_logs():
    """Return last N lines of bot.log for the dashboard."""
    n = int(request.args.get("n", 50))
    try:
        with open("bot.log", "r") as f:
            lines = f.readlines()
            return jsonify({"logs": [l.strip() for l in lines[-n:]]})
    except FileNotFoundError:
        return jsonify({"logs": []})


# ─── STARTUP ──────────────────────────────────────────────────────────────────

load_config()
bot_config.key_levels = load_key_levels()

# Credentials come ONLY from environment variables (Replit Secrets)
bot_config.username = os.environ.get("TL_USERNAME", "")
bot_config.password = os.environ.get("TL_PASSWORD", "")
bot_config.server = os.environ.get("TL_SERVER", "")
if not (bot_config.username and bot_config.password and bot_config.server):
    logging.warning("TL_USERNAME / TL_PASSWORD / TL_SERVER not all set — "
                    "the dashboard will load but the bot cannot start until they are.")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
