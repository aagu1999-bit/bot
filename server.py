"""
Flask Server — Dashboard API + Bot Control (v2.2)
Watchdog for crash recovery, atomic config saves, dashboard login,
broker credentials entered from the UI (tested against TradeLocker before saving).
"""

import os
import json
import shutil
import time
import secrets
import hashlib
import hmac
import threading
import logging
from pathlib import Path
from dataclasses import asdict
from functools import wraps
from flask import Flask, request, jsonify, send_from_directory, session
from bot_engine import (
    TradingBot, BotConfig, InstrumentConfig,
    load_key_levels, save_key_levels,
)

APP_BUILD = "2.5.0"

app = Flask(__name__, static_folder="static")
app.json.sort_keys = False   # keep instrument order as configured
# No CORS: the dashboard is served from this same origin, and the login cookie
# must not be reflectable to arbitrary origins.
logger = logging.getLogger("Server")

# ─── GLOBAL STATE ─────────────────────────────────────────────────────────────

bot_config = BotConfig()
bot: TradingBot = None
bot_thread: threading.Thread = None
watchdog_thread: threading.Thread = None
CONFIG_FILE = Path("bot_config.json")
CREDS_FILE = Path("credentials.json")        # git-ignored, chmod 600
SECRET_FILE = Path(".dashboard_secret")      # git-ignored; signs the login cookie
bot_lock = threading.Lock()


# ─── DASHBOARD LOGIN ─────────────────────────────────────────────────────────
# The Replit URL is public. Because the dashboard can now hold your broker
# password, it gets its own password: DASHBOARD_PASSWORD (Replit Secret).
# If it isn't set, the dashboard stays open but shows a warning banner.

def _load_or_create_secret() -> str:
    env = os.environ.get("FLASK_SECRET_KEY")
    if env:
        return env
    if SECRET_FILE.exists():
        return SECRET_FILE.read_text().strip()
    s = secrets.token_hex(32)
    SECRET_FILE.write_text(s)
    try:
        os.chmod(SECRET_FILE, 0o600)
    except OSError:
        pass
    return s

app.secret_key = _load_or_create_secret()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                  PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 14)
DASHBOARD_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "")


def _login_required_enabled() -> bool:
    return bool(DASHBOARD_PASSWORD)


def _authed() -> bool:
    return (not _login_required_enabled()) or session.get("authed") is True


def protected(fn):
    """Gate an API route behind the dashboard password when one is configured."""
    @wraps(fn)
    def wrapper(*a, **kw):
        if not _authed():
            return jsonify({"error": "login_required"}), 401
        return fn(*a, **kw)
    return wrapper


@app.route("/api/auth/status")
def auth_status():
    return jsonify({"login_required": _login_required_enabled(), "authed": _authed(), "build": APP_BUILD})


@app.route("/api/version")
def api_version():
    return jsonify({"build": APP_BUILD})


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    if not _login_required_enabled():
        return jsonify({"status": "open"})
    pw = (request.json or {}).get("password", "")
    if hmac.compare_digest(pw.encode(), DASHBOARD_PASSWORD.encode()):
        session.permanent = True
        session["authed"] = True
        return jsonify({"status": "ok"})
    time.sleep(1.0)   # slow down guessing
    return jsonify({"error": "Wrong password"}), 403


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"status": "ok"})


# ─── BROKER CREDENTIALS ──────────────────────────────────────────────────────
# Priority: credentials saved from the dashboard > Replit Secrets (env vars).

def load_credentials() -> str:
    """Returns where the active credentials came from: 'file', 'env', or ''."""
    src = ""
    u, p, s = os.environ.get("TL_USERNAME", ""), os.environ.get("TL_PASSWORD", ""), os.environ.get("TL_SERVER", "")
    at, rt, aid = "", "", 0
    if u and p and s:
        src = "env"
    if CREDS_FILE.exists():
        try:
            d = json.loads(CREDS_FILE.read_text())
            if (d.get("username") and d.get("password") and d.get("server")) or \
               (d.get("access_token") and d.get("refresh_token")):
                u, p, s = d.get("username", ""), d.get("password", ""), d.get("server", "")
                at, rt = d.get("access_token", ""), d.get("refresh_token", "")
                aid = int(d.get("account_id") or 0)
                if d.get("environment"):
                    bot_config.environment = d["environment"]
                src = "file"
        except Exception as e:
            logger.error(f"credentials.json unreadable: {e}")
    bot_config.username, bot_config.password, bot_config.server = u, p, s
    bot_config.access_token, bot_config.refresh_token, bot_config.account_id = at, rt, aid
    return src


def save_credentials(username: str, password: str, server: str, environment: str,
                     access_token: str = "", refresh_token: str = "", account_id: int = 0) -> None:
    tmp = CREDS_FILE.with_name(CREDS_FILE.name + ".tmp")
    tmp.write_text(json.dumps({"username": username, "password": password,
                               "server": server, "environment": environment,
                               "access_token": access_token, "refresh_token": refresh_token,
                               "account_id": int(account_id or 0)}))
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(CREDS_FILE)


def clear_credentials() -> None:
    if CREDS_FILE.exists():
        CREDS_FILE.unlink()
    load_credentials()   # fall back to env vars if present


def credentials_complete() -> bool:
    return bool((bot_config.username and bot_config.password and bot_config.server)
                or (bot_config.access_token and bot_config.refresh_token))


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
                "confirm_proximity_pips": icfg.confirm_proximity_pips,
                "broker_symbol": icfg.broker_symbol,
                "stop_mode": icfg.stop_mode,
                "stop_loss_points": icfg.stop_loss_points,
                "enabled": icfg.enabled,
                "min_lot": icfg.min_lot,
                "lot_step": icfg.lot_step,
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
@protected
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
@protected
def start_bot():
    global bot, bot_thread, watchdog_thread
    with bot_lock:
        if bot and bot.running:
            return jsonify({"status": "already_running"})
        if not credentials_complete():
            return jsonify({"status": "error",
                            "error": "Enter your TradeLocker email, password and server in Settings first"}), 400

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
@protected
def stop_bot():
    global bot
    with bot_lock:
        if bot and bot.running:
            bot.stop()
            return jsonify({"status": "stopped"})
        return jsonify({"status": "not_running"})


# ─── ROUTES: CONFIG ──────────────────────────────────────────────────────────

@app.route("/api/config", methods=["GET"])
@protected
def get_config():
    return jsonify({
        "environment": bot_config.environment,
        # Read-only: credentials are set via Replit Secrets, never through the API
        "username": bot_config.username,
        "server": bot_config.server,
        "credentials_set": credentials_complete(),
        "credentials_source": CREDS_SOURCE,
        "login_required": _login_required_enabled(),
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
                "confirm_proximity_pips": icfg.confirm_proximity_pips,
                "broker_symbol": icfg.broker_symbol,
                "stop_mode": icfg.stop_mode,
                "stop_loss_points": icfg.stop_loss_points,
                "enabled": icfg.enabled,
                "min_lot": icfg.min_lot,
                "lot_step": icfg.lot_step,
            }
            for name, icfg in bot_config.instruments.items()
        },
        "max_margin_pct_of_funds": bot_config.max_margin_pct_of_funds,
        "specs": bot.trades.instrument_specs if bot else {},
    })


@app.route("/api/config", methods=["POST"])
@protected
def update_config():
    data = request.json or {}
    if any(k in data for k in ("username", "password", "server")):
        return jsonify({"error": "Use /api/credentials for broker credentials"}), 400
    if "environment" in data:
        bot_config.environment = data["environment"]
    if "max_trades_per_day" in data:
        bot_config.max_trades_per_day = int(data["max_trades_per_day"])
    if "scan_interval_seconds" in data:
        bot_config.scan_interval_seconds = max(10, int(data["scan_interval_seconds"]))
    if "max_daily_loss_dollars" in data:
        bot_config.max_daily_loss_dollars = max(0.0, float(data["max_daily_loss_dollars"]))
    if "max_margin_pct_of_funds" in data:
        try:
            bot_config.max_margin_pct_of_funds = max(5.0, min(100.0, float(data["max_margin_pct_of_funds"])))
        except Exception:
            pass
    if "max_stop_pct_of_price" in data:
        bot_config.max_stop_pct_of_price = max(0.0, float(data["max_stop_pct_of_price"]))
    if "strategy" in data:
        for k, v in data["strategy"].items():
            if hasattr(bot_config.strategy, k):
                cur = getattr(bot_config.strategy, k)
                setattr(bot_config.strategy, k, type(cur)(v))
    resolve_again = []
    if "instruments" in data:
        for name, vals in data["instruments"].items():
            if name in bot_config.instruments:
                before = bot_config.instruments[name].broker_symbol
                for k, v in vals.items():
                    if hasattr(bot_config.instruments[name], k):
                        cur = getattr(bot_config.instruments[name], k)
                        if isinstance(cur, bool):
                            v = bool(v)
                        elif isinstance(cur, (int, float)):
                            v = float(v)
                        elif isinstance(cur, str):
                            v = str(v or "").strip()
                        setattr(bot_config.instruments[name], k, v)
                if bot_config.instruments[name].broker_symbol != before:
                    resolve_again.append(name)
    save_config()
    resolved = {}
    if resolve_again and bot and bot.trades.tl:
        for name in resolve_again:
            resolved[name] = bot.trades.resolve_instrument(name)
    if bot:
        changed = list(data.get("instruments", {}).keys()) or None
        bot.request_rescan(changed, "settings saved — rescanning with new values")
    return jsonify({"status": "updated", "resolved": resolved})
    save_config()
    return jsonify({"status": "updated"})


# ─── ROUTES: KEY LEVELS ──────────────────────────────────────────────────────

@app.route("/api/key-levels", methods=["GET"])
@protected
def get_key_levels():
    return jsonify(bot_config.key_levels)


@app.route("/api/key-levels", methods=["POST"])
@protected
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
@protected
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
@protected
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


# ─── ROUTES: BROKER CREDENTIALS ──────────────────────────────────────────────

def _try_broker_login(username: str, password: str, server: str, environment: str,
                      access_token: str = "", refresh_token: str = "", account_id: int = 0) -> dict:
    """Log in to TradeLocker (password or tokens) without starting the bot; list the accounts."""
    from bot_engine import make_tl_client, decode_jwt_claims
    tl = make_tl_client(environment, username, password, server,
                        access_token, refresh_token, account_id)
    accounts = tl.get_all_accounts()
    rows = []
    for _, r in accounts.iterrows():
        rows.append({"id": int(r["id"]), "name": str(r.get("name", "")),
                     "accNum": int(r["accNum"]), "currency": str(r.get("currency", "")),
                     "balance": float(r.get("accountBalance", 0) or 0)})
    info = {"account_id": int(tl.account_id), "acc_num": int(tl.acc_num),
            "account_name": getattr(tl, "account_name", ""), "accounts": rows}
    if access_token and refresh_token and not password:
        exp = decode_jwt_claims(refresh_token.strip()).get("exp")
        info["session_days_left"] = round((exp - time.time()) / 86400, 1) if exp else None
        info["oidc"] = bool(getattr(tl, "oidc_token_url", ""))
        # the client may already have rotated the tokens during this call
        info["_rotated"] = (tl._access_token, tl._refresh_token)
    return info


@app.route("/api/credentials", methods=["GET"])
@protected
def get_credentials():
    return jsonify({
        "username": bot_config.username,
        "server": bot_config.server,
        "environment": bot_config.environment,
        "has_password": bool(bot_config.password),
        "has_tokens": bool(bot_config.access_token and bot_config.refresh_token),
        "account_id": bot_config.account_id,
        "complete": credentials_complete(),
        "source": CREDS_SOURCE,
    })


@app.route("/api/credentials/test", methods=["POST"])
@protected
def test_credentials():
    """Try the credentials in the request body (or the saved ones) and report what we see."""
    d = request.json or {}
    u = d.get("username") or bot_config.username
    p = d.get("password") or bot_config.password
    sv = d.get("server") or bot_config.server
    env = (d.get("environment") or bot_config.environment).strip().rstrip("/")
    if not env.startswith("http"):
        return jsonify({"ok": False, "error": "Environment must be a full URL, e.g. https://demo.tradelocker.com"}), 400
    at = (d.get("access_token") or "").strip()
    rt = (d.get("refresh_token") or "").strip()
    aid = int(d.get("account_id") or 0)
    use_tokens = (d.get("auth_mode") == "tokens") or (bool(at and rt) and not d.get("password"))
    if use_tokens:
        p = ""
        if not (at and rt):
            return jsonify({"ok": False, "error": "Paste the access token and refresh token (or the whole "
                                                  "tlx-oidc:user JSON) to sign in with session tokens"}), 400
    elif not (u and p and sv):
        return jsonify({"ok": False, "error": "Email, password and server are all required"}), 400
    try:
        info = _try_broker_login(u, p, sv, env, at if use_tokens else "", rt if use_tokens else "", aid)
        info.pop("_rotated", None)
        return jsonify({"ok": True, "auth_mode": ("openid" if info.get("oidc") else "tokens") if use_tokens else "password", **info})
    except Exception as e:
        msg = str(e)
        hint = ""
        low = msg.lower()
        if "incorrect email or password" in low or "401" in low or "unauthor" in low or "invalid" in low:
            which = "Demo" if "demo" in env else "Live"
            other = "Live" if which == "Demo" else "Demo"
            hint = (f"TradeLocker rejected the login on the {which} endpoint. Most often the account belongs to "
                    f"{other} — try switching Environment. Otherwise check the server name's exact spelling, "
                    "and if you normally sign in with Google/magic link, set a password in the TradeLocker app first.")
        elif "server" in low or "404" in low:
            hint = "Server name not recognised — it's shown under the account switcher in TradeLocker."
        elif "demo" in env and "live" in low or "live" in env and "demo" in low:
            hint = "This account may belong to the other environment (Demo vs Live)."
        return jsonify({"ok": False, "error": msg[:300], "hint": hint}), 400


@app.route("/api/credentials", methods=["POST"])
@protected
def set_credentials():
    """Save credentials to the server (git-ignored, mode 600) after a successful login test."""
    global CREDS_SOURCE
    d = request.json or {}
    u, p, sv = d.get("username", "").strip(), d.get("password", ""), d.get("server", "").strip()
    env = (d.get("environment") or bot_config.environment).strip().rstrip("/")
    if not env.startswith("http"):
        return jsonify({"error": "Environment must be a full URL"}), 400
    at = (d.get("access_token") or "").strip()
    rt = (d.get("refresh_token") or "").strip()
    aid = int(d.get("account_id") or 0)
    use_tokens = (d.get("auth_mode") == "tokens") or (bool(at and rt) and not p)
    if use_tokens:
        p = ""
        if not (at and rt):
            return jsonify({"error": "Paste the access token and refresh token to sign in with session tokens"}), 400
    else:
        if not p and bot_config.password and u == bot_config.username and sv == bot_config.server:
            p = bot_config.password   # keep existing password if the field was left blank
        if not (u and p and sv):
            return jsonify({"error": "Email, password and server are all required"}), 400
    try:
        info = _try_broker_login(u, p, sv, env, at if use_tokens else "", rt if use_tokens else "", aid)
    except Exception as e:
        return jsonify({"error": f"Not saved — login failed: {str(e)[:200]}"}), 400
    if use_tokens:
        p = ""   # token mode: never keep a (wrong) password around
        rot = info.pop("_rotated", None)
        if rot and rot[0] and rot[1]:
            at, rt = rot
    info.pop("_rotated", None)
    save_credentials(u, p, sv, env, at if use_tokens else "", rt if use_tokens else "", aid)
    bot_config.username, bot_config.password, bot_config.server, bot_config.environment = u, p, sv, env
    bot_config.access_token, bot_config.refresh_token, bot_config.account_id = (at if use_tokens else ""), (rt if use_tokens else ""), aid
    CREDS_SOURCE = "file"
    logger.info(f"Broker credentials saved from dashboard ({'tokens' if use_tokens else 'password'}) "
                f"account_id={aid or 'first'} ({'demo' if 'demo' in env else 'live'})")
    return jsonify({"status": "saved", "auth_mode": "tokens" if use_tokens else "password", **info})


@app.route("/api/credentials", methods=["DELETE"])
@protected
def delete_credentials():
    global CREDS_SOURCE
    with bot_lock:
        if bot and bot.running:
            return jsonify({"error": "Stop the bot before clearing credentials"}), 400
    clear_credentials()
    CREDS_SOURCE = load_credentials()
    return jsonify({"status": "cleared", "fallback": CREDS_SOURCE})


# ─── ROUTES: CHART + LEVEL SUGGESTIONS ───────────────────────────────────────

@app.route("/api/instruments/search")
@protected
def api_instruments_search():
    q = (request.args.get("q") or "").strip()
    if not bot or not bot.trades.tl:
        return jsonify({"error": "Connect to TradeLocker first"}), 400
    if len(q) < 2:
        return jsonify({"error": "type at least 2 characters"}), 400
    try:
        return jsonify(bot.trades.search_instruments(q))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/instruments/<instrument>/affordability")
@protected
def api_affordability(instrument):
    if not bot or not bot.trades.tl:
        return jsonify({"error": "Connect to TradeLocker first"}), 400
    icfg = bot_config.instruments.get(instrument)
    if not icfg:
        return jsonify({"error": "unknown instrument"}), 404
    try:
        lots = float(request.args.get("lots") or icfg.lot_size)
        tf = bot.trades.get_candles(instrument, "1m", "2H")
        price = float(tf.closes[-1]) if tf and tf.valid() else 0.0
        if not price:
            return jsonify({"error": "no price yet"}), 400
        return jsonify(bot.trades.affordability(instrument, lots, price))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chart/<instrument>/<resolution>")
@protected
def chart_data(instrument, resolution):
    if not (bot and bot.trades.connected):
        return jsonify({"error": "Bot is not connected — start it first"}), 400
    d = bot.get_chart_data(instrument, resolution, int(request.args.get("bars", 120)))
    if not d:
        return jsonify({"error": f"No {resolution} data for {instrument}"}), 404
    return jsonify(d)


@app.route("/api/key-levels/<instrument>/suggest")
@protected
def suggest_levels(instrument):
    if not (bot and bot.trades.connected):
        return jsonify({"error": "Bot is not connected — start it first"}), 400
    if instrument not in bot_config.instruments:
        return jsonify({"error": "unknown instrument"}), 404
    return jsonify(bot.suggest_key_levels(instrument))


# ─── ROUTES: BACKTEST ────────────────────────────────────────────────────────

_backtester = None

def _get_backtester():
    """Reuse the running bot's broker session if there is one; else open a fresh one."""
    global _backtester
    from backtest import Backtester
    from bot_engine import TradeManager
    if bot and bot.running and bot.trades.connected:
        tm = bot.trades
    else:
        tm = TradeManager(bot_config)
        if not tm.connect():
            raise RuntimeError("Could not connect to TradeLocker — check credentials in Settings")
    if _backtester is None or _backtester.tm is not tm:
        _backtester = Backtester(bot_config, tm)
    return _backtester


@app.route("/api/backtest/start", methods=["POST"])
@protected
def backtest_start():
    from backtest import BacktestParams
    d = request.json or {}
    if not credentials_complete():
        return jsonify({"error": "Connect to TradeLocker first (Settings → TradeLocker Connection)"}), 400
    try:
        bt = _get_backtester()
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    inst = [i for i in (d.get("instruments") or list(bot_config.instruments)) if i in bot_config.instruments]
    p = BacktestParams(
        instruments=inst,
        days=max(7, min(180, int(d.get("days") or 90))),
        starting_equity=float(d.get("starting_equity") or 1000),
        spread_points={k: float(v) for k, v in (d.get("spread_points") or {}).items()},
        commission_per_lot=float(d.get("commission_per_lot") or 0),
        use_auto_levels_if_missing=bool(d.get("use_auto_levels_if_missing", True)),
        bias_mode=str(d.get("bias_mode") or ""),
    )
    if not bt.start(p):
        return jsonify({"error": "A backtest is already running"}), 409
    return jsonify({"status": "started"})


@app.route("/api/backtest/status")
@protected
def backtest_status():
    if _backtester is None:
        return jsonify({"state": "idle", "progress": "", "result": None, "error": None})
    return jsonify(_backtester.status)


# ─── ROUTES: LOGS ────────────────────────────────────────────────────────────

@app.route("/api/logs")
@protected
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

# Broker credentials: dashboard-saved file first, then Replit Secrets
CREDS_SOURCE = load_credentials()

def _persist_rotated_tokens(at: str, rt: str) -> None:
    """Called by the engine when the OpenID refresh rotates the tokens."""
    try:
        if CREDS_FILE.exists():
            d = json.loads(CREDS_FILE.read_text())
            d["access_token"], d["refresh_token"] = at, rt
            tmp = CREDS_FILE.with_name(CREDS_FILE.name + ".tmp")
            tmp.write_text(json.dumps(d)); os.chmod(tmp, 0o600); tmp.replace(CREDS_FILE)
    except Exception as e:
        logger.warning(f"Could not persist rotated tokens: {e}")
bot_config._persist_tokens = _persist_rotated_tokens
if not credentials_complete():
    logging.warning("No TradeLocker credentials yet — enter them in the dashboard Settings tab "
                    "(or set TL_USERNAME / TL_PASSWORD / TL_SERVER in Replit Secrets).")
if not _login_required_enabled():
    logging.warning("DASHBOARD_PASSWORD is not set — anyone with this Repl's URL can open the dashboard. "
                    "Add DASHBOARD_PASSWORD in Replit Secrets to require a login.")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
