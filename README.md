# Swing-Setup Screener

Long-running asyncio service that scans Yahoo Finance after the US close (16:10 ET), tracks new
headlines, detects long swing setups, estimates the probability of reaching the profit target before
the stop with a cached XGBoost model, and asks an LLM to read the news in context before emitting
`BUY`, `SELL` or `HOLD`. See the module docstrings for the design notes.

## Requirements

- Python 3.10+ (Docker image uses Python 3.13)
- An LLM API key (default provider is Google Gemini; set `API_KEY` in `.env`)
- A Questrade account for live holdings (optional if `[questrade] enabled = false`)

## Quick Start

```sh
make build          # create .venv and install the package editable
# create .env with API_KEY=... (plus Questrade credentials if enabled)
make run            # loads .env, runs the service from the repo root
```

Runtime state (`setup_bundle_v1.pkl`, `signal_log.jsonl`, `decision_params.json`) is written relative
to the current directory, so run from the repo root (Docker runs from `/data`).

## Questrade Setup

When `[questrade] enabled = true`, the service reads the account's open long equity positions at
startup and uses those symbols as its runtime universe instead of `general.tickers`. Each holding's
quantity, average entry price and unrealized P&L are also passed to the LLM news analysis and used to
adjust the model probability slightly (see `[signals] holding_gamma` and `holding_max_r` below).

### 1. Create a Questrade API application

1. Register an API application in your Questrade account (see the Questrade API getting-started
   guide: <https://www.questrade.com/api/documentation/getting-started>). Note the **client ID**.
2. Set its redirect URI to match `questrade.redirect_uri` in `config/config.toml`. The default is
   `http://localhost:8765/questrade/callback`; no listener is required because you copy the final
   redirected URL.
3. Put the credentials in `.env` (never in `config.toml`):

```dotenv
API_KEY=your-llm-api-key
QUESTRADE_CLIENT_ID=your-client-id
QUESTRADE_CLIENT_SECRET=your-client-secret
```

The implicit authorization-code flow used here requires the client ID; the client secret is kept
in configuration for future use and is not sent by the implicit grant exchange.

4. Keep the Questrade block enabled in `config/config.toml` (it is enabled by default):

```toml
[questrade]
enabled = true
client_id_env = "QUESTRADE_CLIENT_ID"
client_secret_env = "QUESTRADE_CLIENT_SECRET"
redirect_uri = "http://localhost:8765/questrade/callback"
scopes = "read_acc"
account_id = ""                 # blank = primary active account
refresh_interval_sec = 300
request_timeout_sec = 10
token_path = "questrade_tokens.json"
```

### 2. Authorize once and save tokens

Rebuild after pulling code that adds the `questrade-auth` console script, then run the interactive
authorization:

```sh
make build
.venv/bin/questrade-auth auth
```

Or, without relying on the console script:

```sh
.venv/bin/python -m agent.questrade auth
```

The command prints a Questrade authorization URL. Open it in a browser, sign in and approve the
request. The browser redirects to `redirect_uri` with `access_token`, `refresh_token` and
`api_server` in the URL fragment (`#...`). Copy the **complete redirected URL** and paste it when
prompted. Tokens are saved atomically to `config.questrade.token_path` relative to the working
directory (`questrade_tokens.json` by default) with mode `0600`. The file is git-ignored.

Verify access:

```sh
.venv/bin/questrade-auth positions
```

Questrade rotates refresh tokens, so the saved file is updated on every refresh; do not edit or
share it.

### 3. Run the service

```sh
make run
```

Startup behavior:

- If the initial Questrade token refresh, account lookup or positions fetch fails, or if the account
  has **no open long positions**, the process exits with an error. There is no fallback to
  `general.tickers` while Questrade is enabled.
- While running, holdings are refreshed every `refresh_interval_sec` seconds. A successful refresh
  with no open long positions is fatal; other refresh failures log an error and keep the last known
  holdings, retrying on the next interval.
- If a refresh changes the symbol set, the model is retrained for the new universe before the new
  holdings are published.
- Set `enabled = false` to use the static `general.tickers` list; then no Questrade credentials or
  token file are needed.

### Docker

The container runs from `/data`, backed by the `screener-data` volume, so tokens live at
`/data/questrade_tokens.json` and survive restarts. Authorize inside the container once:

```sh
make docker-build
docker run --rm -it \
  --env-file .env \
  -v "$PWD/config/config.toml:/config/config.toml:ro" \
  -e SCREENER_CONFIG=/config/config.toml \
  -v screener-data:/data \
  --entrypoint questrade-auth \
  screener:latest auth
```

The `docker run` above overrides the default entrypoint and runs from `/data`. The same `.env` must
be supplied when starting the service (`make docker-run` or `make docker-up` does this
automatically).

## Configuration Reference

All settings live in `config/config.toml` (override the path with `SCREENER_CONFIG`). Unknown keys
raise on load.

### Positions in Decisions

A held position's average entry price adjusts the model probability in log-odds:

- `stop_dist = close * SL_ATR * atr_pct / 100`
- `unrealized_R = (close - average_entry_price) / stop_dist`
- `shift = holding_gamma * clip(unrealized_R, -holding_max_r, holding_max_r)`

The shift is applied to the probability before news adjustment in `agent/decision.py`; the raw
pre-holding probability is retained as `p_technical` and the shift as `holding_shift` in logs.
Defaults: `holding_gamma = 0.20`, `holding_max_r = 3.0`.

## Development

No test suite is required to run the service, but tests live under `tests/`.

```sh
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/ruff check agent/questrade.py tests/test_questrade.py
```

Lint only files you touch; the existing tree is not fully lint-clean. Formatting is line length
100 via `black` / `isort`.
