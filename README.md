# E5n

A NinjaTrader 8 strategy for the Micro E-mini Nasdaq-100 (MNQ). On one-minute bars it trades breakouts beyond a band built from the
typical move at each time of day over the last 14 sessions, on the side of the trend, and leaves when price falls back inside. It is
flat at 16:00 ET and never holds overnight.

**Status: experimental.** The rules passed their historical tests and the first weeks on unseen data were positive, which is far too
short to prove anything. Treat it as a forward-test candidate, run it in the Strategy Analyzer and on a simulation account, and do not
assume the backtest will repeat.

Earlier versions carried a second leg driven by a gradient-boosted forecast model. It passed its historical tests and then lost on
unseen data, so it was removed; the code is in the history of this repository.

## What is here

| Path | What it is |
|---|---|
| `nt8/bin/Custom/AddOns/E5nCore.cs` | The engine: the band rules, the account sizing, the exchange calendar, the restart rules. Plain C#, no NinjaTrader types. |
| `nt8/bin/Custom/Strategies/E5nStrategy.cs` | The NinjaTrader strategy: orders, guards and its own logs. |

## Python tooling

NinjaTrader runs C# only, so the strategy is C#. Everything around it is Python 3.12 (pandas, numpy, pyarrow).

| Path | What it is |
|---|---|
| `ops/e5n_daily.py` | The nightly job: scores the rules on the day's one-minute bars, keeps the forward ledger, cross-checks the strategy's own logs, writes the status file and the trade map. `--help` describes it. |
| `ops/e5n_band.py`, `e5n_calendar.py` | Python twins of the engine: the band rules and the exchange calendar. |
| `ops/e5n_account.py` | Python twin of the account modes (evaluation stand-down, funded sizing from the cushion). |
| `ops/e5n_health.py`, `e5n_checkpoints.py`, `e5n_map.py` | Live checks, forward-test decision lines, the trade map. |
| `ops/e5n_target.py` | Two exit ideas followed on paper next to the rules as traded (a profit target; a stop with a target). Not traded. |
| `ops/e5n_moc.py` | Records the closing-auction imbalance figures for later research. |
| `ops/e5n_features.py`, `e5n_model.py`, `e5n_train.py` | Indicators, tree-model evaluator and training of the removed forecast leg. Kept because the research scripts import them. |
| `ops/*_test.py` | Standalone test scripts, each prints ALL PASS (`e5n_restart_test.py`: the restart rules, case by case). |
| `ops/research/` | The research behind every decision, including the variants that were tested and rejected. |

The data these scripts read is not in the repository.

## How it trades

Data: one-minute MNQ bars with the full trading session loaded; the rules run on 5-minute bars built from them. Half days and
exchange holidays are skipped.

- Band: the higher of the 09:30 open and the prior close, plus the average absolute move from the open at that time of day over the
  last 14 sessions; and the mirror image below the lower of the two.
- Entries at 10:00, 10:30 ... 15:30 ET except 12:00, 12:30 and 13:00: long on a close above the upper band, short below the lower.
  The close must be on the same side of the EMA 20 of regular-session closes, and the EMA 50 must be on that side of the EMA 200
  (5-minute bars of the full session).
- Exits: 4 five-minute closes in a row back inside the band or the session VWAP, or a close 3 x ATR(14) away from the best close
  since entry. After an exit it may enter again at the next half hour.
- Flat at 16:00 ET. Decisions are made at the close of a bar and orders fill at the next bar's open.

## Install

1. Close any open position of other strategies before compiling.
2. Copy `nt8/bin/Custom/AddOns/E5nCore.cs` to `Documents\NinjaTrader 8\bin\Custom\AddOns\`.
3. Copy `nt8/bin/Custom/Strategies/E5nStrategy.cs` to `Documents\NinjaTrader 8\bin\Custom\Strategies\`.
4. In NinjaTrader open the NinjaScript Editor and press F5.

## Strategy Analyzer

- Strategy `E5nStrategy`, instrument MNQ (current contract), type Minute, value 1, default trading hours (the full session).
- Slippage 2 ticks, commission included.
- The defaults are the tested setup: 1 contract, warm-up 20 sessions.
- The first 20 complete sessions after the start date are warm-up and take no trades.

NinjaTrader's default merge policy shifts the prices of older contracts. The rules run on that continuous series; the strategy's
bar and decision logs are written with prices as traded, the shift removed with the instrument's rollover offsets
("Undo back-adjustment").

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| Contracts | 1 | Micros traded. In Funded mode times the day's units. |
| Activity after quiet sessions | 0 | 0 is off, as tested. N: once N sessions in a row have passed without a trade, the band is the 09:30 open / prior close level itself (no added width) until a session trades. For a funded account that must show a trade every few sessions; leave 0 on a simulation or evaluation account. |
| Warm-up sessions | 20 | Complete sessions needed in the loaded history before the first trade. |
| Daily loss stop | 0 | Flat for the rest of the day once the day's loss reaches this many dollars. 0 is off, as tested. |
| Write decision log | on | Every 5-minute decision to `Documents\NinjaTrader 8\e5n\logs`. |
| Write 1-minute bars | on | The bars the strategy sees, one file a day in `Documents\NinjaTrader 8\e5n\bars` (not in a backtest). |
| Write ticks | on | Every trade with the bid, the ask and their sizes at that moment, one file a day in `Documents\NinjaTrader 8\e5n\ticks` (not in a backtest; written on a background thread, about 60 MB a day). |
| Undo back-adjustment | on | See above. |
| Write order book | on | Every change of the 10-level order book (side, add / update / remove, level, price, size), one file a day in `Documents\NinjaTrader 8\e5n\depth` (not in a backtest; background thread; the nightly job compresses finished days). |

### Account (group "2. Account")

| Parameter | Default | Meaning |
|---|---|---|
| Account mode | Fixed | `Fixed`: Contracts as it is. `Evaluation`: Contracts until the account reaches start + target, then flat for good, so a passed evaluation is not given back. `Funded`: Contracts times a number of units, set once a day at 09:30 ET from the cushion (see below). |
| Account start balance | 50000 | The account's starting balance. |
| Trailing drawdown | 2500 | How far the end-of-day threshold trails the highest end-of-day balance. |
| Drawdown lock above start | 100 | The threshold stops trailing once it reaches start + this amount. |
| Evaluation target | 3000 | Profit target. Evaluation mode only. |
| Funded: cushion per unit | 3000 | Funded mode: units = balance above the threshold divided by this, rounded down, at least 1. |
| Funded: max units | 4 | Funded mode: the most units at once. |
| Funded: 1 unit until the lock | on | Funded mode only: 1 unit until the trailing-drawdown threshold locks at start + the lock amount, then Contracts times units. With a cushion per unit above the trailing drawdown (the default) the size is 1 unit before the lock anyway; the setting matters only with a smaller cushion per unit. |
| Highest end-of-day balance | 0 | Only for an account that traded before E5n ran on it: its highest end-of-day balance so far. 0 = E5n tracks it from the start (kept in `e5n\logs\E5n_account_*.json`). |

The defaults are a 50K account with a $2,500 end-of-day trailing drawdown that locks at start + $100 and a $3,000 target;
check them against your own account's rules. With Contracts 1 and 3 units the strategy trades 3 micros. In a backtest the balance
is the start balance plus the strategy's own profit. Live, it is the account's cash value; if NinjaTrader cannot read it, Funded
stays at 1 unit and Evaluation does not watch the target (both logged). Every daily sizing is written to the event log.

## Running live or on simulation

Give the strategy an account of its own. It refuses to start on an account where another strategy is already active.
It writes its own status, decision, fill and event files to `Documents\NinjaTrader 8\e5n\logs`.

NinjaTrader switches a strategy off when its connection is disconnected by hand, when the code is recompiled and when Enabled is
unticked, and it does not switch it on again. If that happens while the strategy holds a trade, the position stays open in the
account with nothing managing it. The strategy then raises a NinjaTrader alert ("SWITCHED OFF while long 1 ...") and writes a
`left_open` line to its event log: switch it on again, or close the position by hand.

Switched on again, the strategy replays the session and NinjaTrader fills its orders on paper until that replayed trade has ended
(start behavior "Wait until flat", the default; with another start behavior none of the following applies). The strategy therefore
looks at the account itself on its first live bar:

- the rules are still in the trade and the account holds that position: the strategy keeps it (`carry` in the event log) and, when
  the rules leave the trade, closes it with a real market order named `E5nCarry` (`carry_close`, then `carry_closed` with the price);
- the rules have left the trade and the account still holds exactly the position the strategy had when it was switched off (kept in
  `E5n_position_<instrument>_<account>.txt`, valid for 24 hours and that contract): that position is closed with a real order at
  once (`orphan_close`);
- the account is flat: the replayed trade is followed on paper only (`paper`) and live orders resume after it.

A position in the account that the strategy cannot place - another size, the other side, nothing saved - is never touched: the
strategy sends no orders and says so in a second alert ("NOT TRADING ..."); it resumes by itself once the account is flat. A close
order that is rejected or not filled within two bars is cancelled and raises an alert (`carry_failed`). When the account cannot be
read at the start, or reads flat although a position was saved, the strategy sends nothing for up to three bars before it decides.

Two limits: a restart within the minute after the strategy's own entry can make NinjaTrader send the replayed entry order again
(the account is then double and the strategy stops with the "NOT TRADING" alert); and a position of the strategy must not be closed
by hand while the strategy is enabled - untick Enabled first, close it, tick Enabled again.

## Risk

Futures trading can lose more than the account holds. Nothing here is advice.
