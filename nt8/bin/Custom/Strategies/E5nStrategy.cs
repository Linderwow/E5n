#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using System.Text;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
using E5nLib;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
	public class E5nStrategy : Strategy
	{
		private static readonly CultureInfo CI = CultureInfo.InvariantCulture;
		private E5nBand band;
		private TimeZoneInfo etZone;
		private string blockNote, logDir, barsDir, statusPath, eventsPath, fillsPath, decisionsPath, liveSince = "", haltNote = "";
		private StreamWriter decisionLog;
		private bool refused, isBacktest, etWarned, halted, undo, addBack, bandOff, barLive, stuckNoted;
		private DateTime dayKey = DateTime.MinValue, lastBarEt = DateTime.MinValue, barDay = DateTime.MinValue, logDay = DateTime.MinValue;
		private double dayStartRealized;
		private int legBand, lastNet, lastMinute, decisionsToday, working, workingBar;
		private DateTime[] rollDates = new DateTime[0];
		private double[] rollOffsets = new double[0];
		private readonly List<string> barBuf = new List<string>();
		private const double OwnHours = 24.0;
		private const string TickHeader = "time_et,price,size,bid,ask,bid_size,ask_size";
		private const string DepthHeader = "time_et,side,op,level,price,size";
		private LineWriter tickW, depthW;
		private double lastBid = double.NaN, lastAsk = double.NaN;
		private long lastBidSize, lastAskSize;
		private E5nSizer sizer;
		private string accountPath;
		private int units = 1;
		private bool targetHit, sizedToday, closedToday, balanceWarned, liveAccount, oneUnit, acctMismatch;
		private int lastAccountPos, carryBar, ownAtStart, ownSaved = int.MinValue;
		private string ownPath;
		private E5nRestart restart = new E5nRestart(0, 0, true);
		private Order carryOrder;
		private double lastBalance = double.NaN;

		protected override void OnStateChange()
		{
			if (State == State.SetDefaults)
			{
				Name								= "E5nStrategy";
				Description							= "E5n: the band leg on one-minute MNQ bars. It trades breakouts beyond the day's volatility band, with the trend, and is flat at 16:00 ET.";
				Calculate							= Calculate.OnBarClose;
				IsUnmanaged							= true;
				IsExitOnSessionCloseStrategy		= true;
				ExitOnSessionCloseSeconds			= 120;
				IsFillLimitOnTouch					= false;
				MaximumBarsLookBack					= MaximumBarsLookBack.TwoHundredFiftySix;
				OrderFillResolution					= OrderFillResolution.Standard;
				Slippage							= 2;
				StartBehavior						= StartBehavior.WaitUntilFlat;
				TimeInForce							= TimeInForce.Day;
				TraceOrders							= false;
				RealtimeErrorHandling				= RealtimeErrorHandling.StopCancelClose;
				BarsRequiredToTrade					= 0;
				IsInstantiatedOnEachOptimizationIteration = true;

				Size			= 1;
				ActivityAfter	= 0;
				WarmupSessions	= 20;
				MaxDailyLoss	= 0;
				WriteDecisions	= true;
				WriteBars		= true;
				WriteTicks		= true;
				WriteDepth		= true;
				UndoBackAdjustment = true;
				AccountMode		= E5nAccountMode.Fixed;
				StartBalance	= 50000;
				TrailingDrawdown = 2500;
				LockAbove		= 100;
				EvalTarget		= 3000;
				CushionPerUnit	= 3000;
				MaxUnits		= 4;
				KnownHighBalance = 0;
				OneUnitUntilLock = true;
			}
			else if (State == State.DataLoaded)
			{
				try   { etZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time"); }
				catch { etZone = null; }
				string acct = Account != null ? Account.Name : "account";
				isBacktest = acct == "Backtest";
				string inst = Instrument != null ? Instrument.MasterInstrument.Name : "inst";
				string root = Path.Combine(Core.Globals.UserDataDir, "e5n");
				if (BarsPeriod == null || BarsPeriod.BarsPeriodType != BarsPeriodType.Minute || BarsPeriod.Value != 1)
					blockNote = string.Format(CI, "the data series is {0} but E5n runs on 1 Minute bars only - set Data Series to Minute, 1 and run again",
						BarsPeriod == null ? "unknown" : BarsPeriod.Value.ToString(CI) + " " + BarsPeriod.BarsPeriodType);
				else if (AccountMode != E5nAccountMode.Fixed && (StartBalance <= 0 || TrailingDrawdown <= 0 || (AccountMode == E5nAccountMode.Evaluation && EvalTarget <= 0) || (AccountMode == E5nAccountMode.Funded && CushionPerUnit <= 0)))
					blockNote = "account mode " + AccountMode + " needs 'Account start balance', 'Trailing drawdown' and " + (AccountMode == E5nAccountMode.Evaluation ? "'Evaluation target'" : "'Funded: cushion per unit'") + " above 0";
				else band = new E5nBand(WarmupSessions, ActivityAfter);
				if (blockNote == null && !isBacktest)
				{
					string other = OtherStrategy();
					if (other != null)
						blockNote = string.Format(CI, "{0} is already active on account {1} - E5n needs an account of its own (a second simulation account, or its own funded account); enable it there", other, acct);
				}
				try
				{
					MergePolicy mp = Instrument.MasterInstrument.MergePolicy;
					if (mp == MergePolicy.UseGlobalSettings || mp == MergePolicy.UseDefault) mp = Core.Globals.MarketDataOptions.GlobalMergePolicy;
					undo = UndoBackAdjustment && mp == MergePolicy.MergeBackAdjusted;
					addBack = mp == MergePolicy.MergeNonBackAdjusted;
					List<DateTime> rd = new List<DateTime>();
					List<double> ro = new List<double>();
					int loaded = Instrument.Expiry.Year * 12 + Instrument.Expiry.Month;
					foreach (Rollover r in Instrument.MasterInstrument.RolloverCollection)
						if (r.ContractMonth.Year * 12 + r.ContractMonth.Month <= loaded) { rd.Add(r.Date.Date); ro.Add(r.Offset); }
					rollDates = rd.ToArray(); rollOffsets = ro.ToArray();
					Print(string.Format(CI, "E5nStrategy: merge policy {0}, {1} rollovers up to {2:MM-yy}; the logs show prices {3}, the band leg sees {4}", mp, rollDates.Length, Instrument.Expiry,
						undo ? "as traded (back-adjustment removed)" : "as loaded", addBack ? "the continuous series (roll offsets added)" : "the series as loaded"));
				}
				catch (Exception ex) { undo = false; addBack = false; Print("E5nStrategy: rollover table not read (" + ex.Message + ") - prices used as loaded"); }
				try
				{
					logDir = Path.Combine(root, "logs");
					Directory.CreateDirectory(logDir);
					string tag = inst + "_" + acct;
					statusPath = Path.Combine(logDir, "E5n_status_" + tag + ".json");
					eventsPath = Path.Combine(logDir, "E5n_events_" + tag + ".txt");
					fillsPath = Path.Combine(logDir, "E5n_fills_" + tag + ".csv");
					decisionsPath = Path.Combine(logDir, "E5n_decisions_" + tag + ".csv");
					if (!isBacktest) accountPath = Path.Combine(logDir, "E5n_account_" + tag + ".json");
					if (!isBacktest) ownPath = Path.Combine(logDir, "E5n_position_" + tag + ".txt");
					if (WriteDecisions)
					{
						string head = "date,time_et,minute,band,net,position,close,adjustment,sessions";
						bool fresh = isBacktest || !File.Exists(decisionsPath);
						if (!fresh)
						{
							string first = "";
							using (StreamReader sr = new StreamReader(new FileStream(decisionsPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))) first = sr.ReadLine() ?? "";
							if (first != head)
							{
								File.Move(decisionsPath, Path.Combine(logDir, "E5n_decisions_" + tag + "_to_" + DateTime.Now.ToString("yyyyMMdd_HHmmss", CI) + ".csv"));
								fresh = true;
							}
						}
						decisionLog = new StreamWriter(new FileStream(decisionsPath, isBacktest ? FileMode.Create : FileMode.Append, FileAccess.Write, FileShare.ReadWrite), Encoding.ASCII);
						if (fresh) decisionLog.WriteLine(head);
					}
					if (Instrument != null)
					{
						string bars = Path.Combine(root, "bars");
						Directory.CreateDirectory(bars);
						StringBuilder sb = new StringBuilder("date,offset" + Environment.NewLine);
						for (int i = 0; i < rollDates.Length; i++) sb.AppendLine(string.Format(CI, "{0:yyyy-MM-dd},{1}", rollDates[i], rollOffsets[i]));
						File.WriteAllText(Path.Combine(bars, "rollovers_" + inst + ".csv"), sb.ToString());
						if (WriteBars && !isBacktest)
						{
							barsDir = Path.Combine(bars, inst + "_" + Instrument.Expiry.ToString("MM-yy", CI));
							Directory.CreateDirectory(barsDir);
						}
						string contract = inst + "_" + Instrument.Expiry.ToString("MM-yy", CI);
						if (WriteTicks && !isBacktest) tickW = new LineWriter(Path.Combine(root, "ticks", contract), TickHeader, "E5nTicks");
						if (WriteDepth && !isBacktest) depthW = new LineWriter(Path.Combine(root, "depth", contract), DepthHeader, "E5nDepth");
					}
				}
				catch (Exception ex) { Print("E5nStrategy: cannot create log files: " + ex.Message); decisionLog = null; barsDir = null; }
				sizer = NewSizer(0.0);
			}
			else if (State == State.Transition)
			{
				working = 0;
				liveSince = ToEt(DateTime.Now).ToString("yyyy-MM-dd HH:mm:ss", CI);
				LogEvent("live", string.Format(CI, "contracts {0}, warm-up sessions {1}, daily loss stop {2:0}, band days {3}, start {4}, on error {5}, account mode {6}, activity after {7}",
					Size, WarmupSessions, MaxDailyLoss, band != null ? band.Days : 0, StartBehavior, RealtimeErrorHandling, AccountText(), ActivityAfter));
			}
			else if (State == State.Realtime)
			{
				targetHit = false; units = 1; oneUnit = false; lastBalance = double.NaN; sizedToday = false; closedToday = false;
				ownAtStart = isBacktest ? 0 : ReadOwn(); ownSaved = int.MinValue;
				restart = new E5nRestart(Position.MarketPosition == MarketPosition.Long ? Position.Quantity : Position.MarketPosition == MarketPosition.Short ? -Position.Quantity : 0, ownAtStart, StartBehavior == StartBehavior.WaitUntilFlat);
				carryOrder = null; acctMismatch = false;
				liveAccount = !isBacktest && AccountMode != E5nAccountMode.Fixed;
				sizer = NewSizer(liveAccount ? ReadHigh() : 0.0);
			}
			else if (State == State.Terminated)
			{
				if (decisionLog != null) { try { decisionLog.Flush(); decisionLog.Dispose(); } catch { } decisionLog = null; }
				if (!barLive) FlushBars();
				if (tickW != null) { tickW.Close(); tickW = null; }
				if (depthW != null) { depthW.Close(); depthW = null; }
				if (liveSince != "")
				{
					int own = Position.MarketPosition == MarketPosition.Long ? Position.Quantity : Position.MarketPosition == MarketPosition.Short ? -Position.Quantity : 0;
					LogEvent("terminated", string.Format(CI, "position {0} x{1}", Position.MarketPosition, Position.Quantity));
					WriteStatus(refused ? "refused" : "terminated");
					if (!isBacktest)
					{
						int mine = restart.Settled ? restart.Managed(own) : ownAtStart;
						if (restart.Settled && carryOrder == null) SaveOwn(mine);
						int left = mine != 0 ? AccountPos(mine) : 0;
						if (left != 0)
						{
							LogEvent("left_open", string.Format(CI, "switched off while {0} - the account is still {1} and nothing manages it; switch E5n on again (it takes the position back) or close it by hand in NinjaTrader", Side(mine), Side(left)), true);
							Alarm(string.Format(CI, "SWITCHED OFF while {0}. The account is still {1} and nothing manages that position now. Switch E5n on again right away - it takes the position back and closes it when the trade ends - or close it by hand in NinjaTrader", Side(mine), Side(left)));
						}
					}
				}
			}
		}

		protected override void OnBarUpdate()
		{
			if (BarsInProgress != 0) return;
			if (blockNote != null)
			{
				if (!refused)
				{
					refused = true; haltNote = "not started: " + blockNote;
					Print("E5nStrategy: NOT STARTED - " + blockNote);
					try { Log("E5nStrategy NOT STARTED: " + blockNote, LogLevel.Error); } catch { }
					LogEvent("start_refused", blockNote, true);
					if (State == State.Realtime) WriteStatus("refused");
					SetState(State.Terminated);
				}
				return;
			}
			DateTime et = ToEt(Time[0]);
			lastBarEt = et;
			DateTime start = et.AddMinutes(-1);
			if (start.Date != dayKey)
			{
				dayKey = start.Date; halted = false; haltNote = ""; decisionsToday = 0; sizedToday = false; closedToday = false;
				dayStartRealized = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
			}
			int cur = Position.MarketPosition == MarketPosition.Long ? Position.Quantity : Position.MarketPosition == MarketPosition.Short ? -Position.Quantity : 0;
			double shift = Adjustment(start.Date);
			double adj = undo ? shift : 0.0, add = addBack ? shift : 0.0;
			int m = start.Hour * 60 + start.Minute, p = m - 569;
			if (m == 570) logDay = E5nCalendar.FullSession(start.Date) ? start.Date : DateTime.MinValue;
			bool row = logDay == start.Date && p % 5 == 0 && p >= 15 && p <= 385;
			if (row) { decisionsToday++; lastMinute = p; }
			legBand = band.OnMinute(et, Open[0] + add, High[0] + add, Low[0] + add, Close[0] + add, Volume[0]);
			if (!bandOff && band.TradingDay && band.OvernightBars == 0)
			{
				bandOff = true;
				string note = "the band leg is OFF: the loaded bars have no overnight session, and it needs the full session (trading hours template CME US Index Futures ETH)";
				Print("E5nStrategy: " + note);
				try { Log("E5nStrategy: " + note, LogLevel.Error); } catch { }
				LogEvent("band_off", note, true);
			}
			if (bandOff) legBand = 0;
			if (MaxDailyLoss > 0 && !halted)
			{
				double dayPnl = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - dayStartRealized
					+ (cur != 0 ? Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]) : 0.0);
				if (dayPnl <= -MaxDailyLoss)
				{
					halted = true;
					haltNote = string.Format(CI, "daily loss stop hit: {0:0} <= -{1:0} at {2:HH:mm} ET", dayPnl, MaxDailyLoss, et);
					Print("E5nStrategy: " + haltNote);
					LogEvent("halt", haltNote);
				}
			}
			if (AccountMode != E5nAccountMode.Fixed && sizer != null) UpdateAccount(m, cur);
			int want = halted || targetHit || m >= 959 || m < 570 ? 0 : legBand * units * Size;
			lastNet = want;
			if (working > 0 && CurrentBar - workingBar >= 2)
			{
				if (!stuckNoted) { stuckNoted = true; LogEvent("order_pending", string.Format(CI, "{0} order(s) still not final after 2 bars - the position is re-read and orders resume", working), true); }
				working = 0;
			}
			if (State == State.Realtime && !isBacktest)
			{
				if (carryOrder != null) CarryResult();
				if (working == 0 && carryOrder == null)
				{
					int acct;
					bool known = TryAccountPos(out acct);
					int act = restart.Step(cur, want, known, acct);
					for (int i = 0; i < restart.Notes.Count; i++)
					{
						LogEvent(restart.Notes[i].Event, restart.Notes[i].Text, true);
						if (restart.Notes[i].Alarm != null) Alarm(restart.Notes[i].Alarm);
					}
					acctMismatch = restart.Mismatch; lastAccountPos = known ? acct : cur;
					if (act == E5nRestart.Live) Trade(cur, want);
					else if (act == E5nRestart.PaperExit) Trade(cur, 0);
					if (restart.Close != 0) CarryClose(restart.Close);
					else if (restart.Settled) SaveOwn(restart.Managed(cur));
				}
			}
			else if (want != cur && working == 0) Trade(cur, want);
			if (row && decisionLog != null && (isBacktest || State == State.Realtime))
			{
				try
				{
					decisionLog.WriteLine(string.Format(CI, "{0:yyyy-MM-dd},{1:HH:mm},{2},{3},{4},{5},{6},{7},{8}", start.Date, et, p, legBand, want, cur, (Close[0] - adj).ToString(CI), adj.ToString(CI), band.Days));
					if (State == State.Realtime) decisionLog.Flush();
				}
				catch { }
			}
			if (barsDir != null) LogBar(et, start, Open[0] - adj, High[0] - adj, Low[0] - adj, Close[0] - adj, Volume[0]);
			if (State == State.Realtime && (row || m >= 959 || acctMismatch)) WriteStatus(acctMismatch ? "account_mismatch" : halted ? "halted" : "running");
		}

		private void UpdateAccount(int m, int cur)
		{
			if (!closedToday && m >= 965 && cur == 0)
			{
				closedToday = true; double b = Balance(); sizer.Close(b);
				if (liveAccount) WriteHigh();
			}
			if (!sizedToday && m >= 570)
			{
				sizedToday = true; double b = Balance(); lastBalance = b; sizer.Close(b); units = sizer.Units(b);
				oneUnit = AccountMode == E5nAccountMode.Funded && OneUnitUntilLock && sizer.Threshold < LockAbove;
				if (oneUnit) units = 1;
				if (sizer.TargetReached(b)) targetHit = true;
				if (liveAccount) WriteHigh();
				LogEvent("sizing", string.Format(CI, "mode {0}, balance {1}, highest close {2:0.00}, threshold {3:0.00}, cushion {4}, units {5} ({6} micros){7}", AccountMode,
					double.IsNaN(b) ? "unknown" : b.ToString("0.00", CI), StartBalance + sizer.High, StartBalance + sizer.Threshold, double.IsNaN(b) ? "unknown" : sizer.Cushion(b).ToString("0.00", CI),
					units, units * Size, targetHit ? ", evaluation target already reached - flat" : oneUnit ? ", 1 unit until the threshold locks" : ""));
			}
			if (AccountMode == E5nAccountMode.Evaluation && !targetHit)
			{
				double b = Balance(); double eq = b + (cur != 0 ? Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]) : 0.0);
				if (!double.IsNaN(b)) lastBalance = b;
				if (sizer.TargetReached(eq))
				{
					targetHit = true;
					string note = string.Format(CI, "evaluation target reached: equity {0:0.00} >= start {1:0} + target {2:0} - flat and no more trades on this account", eq, StartBalance, EvalTarget);
					Print("E5nStrategy: " + note);
					LogEvent("evaluation_target", note);
				}
			}
		}

		private E5nSizer NewSizer(double high)
		{
			return new E5nSizer(AccountMode, StartBalance, TrailingDrawdown, LockAbove, EvalTarget, CushionPerUnit, MaxUnits, Math.Max(high, KnownHighBalance > 0 ? KnownHighBalance - StartBalance : 0.0));
		}

		private double Balance()
		{
			if (State == State.Realtime && !isBacktest)
			{
				double v = double.NaN;
				try { if (Account != null) v = Account.Get(AccountItem.CashValue, Currency.UsDollar); } catch { v = double.NaN; }
				if (v > 0) return v;
				if (!balanceWarned) { balanceWarned = true; LogEvent("balance_missing", "the account's cash value is not available - funded sizing stays at 1 unit and the evaluation target is not watched", true); }
				return double.NaN;
			}
			return StartBalance + SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
		}

		private static double Num(string s, string key)
		{
			int i = s.IndexOf("\"" + key + "\":", StringComparison.Ordinal);
			if (i < 0) return double.NaN;
			i += key.Length + 3; int j = i;
			while (j < s.Length && "0123456789.-+Ee".IndexOf(s[j]) >= 0) j++;
			double v;
			return double.TryParse(s.Substring(i, j - i), NumberStyles.Float, CI, out v) ? v : double.NaN;
		}

		private double ReadHigh()
		{
			try
			{
				if (accountPath == null || !File.Exists(accountPath)) return 0.0;
				string s = File.ReadAllText(accountPath);
				double st = Num(s, "start_balance"), hb = Num(s, "high_balance");
				if (double.IsNaN(st) || double.IsNaN(hb)) return 0.0;
				if (Math.Abs(st - StartBalance) > 0.005)
				{
					LogEvent("account_state", string.Format(CI, "saved state is for start balance {0:0} - ignored, tracking from now with {1:0}", st, StartBalance), true);
					return 0.0;
				}
				return hb - StartBalance;
			}
			catch (Exception ex) { Print("E5nStrategy: account state not read: " + ex.Message); return 0.0; }
		}

		private void WriteHigh()
		{
			if (accountPath == null || sizer == null) return;
			try
			{
				File.WriteAllText(accountPath, string.Format(CI, "{{\"mode\":\"{0}\",\"start_balance\":{1},\"high_balance\":{2},\"updated_et\":\"{3:yyyy-MM-dd HH:mm:ss}\"}}",
					AccountMode, StartBalance.ToString("R", CI), (StartBalance + sizer.High).ToString("R", CI), ToEt(DateTime.Now)));
			}
			catch (Exception ex) { Print("E5nStrategy: account state write failed: " + ex.Message); }
		}

		private string AccountText()
		{
			if (AccountMode == E5nAccountMode.Fixed) return "Fixed";
			if (AccountMode == E5nAccountMode.Evaluation) return string.Format(CI, "Evaluation (start {0:0}, target {1:0})", StartBalance, EvalTarget);
			return string.Format(CI, "Funded (start {0:0}, drawdown {1:0}, lock {2:0}, cushion per unit {3:0}, max units {4}, known high {5:0}, 1 unit until lock {6})", StartBalance, TrailingDrawdown, LockAbove, CushionPerUnit, MaxUnits, KnownHighBalance, OneUnitUntilLock ? "on" : "off");
		}

		private void Trade(int cur, int want)
		{
			workingBar = CurrentBar;
			if (cur > 0 && want < cur)
			{
				Send(OrderAction.Sell, cur - Math.Max(want, 0), "E5nSell");
				if (want < 0) Send(OrderAction.SellShort, -want, "E5nShort");
			}
			else if (cur < 0 && want > cur)
			{
				Send(OrderAction.BuyToCover, Math.Min(want, 0) - cur, "E5nCover");
				if (want > 0) Send(OrderAction.Buy, want, "E5nLong");
			}
			else if (want > cur) Send(OrderAction.Buy, want - cur, "E5nLong");
			else Send(OrderAction.SellShort, cur - want, "E5nShort");
		}

		private void Send(OrderAction action, int quantity, string name)
		{
			if (quantity <= 0) return;
			working++;
			SubmitOrderUnmanaged(0, action, OrderType.Market, quantity, 0, 0, "", name);
		}

		protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity, int filled, double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
		{
			if (order == null || order.Name == null || !order.Name.StartsWith("E5n") || order.Name == "E5nCarry") return;
			if (orderState == OrderState.Filled || orderState == OrderState.Cancelled || orderState == OrderState.Rejected)
			{
				if (working > 0) working--;
				if (orderState == OrderState.Rejected) LogEvent("order_rejected", string.Format(CI, "{0} {1} x{2}: {3} {4}", order.Name, order.OrderAction, quantity, error, comment), true);
			}
		}

		protected override void OnExecutionUpdate(Execution execution, string executionId, double price, int quantity, MarketPosition marketPosition, string orderId, DateTime time)
		{
			if (State != State.Realtime || execution == null || execution.Order == null) return;
			int now = Position.MarketPosition == MarketPosition.Long ? Position.Quantity : Position.MarketPosition == MarketPosition.Short ? -Position.Quantity : 0;
			LogFill(time, execution.Order.Name, execution.Order.OrderAction, quantity, price, now);
			if (!isBacktest && restart.Settled && carryOrder == null) SaveOwn(restart.Managed(now));
		}

		private int ReadOwn()
		{
			try
			{
				if (ownPath == null || !File.Exists(ownPath)) return 0;
				string[] s = File.ReadAllText(ownPath).Trim().Split(',');
				int v; DateTime at;
				if (s.Length < 3 || s[2] != Instrument.FullName) return 0;
				if (!DateTime.TryParseExact(s[1], "yyyy-MM-dd HH:mm:ss", CI, DateTimeStyles.None, out at)) return 0;
				double age = (ToEt(DateTime.Now) - at).TotalHours;
				if (age < -1.0 || age > OwnHours) return 0;
				return int.TryParse(s[0], NumberStyles.Integer, CI, out v) ? v : 0;
			}
			catch { return 0; }
		}

		private void SaveOwn(int pos)
		{
			if (ownPath == null || pos == ownSaved) return;
			try
			{
				File.WriteAllText(ownPath, string.Format(CI, "{0},{1:yyyy-MM-dd HH:mm:ss},{2}", pos, ToEt(DateTime.Now), Instrument.FullName));
				ownSaved = pos;
			}
			catch (Exception ex) { Print("E5nStrategy: position file write failed: " + ex.Message); }
		}

		private void LogFill(DateTime time, string name, OrderAction action, int quantity, double price, int after)
		{
			if (fillsPath == null) return;
			try
			{
				if (!File.Exists(fillsPath)) File.WriteAllText(fillsPath, "time_et,order,action,quantity,price,position_after" + Environment.NewLine);
				File.AppendAllText(fillsPath, string.Format(CI, "{0:yyyy-MM-dd HH:mm:ss.fff},{1},{2},{3},{4},{5}{6}", ToEt(time), name, action, quantity, price, after, Environment.NewLine));
			}
			catch (Exception ex) { Print("E5nStrategy: fill log write failed: " + ex.Message); }
		}

		private bool TryAccountPos(out int pos)
		{
			pos = 0;
			try
			{
				if (PositionAccount == null) return false;
				pos = PositionAccount.MarketPosition == MarketPosition.Long ? PositionAccount.Quantity : PositionAccount.MarketPosition == MarketPosition.Short ? -PositionAccount.Quantity : 0;
				return true;
			}
			catch { pos = 0; return false; }
		}

		private void CarryClose(int held)
		{
			try
			{
				carryBar = CurrentBar;
				carryOrder = Account.CreateOrder(Instrument, held > 0 ? OrderAction.Sell : OrderAction.BuyToCover, OrderType.Market, OrderEntry.Automated, TimeInForce.Day,
					Math.Abs(held), 0, 0, string.Empty, "E5nCarry", NinjaTrader.Core.Globals.MaxDate, null);
				Account.Submit(new[] { carryOrder });
			}
			catch (Exception ex)
			{
				carryOrder = null;
				LogEvent("carry_failed", string.Format(CI, "the order that closes the account's {0} could not be sent ({1}) - close it by hand in NinjaTrader", Side(held), ex.Message), true);
				Alarm(string.Format(CI, "The order that closes the account's {0} could not be sent. Close that position by hand in NinjaTrader", Side(held)));
			}
		}

		private void CarryResult()
		{
			Order o = carryOrder;
			OrderState s = o.OrderState;
			if (s == OrderState.Filled)
			{
				carryOrder = null;
				LogFill(o.Time, "E5nCarry", o.OrderAction, o.Filled, o.AverageFillPrice, 0);
				LogEvent("carry_closed", string.Format(CI, "{0} {1} at {2} - the account's position from before the restart is closed", o.OrderAction, o.Filled, o.AverageFillPrice), true);
				return;
			}
			bool final = s == OrderState.Rejected || s == OrderState.Cancelled;
			if (!final && CurrentBar - carryBar < 2) return;
			carryOrder = null;
			if (!final) { try { Account.Cancel(new[] { o }); } catch { } }
			int acct;
			bool known = TryAccountPos(out acct);
			if (o.Filled > 0) LogFill(o.Time, "E5nCarry", o.OrderAction, o.Filled, o.AverageFillPrice, known ? acct : 0);
			if (!final && known && acct == 0)
			{
				LogEvent("carry_closed", string.Format(CI, "the account is flat - the close order's state reads {0} after 2 bars", s), true);
				return;
			}
			LogEvent("carry_failed", string.Format(CI, "the order that closes the account's position from before the restart is {0}, the account is {1} - close the account's position by hand in NinjaTrader", s, known ? Side(acct) : "not readable"), true);
			Alarm(string.Format(CI, "The order that closes the account's position from before the restart is {0}. Check the account and close that position by hand in NinjaTrader", s));
		}

		protected override void OnMarketData(MarketDataEventArgs e)
		{
			if (tickW == null || State != State.Realtime || e == null) return;
			if (e.MarketDataType == MarketDataType.Bid) { lastBid = e.Price; lastBidSize = e.Volume; return; }
			if (e.MarketDataType == MarketDataType.Ask) { lastAsk = e.Price; lastAskSize = e.Volume; return; }
			if (e.MarketDataType != MarketDataType.Last) return;
			tickW.Queue.Enqueue(string.Format(CI, "{0:yyyy-MM-dd HH:mm:ss.fff},{1},{2},{3},{4},{5},{6}", ToEt(e.Time), e.Price, e.Volume, lastBid, lastAsk, lastBidSize, lastAskSize));
		}

		protected override void OnMarketDepth(MarketDepthEventArgs e)
		{
			if (depthW == null || State != State.Realtime || e == null) return;
			string side = e.MarketDataType == MarketDataType.Bid ? "B" : e.MarketDataType == MarketDataType.Ask ? "A" : null;
			if (side == null) return;
			string op = e.Operation == Operation.Add ? "A" : e.Operation == Operation.Update ? "U" : "R";
			depthW.Queue.Enqueue(string.Format(CI, "{0:yyyy-MM-dd HH:mm:ss.fff},{1},{2},{3},{4},{5}", ToEt(e.Time), side, op, e.Position, e.Price, e.Volume));
		}

		private sealed class LineWriter
		{
			public readonly System.Collections.Concurrent.ConcurrentQueue<string> Queue = new System.Collections.Concurrent.ConcurrentQueue<string>();
			public long Written, Errors;
			private volatile bool stop;
			private readonly string dir, header;
			private readonly System.Threading.Thread thread;

			public LineWriter(string dir, string header, string name)
			{
				this.dir = dir; this.header = header;
				Directory.CreateDirectory(dir);
				thread = new System.Threading.Thread(Run);
				thread.IsBackground = true;
				thread.Name = name;
				thread.Start();
			}

			public void Close()
			{
				stop = true;
				try { thread.Join(3000); } catch { }
			}

			private void Run()
			{
				string day = null; StreamWriter w = null; string line;
				while (true)
				{
					bool any = false;
					try
					{
						while (Queue.TryDequeue(out line))
						{
							any = true;
							string d = line.Substring(0, 10);
							if (d != day || w == null)
							{
								if (w != null) { w.Flush(); w.Dispose(); }
								day = d; string path = Path.Combine(dir, d + ".csv"); bool fresh = !File.Exists(path);
								w = new StreamWriter(new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite), Encoding.ASCII);
								if (fresh) w.WriteLine(header);
							}
							w.WriteLine(line); System.Threading.Interlocked.Increment(ref Written);
						}
						if (any && w != null) w.Flush();
					}
					catch (Exception)
					{
						System.Threading.Interlocked.Increment(ref Errors);
						try { if (w != null) w.Dispose(); } catch { }
						w = null;
					}
					if (stop && Queue.IsEmpty) break;
					System.Threading.Thread.Sleep(250);
				}
				try { if (w != null) { w.Flush(); w.Dispose(); } } catch { }
			}
		}

		private void LogBar(DateTime et, DateTime start, double o, double h, double l, double c, double v)
		{
			for (int i = 0; i < rollDates.Length; i++) if (rollDates[i] > start.Date) return;
			if (start.Date != barDay)
			{
				if (!barLive) FlushBars();
				barDay = start.Date; barBuf.Clear(); barLive = false;
			}
			string line = string.Format(CI, "{0:yyyy-MM-dd HH:mm},{1},{2},{3},{4},{5}", et, o, h, l, c, v);
			if (State != State.Realtime) { barBuf.Add(line); return; }
			try
			{
				if (!barLive) { FlushBars(); barLive = true; }
				string path = Path.Combine(barsDir, barDay.ToString("yyyy-MM-dd", CI) + ".csv");
				if (!File.Exists(path)) File.WriteAllText(path, "time_et,open,high,low,close,volume" + Environment.NewLine);
				File.AppendAllText(path, line + Environment.NewLine);
			}
			catch (Exception ex) { Print("E5nStrategy: bar log write failed: " + ex.Message); }
		}

		private void FlushBars()
		{
			if (barsDir == null || barBuf.Count == 0 || barDay == DateTime.MinValue) return;
			try
			{
				string path = Path.Combine(barsDir, barDay.ToString("yyyy-MM-dd", CI) + ".csv");
				int have = File.Exists(path) ? File.ReadAllLines(path).Length - 1 : -1;
				if (have < barBuf.Count)
				{
					StringBuilder sb = new StringBuilder("time_et,open,high,low,close,volume" + Environment.NewLine);
					for (int i = 0; i < barBuf.Count; i++) sb.AppendLine(barBuf[i]);
					File.WriteAllText(path, sb.ToString());
				}
			}
			catch (Exception ex) { Print("E5nStrategy: bar log write failed: " + ex.Message); }
			barBuf.Clear();
		}

		private string OtherStrategy()
		{
			try
			{
				if (Account == null) return null;
				lock (Account.Strategies)
				{
					foreach (StrategyBase s in Account.Strategies)
						if (!ReferenceEquals(s, this) && (s.State == State.Realtime || s.State == State.Historical || s.State == State.Transition))
							return s.GetType().Name + (s.Instrument != null ? " on " + s.Instrument.FullName : "");
				}
			}
			catch (Exception ex) { Print("E5nStrategy: strategy list read failed: " + ex.Message); }
			return null;
		}

		private double Adjustment(DateTime date)
		{
			double s = 0;
			for (int i = 0; i < rollDates.Length; i++) if (rollDates[i] > date) s += rollOffsets[i];
			return s;
		}

		private DateTime ToEt(DateTime t)
		{
			if (etZone == null) return t;
			try { return TimeZoneInfo.ConvertTime(DateTime.SpecifyKind(t, DateTimeKind.Unspecified), Core.Globals.GeneralOptions.TimeZoneInfo, etZone); }
			catch (Exception ex)
			{
				if (!etWarned) { etWarned = true; Print("E5nStrategy: ET conversion failed, using platform time: " + ex.Message); }
				return t;
			}
		}

		private int AccountPos(int fallback)
		{
			try
			{
				if (PositionAccount != null)
					return PositionAccount.MarketPosition == MarketPosition.Long ? PositionAccount.Quantity : PositionAccount.MarketPosition == MarketPosition.Short ? -PositionAccount.Quantity : 0;
			}
			catch { }
			return fallback;
		}

		private static string Side(int n)
		{
			return n > 0 ? "long " + n.ToString(CI) : n < 0 ? "short " + (-n).ToString(CI) : "flat";
		}

		private void Alarm(string note)
		{
			string text = "E5nStrategy" + (Account != null ? " on " + Account.Name : "") + ": " + note;
			try { Print(text); } catch { }
			try { Log(text, LogLevel.Alert); } catch { }
		}

		private void LogEvent(string evt, string detail, bool force = false)
		{
			if (eventsPath == null || (liveSince == "" && !force) || (isBacktest && !force)) return;
			try
			{
				File.AppendAllText(eventsPath, string.Format(CI, "{0:yyyy-MM-dd HH:mm:ss}|{1}|{2}|{3}{4}", ToEt(DateTime.Now), evt,
					Account != null ? Account.Name : "", (detail ?? "").Replace("\r", " ").Replace("\n", " ").Replace("|", "/"), Environment.NewLine));
			}
			catch (Exception ex) { Print("E5nStrategy: event log write failed: " + ex.Message); }
		}

		private void WriteStatus(string state)
		{
			if (statusPath == null || isBacktest) return;
			try
			{
				bool connected = Account != null && Account.Connection != null && Account.Connection.Status == ConnectionStatus.Connected;
				string json = string.Format(CI,
					"{{\"state\":\"{0}\",\"updated_et\":\"{1:yyyy-MM-dd HH:mm:ss}\",\"last_bar\":\"{2:yyyy-MM-dd HH:mm:ss}\",\"account\":\"{3}\",\"instrument\":\"{4}\",\"position\":\"{5}\",\"quantity\":{6},\"net_target\":{7},\"band_target\":{8},\"last_minute\":{9},\"band_days\":{10},\"warm\":{11},\"decisions_today\":{12},\"band_off\":{13},\"max_daily_loss\":{14},\"halt_note\":\"{15}\",\"connected\":{16},\"live_since\":\"{17}\"}}",
					state, ToEt(DateTime.Now), lastBarEt, Account != null ? Account.Name : "", Instrument != null ? Instrument.FullName : "", Position.MarketPosition, Position.Quantity,
					lastNet, legBand, lastMinute, band != null ? band.Days : 0, band != null && band.Days >= WarmupSessions ? "true" : "false", decisionsToday, bandOff ? "true" : "false", MaxDailyLoss,
					(haltNote ?? "").Replace("\\", "/").Replace("\"", "'"), connected ? "true" : "false", liveSince);
				LineWriter tw = tickW, dw = depthW;
				json = json.Substring(0, json.Length - 1) + string.Format(CI, ",\"ticks_written\":{0},\"tick_errors\":{1},\"tick_queue\":{2},\"depth_written\":{3},\"depth_errors\":{4},\"depth_queue\":{5}}}",
					tw != null ? System.Threading.Interlocked.Read(ref tw.Written) : 0, tw != null ? System.Threading.Interlocked.Read(ref tw.Errors) : 0, tw != null ? tw.Queue.Count : 0,
					dw != null ? System.Threading.Interlocked.Read(ref dw.Written) : 0, dw != null ? System.Threading.Interlocked.Read(ref dw.Errors) : 0, dw != null ? dw.Queue.Count : 0);
				bool sized = sizer != null && AccountMode != E5nAccountMode.Fixed;
				json = json.Substring(0, json.Length - 1) + string.Format(CI, ",\"account_mode\":\"{0}\",\"units\":{1},\"balance\":{2},\"threshold_balance\":{3},\"cushion\":{4},\"target_reached\":{5},\"one_unit\":{6},\"size\":{7},\"account_position\":{8},\"account_mismatch\":{9},\"band_activity\":{10},\"band_fallback_today\":{11},\"paper\":{12},\"carry\":{13}}}", AccountMode, units,
					sized && !double.IsNaN(lastBalance) ? lastBalance.ToString("0.00", CI) : "null", sized ? (StartBalance + sizer.Threshold).ToString("0.00", CI) : "null",
					sized && !double.IsNaN(lastBalance) ? sizer.Cushion(lastBalance).ToString("0.00", CI) : "null", targetHit ? "true" : "false", oneUnit ? "true" : "false", Size, lastAccountPos, acctMismatch ? "true" : "false", ActivityAfter, band != null && band.Fallback ? "true" : "false", restart.Paper ? "true" : "false", restart.Carry);
				File.WriteAllText(statusPath, json);
			}
			catch (Exception ex) { Print("E5nStrategy: status write failed: " + ex.Message); }
		}

		#region Properties
		[NinjaScriptProperty] [Range(1, 50)] [Display(Name = "Contracts", Description = "Micros the band leg trades. In Funded mode times the day's units.", GroupName = "1. E5n", Order = 0)] public int Size { get; set; }
		[NinjaScriptProperty] [Range(0, 10)] [Display(Name = "Activity after quiet sessions", Description = "0 = off (as tested). For a funded account that must show a trade every few sessions: once the band leg has gone this many sessions in a row without a trade, its band is the 09:30 open / prior close level itself (no added width) until a session trades; entry times, trend checks and exits are unchanged. Leave 0 on a simulation or evaluation account.", GroupName = "1. E5n", Order = 3)] public int ActivityAfter { get; set; }
		[NinjaScriptProperty] [Range(0, 250)] [Display(Name = "Warm-up sessions", Description = "Complete 09:30-16:00 ET sessions needed in the loaded history before the first trade (20 fills every look-back).", GroupName = "1. E5n", Order = 4)] public int WarmupSessions { get; set; }
		[NinjaScriptProperty] [Range(0, 100000)] [Display(Name = "Daily loss stop ($, 0 = off)", Description = "Flat for the rest of the day once the day's realized plus open loss reaches this amount. 0 = as tested.", GroupName = "1. E5n", Order = 5)] public double MaxDailyLoss { get; set; }
		[NinjaScriptProperty] [Display(Name = "Write decision log", Description = "Every 5-minute decision to e5n\\logs (a backtest overwrites its own file).", GroupName = "1. E5n", Order = 8)] public bool WriteDecisions { get; set; }
		[NinjaScriptProperty] [Display(Name = "Write 1-minute bars", Description = "The one-minute bars the strategy sees, one file a day in e5n\\bars, for the nightly forward ledger (not in a backtest).", GroupName = "1. E5n", Order = 9)] public bool WriteBars { get; set; }
		[NinjaScriptProperty] [Display(Name = "Write ticks", Description = "Every trade with the bid, the ask and their sizes at that moment, one file a day in e5n\\ticks, for order-flow research (not in a backtest).", GroupName = "1. E5n", Order = 10)] public bool WriteTicks { get; set; }
		[NinjaScriptProperty] [Display(Name = "Write order book", Description = "Every change of the 10-level order book (side, add / update / remove, level, price, size), one file a day in e5n\\depth, for order-book research (not in a backtest).", GroupName = "1. E5n", Order = 12)] public bool WriteDepth { get; set; }
		[NinjaScriptProperty] [Display(Name = "Undo back-adjustment", Description = "With merge policy 'Merge back adjusted' NinjaTrader shifts older contracts' prices; the bar and decision logs are written with prices as traded (the shift removed with the instrument's rollover offsets). The band leg always runs on the continuous series. Leave on.", GroupName = "1. E5n", Order = 11)] public bool UndoBackAdjustment { get; set; }
		[NinjaScriptProperty] [Display(Name = "Account mode", Description = "Fixed = 'Contracts' as it is. Evaluation = 'Contracts' until the account reaches start + target, then flat for good (the pass is kept). Funded = 'Contracts' times units: 1 unit per 'cushion per unit' of balance above the trailing-drawdown threshold, at least 1 and at most 'max units', set once a day at 09:30 ET.", GroupName = "2. Account", Order = 1)] public E5nAccountMode AccountMode { get; set; }
		[NinjaScriptProperty] [Range(0, 10000000)] [Display(Name = "Account start balance ($)", Description = "The account's starting balance (Bulenox 50K: 50000).", GroupName = "2. Account", Order = 2)] public double StartBalance { get; set; }
		[NinjaScriptProperty] [Range(0, 1000000)] [Display(Name = "Trailing drawdown ($)", Description = "How far the end-of-day threshold trails the highest end-of-day balance (Bulenox 50K: 2500).", GroupName = "2. Account", Order = 3)] public double TrailingDrawdown { get; set; }
		[NinjaScriptProperty] [Range(-1000000, 1000000)] [Display(Name = "Drawdown lock above start ($)", Description = "The threshold stops trailing once it reaches start + this amount (Bulenox: 100).", GroupName = "2. Account", Order = 4)] public double LockAbove { get; set; }
		[NinjaScriptProperty] [Range(0, 1000000)] [Display(Name = "Evaluation target ($)", Description = "Profit target of the evaluation (Bulenox 50K: 3000). Evaluation mode only.", GroupName = "2. Account", Order = 5)] public double EvalTarget { get; set; }
		[NinjaScriptProperty] [Range(0, 1000000)] [Display(Name = "Funded: cushion per unit ($)", Description = "Balance above the threshold needed for each unit (best at realistic fill costs: 3000; the build-4 tests used 2500). Funded mode only.", GroupName = "2. Account", Order = 6)] public double CushionPerUnit { get; set; }
		[NinjaScriptProperty] [Range(1, 20)] [Display(Name = "Funded: max units", Description = "Most units at once (as tested: 4). Funded mode only.", GroupName = "2. Account", Order = 7)] public int MaxUnits { get; set; }
		[NinjaScriptProperty] [Range(0, 10000000)] [Display(Name = "Highest end-of-day balance ($, 0 = tracked)", Description = "Only if the account traded before E5n ran on it: its highest end-of-day balance so far, from the statement. E5n keeps track from then on in e5n\\logs\\E5n_account_*.json.", GroupName = "2. Account", Order = 8)] public double KnownHighBalance { get; set; }
		[NinjaScriptProperty] [Display(Name = "Funded: 1 unit until the lock", Description = "Funded mode only: trade 1 unit until the trailing-drawdown threshold locks (start + 'drawdown lock above start'), then 'Contracts' times units. Fixed and Evaluation modes ignore it.", GroupName = "2. Account", Order = 9)] public bool OneUnitUntilLock { get; set; }
		#endregion
	}
}
