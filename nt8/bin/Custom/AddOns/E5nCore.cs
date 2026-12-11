using System;
using System.Collections.Generic;
using System.Globalization;

namespace E5nLib
{
	public static class E5nCalendar
	{
		static DateTime NthWeekday(int y, int m, DayOfWeek wd, int n)
		{
			DateTime d = new DateTime(y, m, 1);
			return d.AddDays(((int)wd - (int)d.DayOfWeek + 7) % 7 + 7 * (n - 1));
		}

		static DateTime LastWeekday(int y, int m, DayOfWeek wd)
		{
			DateTime d = new DateTime(y, m, DateTime.DaysInMonth(y, m));
			return d.AddDays(-(((int)d.DayOfWeek - (int)wd + 7) % 7));
		}

		static DateTime Observed(DateTime d)
		{
			if (d.DayOfWeek == DayOfWeek.Saturday) return d.AddDays(-1);
			if (d.DayOfWeek == DayOfWeek.Sunday) return d.AddDays(1);
			return d;
		}

		static DateTime Easter(int year)
		{
			int a = year % 19, b = year / 100, c = year % 100, d = b / 4, e = b % 4, f = (b + 8) / 25, g = (b - f + 1) / 3;
			int h = (19 * a + b - d - g + 15) % 30, i = c / 4, k = c % 4, l = (32 + 2 * e + 2 * i - h - k) % 7, m = (a + 11 * h + 22 * l) / 451;
			return new DateTime(year, (h + l - 7 * m + 114) / 31, (h + l - 7 * m + 114) % 31 + 1);
		}

		public static bool IsShortDay(DateTime d)
		{
			d = d.Date; int y = d.Year;
			DateTime tg = NthWeekday(y, 11, DayOfWeek.Thursday, 4);
			if (d == NthWeekday(y, 1, DayOfWeek.Monday, 3) || d == NthWeekday(y, 2, DayOfWeek.Monday, 3) || d == LastWeekday(y, 5, DayOfWeek.Monday)
				|| d == Observed(new DateTime(y, 7, 4)) || d == NthWeekday(y, 9, DayOfWeek.Monday, 1) || d == tg || d == tg.AddDays(1)) return true;
			if (y >= 2022 && d == Observed(new DateTime(y, 6, 19))) return true;
			DateTime j4 = new DateTime(y, 7, 4);
			if (j4.DayOfWeek != DayOfWeek.Saturday && j4.DayOfWeek != DayOfWeek.Sunday && j4.DayOfWeek != DayOfWeek.Monday && d == j4.AddDays(-1)) return true;
			DateTime x = new DateTime(y, 12, 24);
			if (x.DayOfWeek != DayOfWeek.Saturday && x.DayOfWeek != DayOfWeek.Sunday && new DateTime(y, 12, 25).DayOfWeek != DayOfWeek.Saturday && d == x) return true;
			return false;
		}

		public static bool IsClosed(DateTime d)
		{
			d = d.Date; int y = d.Year;
			if (d == Easter(y).AddDays(-2)) return true;
			DateTime x = new DateTime(y, 12, 25);
			DateTime xo = x.DayOfWeek == DayOfWeek.Saturday ? x.AddDays(-1) : x.DayOfWeek == DayOfWeek.Sunday ? x.AddDays(1) : x;
			if (d == xo) return true;
			DateTime ny = new DateTime(y, 1, 1);
			if (ny.DayOfWeek != DayOfWeek.Saturday && ny.DayOfWeek != DayOfWeek.Sunday) return d == ny;
			if (ny.DayOfWeek == DayOfWeek.Sunday) return d == ny.AddDays(1);
			return false;
		}

		public static bool FullSession(DateTime d)
		{
			return d.DayOfWeek != DayOfWeek.Saturday && d.DayOfWeek != DayOfWeek.Sunday && !IsClosed(d) && !IsShortDay(d);
		}
	}

	public sealed class E5nBand
	{
		public const int Look = 14, Gate = 4, Slots = 78;
		public const double Chandelier = 3.0, A20 = 2.0 / 21.0, A50 = 2.0 / 51.0, A200 = 2.0 / 201.0;

		readonly int warmup, activity;
		long bars5;
		double e50, e200, atr, lastClose5;
		bool hasBar;
		DateTime barEnd;
		double bo, bh, bl, bc, bv;
		DateTime day = DateTime.MinValue;
		bool dayOn, dayTrade, hasEma, hasEmaSnap;
		int nb, dir, viol, pendTarget, dry;
		double o0, hi, lo, cumTpV, cumV, ema20, ema20Snap, dayLast, prevClose = double.NaN;
		readonly double[][] hist = new double[Look][];
		int histCount, histHead;
		double[] cur = new double[Slots];
		readonly double[] sg = new double[Slots];
		bool pend, pendEntry;
		double size, refPx, entryPx, ext, points, sides;

		public int Target { get; private set; }
		public int Days { get; private set; }
		public long OvernightBars { get; private set; }
		public bool TradingDay { get { return dayOn && dayTrade; } }
		public int Activity { get { return activity; } }
		public int QuietSessions { get { return dry; } }
		public bool Fallback { get; private set; }
		public bool DayClosed;
		public DateTime ClosedDate;
		public double ClosedPoints, ClosedSides;

		public E5nBand(int warmupDays, int activityAfter = 0)
		{
			warmup = Math.Max(Look, warmupDays);
			activity = Math.Max(0, activityAfter);
			for (int i = 0; i < Look; i++) hist[i] = new double[Slots];
		}

		public int OnMinute(DateTime etEnd, double o, double h, double l, double c, double v)
		{
			long t = etEnd.Ticks / TimeSpan.TicksPerMinute;
			DateTime end = new DateTime(((t + 4) / 5) * 5 * TimeSpan.TicksPerMinute);
			if (hasBar && end != barEnd) { hasBar = false; OnFive(barEnd, bo, bh, bl, bc, bv); }
			if (!hasBar) { hasBar = true; barEnd = end; bo = o; bh = h; bl = l; bc = c; bv = v; }
			else { if (h > bh) bh = h; if (l < bl) bl = l; bc = c; bv += v; }
			if (t % 5 == 0) { hasBar = false; OnFive(barEnd, bo, bh, bl, bc, bv); }
			return Target;
		}

		public int OnFive(DateTime etEnd, double o, double h, double l, double c, double v)
		{
			double tr = bars5 == 0 ? h - l : Math.Max(h - l, Math.Max(Math.Abs(h - lastClose5), Math.Abs(l - lastClose5)));
			if (bars5 == 0) { e50 = c; e200 = c; atr = tr; }
			else
			{
				if (e50 != c) e50 = ((1.0 - A50) * e50 + A50 * c) / ((1.0 - A50) + A50);
				if (e200 != c) e200 = ((1.0 - A200) * e200 + A200 * c) / ((1.0 - A200) + A200);
				long k = Math.Min(bars5 + 1, 14);
				atr = ((k - 1) * atr + tr) / k;
			}
			bars5++; lastClose5 = c;
			if (pend) { Fill(pendTarget, o, pendEntry); pend = false; }
			int m = etEnd.Hour * 60 + etEnd.Minute;
			bool rth = m > 570 && m <= 960;
			DateTime date = etEnd.Date;
			if (!rth || date != day)
			{
				if (size != 0) Fill(0, o, false);
				if (dayOn && dayTrade && !DayClosed && date != day) Close();
				dir = 0; viol = 0; Target = 0;
			}
			if (!rth) { OvernightBars++; return Target; }
			if (date != day)
			{
				if (dayOn && dayTrade) dry = sides > 0 ? 0 : dry + 1;
				Commit();
				day = date; dayOn = m == 575; nb = 0; Fallback = false;
				if (!dayOn) return Target;
				o0 = o; cumTpV = 0; cumV = 0; ema20Snap = ema20; hasEmaSnap = hasEma; points = 0; sides = 0; DayClosed = false;
				for (int i = 0; i < Slots; i++) cur[i] = double.NaN;
				dayTrade = Days >= warmup && !double.IsNaN(prevClose) && !E5nCalendar.IsShortDay(date);
				Fallback = dayTrade && activity > 0 && dry >= activity;
				if (dayTrade)
				{
					hi = Math.Max(o0, prevClose); lo = Math.Min(o0, prevClose);
					for (int j = 0; j < Slots; j++)
					{
						double sum = 0; int cnt = 0;
						for (int q = 0; q < Look; q++)
						{
							double x = hist[(histHead + q) % Look][j];
							if (!double.IsNaN(x)) { sum += x; cnt++; }
						}
						sg[j] = cnt < 7 ? double.NaN : Fallback ? sum / cnt * 0.0 : sum / cnt;
					}
				}
			}
			if (!dayOn) return Target;
			int slot = (m - 575) / 5;
			nb++; dayLast = c;
			cur[slot] = Math.Abs(c / o0 - 1.0);
			cumTpV += (h + l + c) / 3 * v; cumV += v;
			double vw = cumTpV / Math.Max(cumV, 1.0);
			ema20 = hasEma ? ema20 + A20 * (c - ema20) : c; hasEma = true;
			if (!dayTrade) return Target;
			if (m >= 960)
			{
				if (size != 0) Fill(0, c, false);
				dir = 0; viol = 0; Target = 0; Close();
				return Target;
			}
			double s = sg[slot];
			bool has = !double.IsNaN(s);
			double ub = hi * (1 + s), lb = lo * (1 - s);
			if (dir != 0)
			{
				ext = dir > 0 ? Math.Max(ext, c) : Math.Min(ext, c);
				if ((dir > 0 && c < ext - Chandelier * atr) || (dir < 0 && c > ext + Chandelier * atr)) { Decide(0); viol = 0; return Target; }
			}
			if (dir != 0 && has)
			{
				bool bad = dir > 0 ? c < Math.Max(ub, vw) : c > Math.Min(lb, vw);
				viol = bad ? viol + 1 : 0;
				if (viol >= Gate) { Decide(0); viol = 0; return Target; }
			}
			if (!has || m < 600 || m > 930 || m % 30 != 0) return Target;
			int nw;
			if (dir == 0)
			{
				nw = c > ub ? 1 : c < lb ? -1 : 0;
				if (m == 720 || m == 750 || m == 780) nw = 0;
			}
			else nw = dir;
			if (nw != 0 && nw != dir && ((nw == 1 && !(c > ema20)) || (nw == -1 && !(c < ema20)))) nw = 0;
			if (nw != 0 && nw != dir && (e50 > e200 ? 1 : e50 < e200 ? -1 : 0) != nw) nw = 0;
			if (nw != dir) Decide(nw);
			return Target;
		}

		void Decide(int target)
		{
			pend = true; pendTarget = target; pendEntry = target != 0 && target != dir;
			dir = target; Target = target;
		}

		void Fill(int target, double px, bool entry)
		{
			points += size * (px - refPx); sides += Math.Abs(target - size); size = target; refPx = px;
			if (entry) { entryPx = px; ext = px; }
		}

		void Close()
		{
			DayClosed = true; ClosedDate = day; ClosedPoints = points; ClosedSides = sides;
		}

		void Commit()
		{
			if (!dayOn) return;
			if (nb >= 30)
			{
				double[] slotRow = hist[histHead];
				hist[histHead] = cur; cur = slotRow; histHead = (histHead + 1) % Look;
				if (histCount < Look) histCount++;
				prevClose = dayLast; Days++;
			}
			else { ema20 = ema20Snap; hasEma = hasEmaSnap; }
			dayOn = false;
		}
	}

	public enum E5nAccountMode { Fixed, Evaluation, Funded }

	public sealed class E5nSizer
	{
		public readonly E5nAccountMode Mode;
		public readonly double Start, Drawdown, LockAbove, Target, PerUnit;
		public readonly int MaxUnits;
		public double High { get; private set; }

		public E5nSizer(E5nAccountMode mode, double start, double drawdown, double lockAbove, double target, double perUnit, int maxUnits, double high)
		{
			Mode = mode; Start = start; Drawdown = drawdown; LockAbove = lockAbove; Target = target; PerUnit = perUnit; MaxUnits = Math.Max(1, maxUnits);
			High = double.IsNaN(high) ? 0.0 : Math.Max(0.0, high);
		}

		public double Threshold { get { return Math.Min(High - Drawdown, LockAbove); } }

		public double Cushion(double balance) { return balance - Start - Threshold; }

		public void Close(double balance) { if (!double.IsNaN(balance) && !double.IsInfinity(balance)) High = Math.Max(High, balance - Start); }

		public int Units(double balance)
		{
			if (Mode != E5nAccountMode.Funded || double.IsNaN(balance) || double.IsInfinity(balance) || PerUnit <= 0) return 1;
			double u = Math.Floor(Cushion(balance) / PerUnit);
			return u < 1 ? 1 : u > MaxUnits ? MaxUnits : (int)u;
		}

		public bool TargetReached(double equity) { return Mode == E5nAccountMode.Evaluation && !double.IsNaN(equity) && equity - Start >= Target; }
	}

	public sealed class E5nRestart
	{
		public const int None = 0, Live = 1, PaperExit = 2, SettleBars = 3;

		public sealed class Note
		{
			public readonly string Event, Text, Alarm;
			public Note(string evt, string text, string alarm) { Event = evt; Text = text; Alarm = alarm; }
		}

		public readonly int StartPosition, Left;
		public readonly bool Wait;
		public readonly List<Note> Notes = new List<Note>();
		public bool Started { get; private set; }
		public bool Settled { get; private set; }
		public bool Paper { get; private set; }
		public bool Mismatch { get; private set; }
		public int Carry { get; private set; }
		public int Close { get; private set; }
		public int Expect { get; private set; }
		private int bars;
		private bool exitSent;

		public E5nRestart(int startPosition, int left, bool waitUntilFlat) { StartPosition = startPosition; Wait = waitUntilFlat; Left = waitUntilFlat ? left : 0; }

		public int Managed(int cur) { return Paper ? Carry : cur; }

		public static string Side(int n)
		{
			return n > 0 ? "long " + n.ToString(CultureInfo.InvariantCulture) : n < 0 ? "short " + (-n).ToString(CultureInfo.InvariantCulture) : "flat";
		}

		private void Add(string evt, string text, string alarm) { Notes.Add(new Note(evt, text, alarm)); }

		private void Settle(int cur, bool known, int acct, string seen)
		{
			bool own = known && acct != 0 && acct == Left;
			if (Paper && known && acct != 0 && (acct == cur || (own && (acct > 0) == (cur > 0))))
			{
				Carry = acct; Settled = true;
				Add("carry", "started in the middle of a trade: the rules are " + Side(cur) + " and the account is " + Side(acct) + " - E5n keeps the account's position and closes it with a real order when the trade ends", null);
			}
			else if (own && (Paper || cur == 0))
			{
				Close = acct; Settled = true;
				if (Paper) Add("paper", "started in the middle of a trade: the rules are " + Side(cur) + " and the account is " + seen + " - E5n follows that trade on paper only and trades again when it has ended", null);
				Add("orphan_close", "the account still holds the " + Side(acct) + " E5n had when it was switched off, and the rules are no longer in that trade - closing it with a real order", null);
			}
			else if ((known && (acct != 0 || Left == 0)) || bars >= SettleBars || !Wait)
			{
				Settled = true;
				if (Paper) Add("paper", "started in the middle of a trade: the rules are " + Side(cur) + " and the account is " + seen + " - E5n follows that trade on paper only and trades again when it has ended", null);
			}
		}

		public int Step(int cur, int want, bool known, int acct)
		{
			Notes.Clear(); Close = 0; bars++;
			string seen = known ? Side(acct) : "not readable";
			if (!Started)
			{
				Started = true;
				Paper = Wait && StartPosition != 0 && cur != 0 && (cur > 0) == (StartPosition > 0);
			}
			else if (Paper && (cur == 0 || (cur > 0) != (StartPosition > 0)))
			{
				int c = Carry;
				Paper = false; Carry = 0;
				if (c != 0)
				{
					if (known && acct == c)
					{
						Close = c;
						Add("carry_close", "the trade from before the restart has ended - closing the account's " + Side(c) + " with a real order", null);
					}
					else if (known && acct == 0)
						Add("carry_gone", "the trade from before the restart has ended and the account is already flat - nothing to close", null);
					else
						Add("carry_left", "the trade from before the restart has ended but the account is " + seen + ", not " + Side(c) + " - nothing was closed; close the account's position by hand in NinjaTrader",
							"The trade from before the restart has ended, but the account is " + seen + ", not " + Side(c) + ". Nothing was closed. Close the account's position by hand in NinjaTrader");
				}
			}
			if (!Settled) Settle(cur, known, acct, seen);
			if (!Settled) return None;
			int act = None;
			if (Paper && cur != 0 && (want == 0 || (want > 0) != (cur > 0)))
			{
				if (!exitSent) { act = PaperExit; exitSent = true; }
				if (Carry != 0 && Close == 0 && known && acct == Carry)
				{
					Close = Carry; Carry = 0;
					Add("carry_close", "the trade from before the restart has ended - closing the account's " + Side(Close) + " with a real order", null);
				}
			}
			if (Close != 0) { Expect = 0; return act; }
			Expect = Paper ? Carry : cur;
			bool mm = known && acct != Expect;
			if (mm != Mismatch)
			{
				Mismatch = mm;
				if (mm)
					Add("account_mismatch", "the account holds " + acct.ToString(CultureInfo.InvariantCulture) + " while E5n holds " + Expect.ToString(CultureInfo.InvariantCulture) + " - no orders until they match; flatten the account in NinjaTrader (E5n resumes by itself)",
						acct != 0 ? "NOT TRADING. The account is " + Side(acct) + " while E5n is " + Side(Expect) + ". Close the account's position by hand in NinjaTrader - E5n resumes by itself" : null);
				else
					Add("account_match", "account and E5n agree again (" + Expect.ToString(CultureInfo.InvariantCulture) + ") - orders resume", null);
			}
			if (act != None || Paper) return act;
			return want != cur && !Mismatch ? Live : None;
		}
	}
}
