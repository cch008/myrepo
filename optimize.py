import investing_functions
from scipy import stats
from numpy.lib.stride_tricks import sliding_window_view
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from numba import njit
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from scipy.optimize import differential_evolution
import os
from IPython.display import display, clear_output

trade_min = 500
period = 252
min_buy_sigs = 0.2
buy_signal = -0.001, 
sell_signal = 0.025
percent_sold_at_sell = 1
max_reinvest_at_buy = 1 
trade_min = 200
start_balance = 50000
initial_guess = [-0.02, 0.02, 0.5, 0.5]
bounds = [(-0.5, 0.0), (0.0, 0.5), (0.01, 1), (0.01, 1)]

def get_NYSE_days(end_date, finish_date):
  days = pd.date_range(end_date, finish_date, freq="D")

  # Remove weekends and holidays
  nyse = mcal.get_calendar("NYSE")
  days2 = nyse.schedule(end_date, finish_date)
  days2 = days2.index.tz_localize(None)

  market_days = days[days.isin(days2)].date

  return market_days

def get_masterDf(download_df, window):
    # window is optimize period

    download_df['Daily_Change_Percent'] = download_df['Close'].pct_change()

    #download_df.to_csv("output.csv")
    # window = 252 # This is number of days in optimize period, approx. 252/year
    vals = download_df['Daily_Change_Percent'].to_numpy()

    # 1. Create a zero-copy 2D array of all rolling windows: shape (N - 251, 252)
    windows = sliding_window_view(vals, window_shape=window)

    # 2. Fit Student's t distribution on a single window
    def fit_window(w):
        if np.isnan(w).any():
            return (np.nan, np.nan, np.nan)
        # Returns (df, loc, scale)
        return stats.t.fit(w)

    # 3. Run across all CPU cores simultaneously
    results = Parallel(n_jobs=-1)(delayed(fit_window)(w) for w in windows)

    # 4. Pad the first (window - 1) rows with NaNs so lengths match download_df
    pad = np.full((window - 1, 3), np.nan)
    download_df[['deg_free', 'loc', 'scale']] = np.vstack([pad, results])

    download_df['Buy_hold_return'] = download_df['Close'] / download_df['Close'].shift(window)
    download_df['start_date'] = download_df.index.to_series().shift(window)

    download_df['Balance'] = 0.0
    download_df['Shares'] = 0.0
    download_df['Trade_Size'] = 0.0

    max_pdf_value = stats.t.pdf(download_df['loc'], download_df['deg_free'], download_df['loc'], download_df['scale'])
    pdf_value = stats.t.pdf(download_df['Daily_Change_Percent'], download_df['deg_free'], download_df['loc'], download_df['scale'])
    download_df['Reinvest_frac'] = 1 - (pdf_value / max_pdf_value)

    return download_df

@njit(fastmath=True)
def run_backtest(signals, close, reinvest_frac, balance, shares, trade_size, percent_sold,
                 trade_min = trade_min):
  
  # This function is designed to be run inside financial_model_fast function.
  # The for loop in this function took a long time to run, hence this function was written in a more efficient manner.
  # The purpose of this function is to perform the backtesting logic for the financial model.   
  # If you want to run it outside of financial_model_fast, you will need to define all the variables in the function call.

  n = len(signals)

  for i in range(1, n):
    prev_balance = balance[i - 1]
    prev_shares = shares[i - 1]

    # Default carry-forward
    balance[i] = prev_balance
    shares[i] = prev_shares

    # Trade size
    trade_size[i] = min(max(trade_min, prev_balance * reinvest_frac[i]), prev_balance)

    # BUY
    if signals[i] == 1:
      balance[i] = prev_balance - trade_size[i]
      shares[i] = prev_shares + trade_size[i] / close[i]

    # SELL
    elif signals[i] == -1:
      sell_shares = prev_shares * percent_sold

      balance[i] = (prev_balance + sell_shares * close[i])
      shares[i] = (prev_shares - sell_shares)

  return balance, shares, trade_size

def get_base_np(master_df, end_date, period):
    #period is optimize period in days
    date_string = end_date.strftime('%Y-%m-%d')
    position = master_df.index.get_loc(date_string)
    start_position = position - period

    base_df = master_df.iloc[start_position : position + 1]
    bounds = [(base_df['Daily_Change_Percent'].min(), 0.0), (0.0, base_df['Daily_Change_Percent'].max()), (0.01, 1), (0.01, 1)]
    base_np = base_df.to_numpy()

    return base_np, bounds

def eval_strategy(params, base_np, min_buy_sigs, start_bal = start_balance):    

    buy_signal_opt, sell_signal_opt, percent_sold_opt, max_reinvest_opt = map(float, params)

    buy_signal_opt = max(buy_signal_opt, -0.5) # Example reasonable lower bound for buy signal
    buy_signal_opt = min(buy_signal_opt, 0.0) # Buy signal should ideally be negative
    sell_signal_opt = max(sell_signal_opt, 0.0) # Sell signal should ideally be positive
    sell_signal_opt = min(sell_signal_opt, 0.5) # Example reasonable upper bound for sell signal
    percent_sold_opt = max(0.0, min(1.0, percent_sold_opt))
    max_reinvest_opt = max(0.0, min(1.0, max_reinvest_opt))

    n = base_np.shape[0]
    balance = np.zeros(n, dtype=np.float64)
    shares = np.zeros(n, dtype=np.float64)
    trade_size = np.zeros(n, dtype=np.float64)
    signals = np.zeros(n, dtype=np.int8)
    
    signals[base_np[:,2]>sell_signal_opt] = -1
    signals[base_np[:,2]<buy_signal_opt] = 1

    close = base_np[:,0].astype(np.float64)

    reinvest_frac = base_np[:,-1].astype(np.float64) * max_reinvest_opt

    balance[0] = start_bal

    balance, shares, trade_size = run_backtest(signals, close, reinvest_frac, balance, shares, trade_size, percent_sold_opt)

    growth = balance[-1] + shares[-1] * close[-1]
    bh_growth = balance[0] * (close[-1] / close[0]) #base_np[-1,6]

    objective_val = - (growth - bh_growth) / bh_growth

    if np.sum(signals == 1)/signals.shape[0] < min_buy_sigs:
       # objective_val = objective_val + 10
       return float('inf')

    if growth < bh_growth:
        objective_val += (bh_growth - growth) / bh_growth * 10

    return objective_val

def get_base_df(master_df, end_date, period):
    #period is optimize period in days
    date_string = end_date.strftime('%Y-%m-%d')
    position = master_df.index.get_loc(date_string)
    start_position = position - period

    base_df = master_df.iloc[start_position : position + 1]
    bounds = [(base_df['Daily_Change_Percent'].min(), 0.0), (0.0, base_df['Daily_Change_Percent'].max()), (0.01, 1), (0.01, 1)]
    #base_np = base_df.to_numpy()

    return base_df, bounds

def eval_strategy_df(params, base_df, min_buy_sigs, start_bal = start_balance):    

    buy_signal_opt, sell_signal_opt, percent_sold_opt, max_reinvest_opt = map(float, params)

    buy_signal_opt = max(buy_signal_opt, -0.5) # Example reasonable lower bound for buy signal
    buy_signal_opt = min(buy_signal_opt, 0.0) # Buy signal should ideally be negative
    sell_signal_opt = max(sell_signal_opt, 0.0) # Sell signal should ideally be positive
    sell_signal_opt = min(sell_signal_opt, 0.5) # Example reasonable upper bound for sell signal
    percent_sold_opt = max(0.0, min(1.0, percent_sold_opt))
    max_reinvest_opt = max(0.0, min(1.0, max_reinvest_opt))

    if base_df is not None and not base_df.empty:
        base_df = pd.DataFrame(base_df)
        conditions = [base_df['Daily_Change_Percent'] > sell_signal,
                  base_df['Daily_Change_Percent'] < buy_signal]
        choices = ['Sell', 'Buy']
        base_df['Trade_Signal'] = np.select(conditions, choices, default='')

    base_df['Max_Reinvest_frac'] = max_reinvest_at_buy * base_df['Reinvest_frac']

    signal_map = {'Buy': 1, 'Sell': -1}
    signals = (base_df['Trade_Signal'].map(signal_map).fillna(0).astype(np.int8).to_numpy())

    close = base_df['Close'].to_numpy(np.float64)

    reinvest_frac = base_df['Max_Reinvest_frac'].to_numpy(np.float64)

    n = len(base_df)
    balance = np.zeros(n, dtype=np.float64)
    shares = np.zeros(n, dtype=np.float64)
    trade_size = np.zeros(n, dtype=np.float64)

    balance[0] = start_balance
    shares[0] = 0

    balance, shares, trade_size = run_backtest(signals, close, reinvest_frac, balance, shares, trade_size, percent_sold_opt)
    base_df['Balance'] = balance
    base_df['Shares'] = shares
    base_df['Trade_Size'] = trade_size

    objective_val = investing_functions.calculate_obj_value(base_df,min_buy_sigs)

    return objective_val


def run_back_test(ticker, optimize_period, backtrack_period, finish_date = None,
                 ini_guess = initial_guess, 
                 min_buy_sigs = min_buy_sigs, start_balance = start_balance):

  backtest_results = []

  if finish_date is None:
      finish_date = datetime.now(ZoneInfo("America/New_york"))

  finish_date = investing_functions.clean_date(finish_date, "finish_date")

  end_date = finish_date - timedelta(days=365*backtrack_period)

  # Returns dates of the business days within end and finish dates
  # days = pd.date_range(end_date, finish_date, freq="B").date()

  days = get_NYSE_days(end_date, finish_date)

  # end_date = investing_functions.clean_date(end_date, "end_date")  
  download_df = investing_functions.download_closing_prices(ticker, optimize_period + backtrack_period + 1, finish_date)

  master_df = get_masterDf(download_df, optimize_period*252)

  for day in days: # datetime.now(ZoneInfo("America/New_York")).date(): # removed .date() from end_date
    # Clear the output to avoid cluttering the notebook with too many print statements
    clear_output(wait=True)
    print(f"Running backtrack for end date: {day}") # removed .date() from end_date

    base_np, limits = get_base_np(master_df, day, optimize_period*252)

    results = differential_evolution(eval_strategy, bounds=limits, args=(base_np, min_buy_sigs, start_balance), 
                                    x0=ini_guess,
                                    strategy='best1bin',
                                    popsize=15,              # 12 * 4 = 48 candidates per generation
                                    maxiter=500,
                                    disp=False,
                                    #tol=0.01,                # Let DE find the global basin, then let polish refine it
                                    mutation=(0.5, 1.0),     # Dithering prevents stalling
                                    recombination=0.7,
                                    polish=True,             # High-precision local refinement at the end
                                    updating='deferred',     # Required for workers=-1 or vectorized=True
                                    workers= 1)

    row = day, results.fun, results.x[0], results.x[1], results.x[2], results.x[3]

    # Append the row to backtrack_results
    backtest_results.append(row)

  
  # out of for loop, now use the backtrack_results to simulate trading for each day in the backtrack period
  # backtrack_df = process_backtest_df(backtrack_results)
  backtest_df = pd.DataFrame(backtest_results, columns=['end_date', 'obj_val', 'buy_sig', 'sell_sig','percent_sell','max_reinvest'])

  return backtest_df

# (os.cpu_count()-4)

def run_backtest_df(ticker, optimize_period, backtrack_period, finish_date = None,
                 ini_guess = initial_guess, 
                 min_buy_sigs = min_buy_sigs, start_balance = start_balance):

  backtest_results = []

  if finish_date is None:
      finish_date = datetime.now(ZoneInfo("America/New_york"))

  finish_date = investing_functions.clean_date(finish_date, "finish_date")

  end_date = finish_date - timedelta(days=365*backtrack_period)

  # Returns dates of the business days within end and finish dates
  # days = pd.date_range(end_date, finish_date, freq="B").date()

  days = get_NYSE_days(end_date, finish_date)

  # end_date = investing_functions.clean_date(end_date, "end_date")  
  download_df = investing_functions.download_closing_prices(ticker, optimize_period + backtrack_period + 1, finish_date)

  master_df = get_masterDf(download_df, optimize_period*252)

  for day in days: # datetime.now(ZoneInfo("America/New_York")).date(): # removed .date() from end_date
    # Clear the output to avoid cluttering the notebook with too many print statements
    clear_output(wait=True)
    print(f"Running backtrack for end date: {day}") # removed .date() from end_date

    base_df, limits = get_base_df(master_df, day, optimize_period*252)

    results = differential_evolution(eval_strategy_df, bounds=limits, args=(base_df, min_buy_sigs, start_balance), 
                                    x0=ini_guess,
                                    strategy='best1bin',
                                    popsize=15,              # 12 * 4 = 48 candidates per generation
                                    maxiter=500,
                                    disp=False,
                                    #tol=0.01,                # Let DE find the global basin, then let polish refine it
                                    mutation=(0.5, 1.0),     # Dithering prevents stalling
                                    recombination=0.7,
                                    polish=True,             # High-precision local refinement at the end
                                    updating='deferred',     # Required for workers=-1 or vectorized=True
                                    workers= 1)

    row = day, results.fun, results.x[0], results.x[1], results.x[2], results.x[3]

    # Append the row to backtrack_results
    backtest_results.append(row)

  
  # out of for loop, now use the backtrack_results to simulate trading for each day in the backtrack period
  # backtrack_df = process_backtest_df(backtrack_results)
  backtest_df = pd.DataFrame(backtest_results, columns=['end_date', 'obj_val', 'buy_sig', 'sell_sig','percent_sell','max_reinvest'])

  return backtest_df