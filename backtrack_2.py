import investing_functions
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from IPython.display import display, clear_output
import holidays
import pandas as pd
import numpy as np
import pandas_market_calendars as mcal

start_balance = 50000
start_shares = 0
min_buy_sigs = 0.2
buy_signal = -0.02
sell_signal = 0.02
percent_sold_at_sell = 0.5
max_reinvest_at_buy = 0.5

def get_NYSE_days(end_date, finish_date):
  days = pd.date_range(end_date, finish_date, freq="D")

  # Remove weekends and holidays
  nyse = mcal.get_calendar("NYSE")
  days2 = nyse.schedule(end_date, finish_date)
  days2 = days2.index.tz_localize(None)

  market_days = days[days.isin(days2)].date

  return market_days

  # days_strings = days.strftime("%Y-%m-%d").tolist()


def process_day(day, masterDf, optimize_period):
    # print(f"Running backtrack for end date: {day}") # removed .date() from end_date
    output = investing_functions.get_opt_param(masterDf, day, optimize_period)
    model_df = output[1] # optimized financial model

    if model_df['Mean_change_pct'].nunique() == 1:
            mean_daily_change = model_df['Mean_change_pct'].iloc[0]
    else: mean_daily_change = 0.0
    if model_df['Std_change_pct'].nunique() == 1:
            std_daily_change = model_df['Std_change_pct'].iloc[0]
    else: std_daily_change = 0.0
    if model_df['df_change_pct'].nunique() == 1:
            df_daily_change = model_df['df_change_pct'].iloc[0]
    else: df_daily_change = 0.0

    sell_signals = model_df.loc[model_df['Trade_Signal'] == 'Sell', 'Trade_Signal'].count()
    buy_signals = model_df.loc[model_df['Trade_Signal'] == 'Buy', 'Trade_Signal'].count()

    row = [output[0], day, output[6], output[8], output[2] * -1, output[5], # removed .date() from end_date
               *output[3][:4],  # Unpacks the first 4 elements of output[3]
               output[7], buy_signals, sell_signals, mean_daily_change,
               std_daily_change, df_daily_change, output[4]]

    return row

def process_backtest_df(backtrack_results):
     backtrack_df = pd.DataFrame(backtrack_results,
                              columns=['Ticker', 'End_date', 'Close_price', 'pct_change', 'Gain',
                                       'Buy-hold return', 'Buy Signal', 'Sell Signal','percent_sold_at_sell',
                                       'max_reinvest_at_buy', 'Reinvest_Frac', 'Buy Signals', 'Sell Signals',
                                       'Mean Daily Change', 'SD Daily Change', 'df Daily Change', 'Period'])
     
     # Now we will simulate trading based on the backtrack_df signals
     conditions = [backtrack_df["pct_change"] <= backtrack_df["Buy Signal"], backtrack_df["pct_change"] >= backtrack_df["Sell Signal"]]
     choices = ["Buy", "Sell"]
     backtrack_df["Signal"] = np.select(conditions, choices, default="-")
     
     # Initialize the new columns in backtrack_df
     backtrack_df['Reinvest_amt'] = 0.0
     backtrack_df['Shares'] = 0.0
     backtrack_df['Balance'] = 50000.0
     backtrack_df['Sold'] = 0.0
     
     for i in range(1, len(backtrack_df)):
          backtrack_df.loc[i, 'Reinvest_amt'] = max(backtrack_df.loc[i, 'Reinvest_Frac'] * (backtrack_df.loc[i-1, 'Balance'] + backtrack_df.loc[i-1, 'Sold']),
                                                min(3000, (backtrack_df.loc[i-1, 'Balance'] + backtrack_df.loc[i-1, 'Sold']))) if backtrack_df.loc[i, 'Signal'] == "Buy" else 0
          
          backtrack_df.loc[i, 'Balance'] = (backtrack_df.loc[i-1, 'Balance'] - backtrack_df.loc[i, 'Reinvest_amt'] + backtrack_df.loc[i-1, 'Sold'])
          
          backtrack_df.loc[i, 'Shares'] = (backtrack_df.loc[i-1, 'Shares'] + backtrack_df.loc[i, 'Reinvest_amt'] / backtrack_df.loc[i, 'Close_price']
                                    - backtrack_df.loc[i-1, 'Sold'] / backtrack_df.loc[i-1, 'Close_price'])
          
          backtrack_df.loc[i, 'Sold'] = backtrack_df.loc[i, 'Shares'] * backtrack_df.loc[i, 'Close_price'] if backtrack_df.loc[i, "Signal"] == "Sell" else 0
          
          backtrack_df['Invst_val'] = backtrack_df['Balance'] + backtrack_df['Close_price'] * backtrack_df['Shares']
          
          backtrack_df['BH Invst Val'] = backtrack_df.loc[0, 'Balance'] * backtrack_df['Close_price'] / backtrack_df.loc[0, 'Close_price']
          
     return backtrack_df

def run_backtrack(ticker, optimize_period, backtrack_period, finish_date = None,
                  start_balance = start_balance, start_shares = start_shares,
                  min_buy_sigs = min_buy_sigs, buy_signal = buy_signal, sell_signal = sell_signal, 
                  percent_sold_at_sell = percent_sold_at_sell, max_reinvest_at_buy = max_reinvest_at_buy):

  backtrack_results = []

  if finish_date is None:
      finish_date = datetime.now(ZoneInfo("America/New_york"))

  finish_date = investing_functions. clean_date(finish_date, "finish_date")

  end_date = finish_date - timedelta(days=365*backtrack_period)

  # Returns dates of the business days within end and finish dates
  # days = pd.date_range(end_date, finish_date, freq="B").date()

  days = get_NYSE_days(end_date, finish_date)

  # end_date = investing_functions.clean_date(end_date, "end_date")  
  masterDf = investing_functions.download_closing_prices(ticker, optimize_period + backtrack_period, finish_date)

  for day in days: # datetime.now(ZoneInfo("America/New_York")).date(): # removed .date() from end_date
    # Clear the output to avoid cluttering the notebook with too many print statements
    clear_output(wait=True)
    print(f"Running backtrack for end date: {day}") # removed .date() from end_date

    # row = process_day(day, masterDf, optimize_period)

    output = investing_functions.get_opt_param(masterDf, day, optimize_period)
    model_df = output[1] # optimized financial model

    if model_df['Mean_change_pct'].nunique() == 1:
            mean_daily_change = model_df['Mean_change_pct'].iloc[0]
    else: mean_daily_change = 0.0
    if model_df['Std_change_pct'].nunique() == 1:
            std_daily_change = model_df['Std_change_pct'].iloc[0]
    else: std_daily_change = 0.0
    if model_df['df_change_pct'].nunique() == 1:
            df_daily_change = model_df['df_change_pct'].iloc[0]
    else: df_daily_change = 0.0

    sell_signals = model_df.loc[model_df['Trade_Signal'] == 'Sell', 'Trade_Signal'].count()
    buy_signals = model_df.loc[model_df['Trade_Signal'] == 'Buy', 'Trade_Signal'].count()

    row = [output[0], day, output[6], output[8], output[2] * -1, output[5], # removed .date() from end_date
               *output[3][:4],  # Unpacks the first 4 elements of output[3]
               output[7], buy_signals, sell_signals, mean_daily_change,
               std_daily_change, df_daily_change, output[4]]

    # Append the row to backtrack_results
    backtrack_results.append(row)

  
  # out of for loop, now use the backtrack_results to simulate trading for each day in the backtrack period
  backtrack_df = process_backtest_df(backtrack_results)

  return backtrack_df



def run_backtrack_old(ticker, optimize_period, backtrack_period, finish_date = None,
                  start_balance = start_balance, start_shares = start_shares,
                  min_buy_sigs = min_buy_sigs, buy_signal = buy_signal, sell_signal = sell_signal, 
                  percent_sold_at_sell = percent_sold_at_sell, max_reinvest_at_buy = max_reinvest_at_buy):

  backtrack_results = []

  if finish_date is None:
      finish_date = datetime.now(ZoneInfo("America/New_york"))

  finish_date = investing_functions. clean_date(finish_date, "finish_date")

  end_date = finish_date - timedelta(days=365*backtrack_period)

  # end_date = investing_functions.clean_date(end_date, "end_date")  
  masterDf = investing_functions.download_closing_prices(ticker, optimize_period + backtrack_period, finish_date)

  days = pd.date_range(end_date, finish_date, freq="D")

  # Remove weekends and holidays
  nyse = mcal.get_calendar("NYSE")
  days2 = nyse.schedule(end_date, finish_date)
  days2 = days2.index.tz_localize(None)

  market_days = days[days.isin(days2)]

  # days_strings = days.strftime("%Y-%m-%d").tolist()

  for day in market_days:
    # row = process_day(day, masterDf, optimize_period)
    print(f"Running backtrack for end date: {day}") # removed .date() from end_date
    output = investing_functions.get_opt_param(masterDf, day, optimize_period)
    model_df = output[1] # optimized financial model

    if model_df['Mean_change_pct'].nunique() == 1:
            mean_daily_change = model_df['Mean_change_pct'].iloc[0]
    else: mean_daily_change = 0.0

    if model_df['Std_change_pct'].nunique() == 1:
            std_daily_change = model_df['Std_change_pct'].iloc[0]
    else: std_daily_change = 0.0
    
    if model_df['df_change_pct'].nunique() == 1:
            df_daily_change = model_df['df_change_pct'].iloc[0]
    else: df_daily_change = 0.0

    sell_signals = model_df.loc[model_df['Trade_Signal'] == 'Sell', 'Trade_Signal'].count()
    buy_signals = model_df.loc[model_df['Trade_Signal'] == 'Buy', 'Trade_Signal'].count()

    row = [output[0], day, output[6], output[8], output[2] * -1, output[5], # removed .date() from end_date
               *output[3][:4],  # Unpacks the first 4 elements of output[3]
               output[7], buy_signals, sell_signals, mean_daily_change,
               std_daily_change, df_daily_change, output[4]]
    
    # Append the row to backtrack_results
    backtrack_results.append(row)

  # out of while loop, now use the backtrack_results to simulate trading for each day in the backtrack period
  backtrack_df = pd.DataFrame(backtrack_results,
                              columns=['Ticker', 'End_date', 'Close_price', 'pct_change', 'Gain',
                                       'Buy-hold return', 'Buy Signal', 'Sell Signal','percent_sold_at_sell',
                                       'max_reinvest_at_buy', 'Reinvest_Frac', 'Buy Signals', 'Sell Signals',
                                       'Mean Daily Change', 'SD Daily Change', 'df Daily Change', 'Period'])

  # Now we will simulate trading based on the backtrack_df signals
  conditions = [backtrack_df["pct_change"] <= backtrack_df["Buy Signal"], backtrack_df["pct_change"] >= backtrack_df["Sell Signal"]]
  choices = ["Buy", "Sell"]

  backtrack_df["Signal"] = np.select(conditions, choices, default="-")

  # Initialize the new columns in backtrack_df
  backtrack_df['Reinvest_amt'] = 0.0
  backtrack_df['Shares'] = 0.0
  backtrack_df['Balance'] = 50000.0
  backtrack_df['Sold'] = 0.0

  for i in range(1, len(backtrack_df)):
      backtrack_df.loc[i, 'Reinvest_amt'] = max(backtrack_df.loc[i, 'Reinvest_Frac'] * (backtrack_df.loc[i-1, 'Balance'] + backtrack_df.loc[i-1, 'Sold']),
                                                min(3000, (backtrack_df.loc[i-1, 'Balance'] + backtrack_df.loc[i-1, 'Sold']))) if backtrack_df.loc[i, 'Signal'] == "Buy" else 0
      backtrack_df.loc[i, 'Balance'] = (backtrack_df.loc[i-1, 'Balance'] - backtrack_df.loc[i, 'Reinvest_amt'] + backtrack_df.loc[i-1, 'Sold'])
      backtrack_df.loc[i, 'Shares'] = (backtrack_df.loc[i-1, 'Shares'] + backtrack_df.loc[i, 'Reinvest_amt'] / backtrack_df.loc[i, 'Close_price']
                                    - backtrack_df.loc[i-1, 'Sold'] / backtrack_df.loc[i-1, 'Close_price'])
      backtrack_df.loc[i, 'Sold'] = backtrack_df.loc[i, 'Shares'] * backtrack_df.loc[i, 'Close_price'] if backtrack_df.loc[i, "Signal"] == "Sell" else 0
      
      backtrack_df['Invst_val'] = backtrack_df['Balance'] + backtrack_df['Close_price'] * backtrack_df['Shares']
      backtrack_df['BH Invst Val'] = backtrack_df.loc[0, 'Balance'] * backtrack_df['Close_price'] / backtrack_df.loc[0, 'Close_price']

  return backtrack_df

if __name__ == "__main__":
    __spec__ = "None"
    # Example usage
    ticker = "AAPL"
    optimize_period = 5  # years
    backtrack_period = 1  # years
    start_balance = 50000
    start_shares = 0
    min_buy_sigs = 0.2
    buy_signal = -0.02
    sell_signal = 0.02
    percent_sold_at_sell = 0.5
    max_reinvest_at_buy = 0.5

    backtrack_df = run_backtrack(ticker, optimize_period, backtrack_period, start_balance, start_shares, min_buy_sigs, buy_signal, sell_signal, percent_sold_at_sell, max_reinvest_at_buy)
    display(backtrack_df)