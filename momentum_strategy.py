"""
Nifty 200 Momentum Strategy Implementation

This script implements a quantitative investment strategy to select the top 30 stocks
from the Nifty 200 index based on a normalized momentum score.

The strategy is based on the following steps:
1.  Fetch the list of Nifty 200 constituents from a reliable web source.
    (Note: The web scraping source at screener.in may be brittle and
    could change in the future, requiring code updates.)
2.  Download historical price data for each stock for the last 14 months.
3.  For each stock, calculate:
    - 12-month and 6-month price returns.
    - Annualized standard deviation of daily log returns over the last year.
    - 12-month and 6-month momentum ratios (MR12, MR6).
    - Z-scores for both momentum ratios across the eligible universe.
    - A weighted average Z-score (50% MR12, 50% MR6).
    - A final Normalized Momentum Score.
4.  Rank the stocks by their Normalized Momentum Score and select the top 30.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
import re
from typing import List, Optional

# --- Constants ---
# URL for scraping Nifty 200 constituents
SCREENER_URL = "https://www.screener.in/screens/866411/nifty-200-companies/"
# Number of pages to scrape on screener.in
TOTAL_PAGES_TO_SCRAPE = 12
# Number of top stocks to select
TOP_N_STOCKS = 30
# Number of months of data to download
MONTHS_OF_DATA = 14
# Minimum number of trading days required for calculation
MIN_TRADING_DAYS = 252 # Approx 1 year
# Chunk size for downloading data from yfinance
YFINANCE_CHUNK_SIZE = 50


def get_nifty200_stocks() -> List[str]:
    """
    Fetches the list of Nifty 200 stock tickers from screener.in.

    It scrapes multiple pages to get the full list and appends ".NS" to each
    ticker to make it compatible with Yahoo Finance for Indian stocks.

    Returns:
        A list of unique Nifty 200 stock tickers.
    """
    stocks: List[str] = []
    print(f"Scraping Nifty 200 list from {SCREENER_URL}...")

    for page in range(1, TOTAL_PAGES_TO_SCRAPE + 1):
        url = f"{SCREENER_URL}?page={page}"
        try:
            response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'})
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            for a in soup.find_all('a', href=re.compile(r'^/company/(\w+)/')):
                href = a['href']
                match = re.search(r'/company/(\w+)/', href)
                if match:
                    ticker = match.group(1)
                    # Filter out numeric-only tickers which are likely not NSE symbols
                    if not ticker.isdigit():
                        stocks.append(f"{ticker}.NS")

        except requests.exceptions.RequestException as e:
            print(f"Error fetching page {page}: {e}")
            continue

    # Return a unique list of stocks while preserving order
    return list(dict.fromkeys(stocks))


def get_price_data(stocks: List[str], start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """
    Downloads historical adjusted close prices for a list of stocks in chunks.

    Args:
        stocks: A list of stock tickers.
        start_date: The start date for the historical data.
        end_date: The end date for the historical data.

    Returns:
        A pandas DataFrame containing the adjusted close prices for the stocks.
    """
    print(f"Downloading data for {len(stocks)} stocks from {start_date.date()} to {end_date.date()}...")
    all_data_chunks: List[pd.DataFrame] = []
    num_chunks = (len(stocks) + YFINANCE_CHUNK_SIZE - 1) // YFINANCE_CHUNK_SIZE

    for i in range(0, len(stocks), YFINANCE_CHUNK_SIZE):
        chunk = stocks[i:i + YFINANCE_CHUNK_SIZE]
        print(f"Downloading chunk {i//YFINANCE_CHUNK_SIZE + 1}/{num_chunks}...")
        try:
            # auto_adjust=True provides adjusted prices, making 'Close' the adjusted close.
            data = yf.download(chunk, start=start_date, end=end_date, progress=False, auto_adjust=True)['Close']
            if not data.empty:
                 all_data_chunks.append(data)
        except Exception as e:
            print(f"An error occurred during chunk download: {e}")
            continue

    if not all_data_chunks:
        return pd.DataFrame()

    full_df = pd.concat(all_data_chunks, axis=1)
    full_df.dropna(axis=1, how='all', inplace=True)
    full_df = full_df.loc[:,~full_df.columns.duplicated()]

    return full_df


def get_benchmark_data(ticker: str, start_date: datetime, end_date: datetime) -> Optional[pd.Series]:
    """
    Downloads historical price data for a single benchmark ticker.

    Args:
        ticker: The benchmark ticker symbol (e.g., '^CNX200').
        start_date: The start date for the historical data.
        end_date: The end date for the historical data.

    Returns:
        A pandas Series with the adjusted close prices for the benchmark, or None.
    """
    print(f"Downloading benchmark data for {ticker}...")
    try:
        data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)['Close']
        if data.empty:
            print(f"Warning: No data found for benchmark {ticker}.")
            return None
        return data
    except Exception as e:
        print(f"Error downloading benchmark data for {ticker}: {e}")
        return None


def calculate_momentum_metrics(price_data: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Calculates all momentum metrics based on the provided price data.

    Args:
        price_data: A DataFrame with stock prices, indexed by date.

    Returns:
        A DataFrame with all calculated metrics, or None if data is insufficient.
    """
    if price_data.shape[0] < MIN_TRADING_DAYS:
        print("Error: Insufficient historical data for calculation.")
        return None

    # Step 1: Get month-end prices for return calculations
    # 'ME' ensures we get the end of the month, avoiding a deprecation warning.
    monthly_prices = price_data.resample('ME').last()

    # Step 2: Calculate 12-month and 6-month returns
    # Formula: [Price(M-1)/Price(M-13)]-1 and [Price(M-1)/Price(M-7)]-1
    # .iloc[-1] is the most recent month-end price (M-1)
    # .iloc[-13] is the price 12 months prior to that (M-13)
    return_12m = (monthly_prices.iloc[-1] / monthly_prices.iloc[-13]) - 1
    return_6m = (monthly_prices.iloc[-1] / monthly_prices.iloc[-7]) - 1

    # Step 3: Calculate annualized standard deviation of log daily returns for 1 year
    log_returns = np.log(price_data / price_data.shift(1))
    annualized_std = log_returns.iloc[-MIN_TRADING_DAYS:].std() * np.sqrt(MIN_TRADING_DAYS)

    # Step 4: Create a results DataFrame
    metrics_df = pd.DataFrame({
        '12M_Return': return_12m,
        '6M_Return': return_6m,
        'Annualized_Std': annualized_std
    })

    # Step 5: Calculate Momentum Ratios (MR)
    # Formula: Price Return / Annualized Standard Deviation
    metrics_df['MR12'] = metrics_df['12M_Return'] / metrics_df['Annualized_Std']
    metrics_df['MR6'] = metrics_df['6M_Return'] / metrics_df['Annualized_Std']

    # Drop stocks with NaN values (insufficient data for a specific calculation)
    metrics_df.dropna(inplace=True)
    if metrics_df.empty:
        return None

    # Step 6: Calculate Z-scores for each Momentum Ratio
    # Formula: [Value - Mean] / Std.Dev
    mr12_std = metrics_df['MR12'].std()
    mr6_std = metrics_df['MR6'].std()

    metrics_df['MR12_ZScore'] = (metrics_df['MR12'] - metrics_df['MR12'].mean()) / mr12_std if mr12_std > 0 else 0
    metrics_df['MR6_ZScore'] = (metrics_df['MR6'] - metrics_df['MR6'].mean()) / mr6_std if mr6_std > 0 else 0

    # Step 7: Calculate the Weighted Average Z-score
    # Formula: 50% * (12M Z-score) + 50% * (6M Z-score)
    metrics_df['Weighted_ZScore'] = 0.5 * metrics_df['MR12_ZScore'] + 0.5 * metrics_df['MR6_ZScore']

    # Step 8: Calculate the Normalized Momentum Score
    # Formula: (1 + Z-score) if Z >= 0, else (1 - Z-score)^-1
    metrics_df['Normalized_Score'] = np.where(
        metrics_df['Weighted_ZScore'] >= 0,
        1 + metrics_df['Weighted_ZScore'],
        (1 - metrics_df['Weighted_ZScore'])**-1
    )

    return metrics_df


def calculate_performance_metrics(monthly_returns: pd.Series, years: int, risk_free_rate: float = 0.0) -> dict:
    """
    Calculates key performance metrics from a series of monthly returns.

    Args:
        monthly_returns: A pandas Series of monthly returns.
        years: The number of years in the backtest period.
        risk_free_rate: The annual risk-free rate for Sharpe Ratio calculation.

    Returns:
        A dictionary containing the calculated performance metrics.
    """
    if monthly_returns.empty or years <= 0:
        return {
            "Total Return": 0, "CAGR": 0, "Annualized Volatility": 0,
            "Sharpe Ratio": 0, "Max Drawdown": 0, "Calmar Ratio": 0
        }

    total_return = (1 + monthly_returns).prod() - 1
    cagr = (1 + total_return) ** (1 / years) - 1
    annualized_volatility = monthly_returns.std() * np.sqrt(12)

    # If monthly_returns was a DataFrame, the results will be Series. Extract the scalar value.
    if isinstance(total_return, pd.Series): total_return = total_return.item()
    if isinstance(cagr, pd.Series): cagr = cagr.item()
    if isinstance(annualized_volatility, pd.Series): annualized_volatility = annualized_volatility.item()

    sharpe_ratio = (cagr - risk_free_rate) / annualized_volatility if annualized_volatility > 0 else 0

    cumulative_returns = (1 + monthly_returns).cumprod()
    peak = cumulative_returns.expanding(min_periods=1).max()
    drawdown = (cumulative_returns / peak) - 1
    max_drawdown = drawdown.min()
    if isinstance(max_drawdown, pd.Series): max_drawdown = max_drawdown.item()

    calmar_ratio = cagr / abs(max_drawdown) if max_drawdown < 0 else 0

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Max Drawdown": max_drawdown,
        "Calmar Ratio": calmar_ratio,
    }


def run_backtest(all_price_data: pd.DataFrame, benchmark_data: pd.Series, years: int):
    """
    Runs a backtest for the momentum strategy over a specified period.

    Args:
        all_price_data: DataFrame with historical prices for all stocks.
        benchmark_data: Series with historical prices for the benchmark.
        years: The duration of the backtest in years.
    """
    print(f"\n--- Running {years}-Year Backtest ---")

    backtest_end_date = all_price_data.index.max()
    backtest_start_date = backtest_end_date - pd.DateOffset(years=years)

    price_data_backtest = all_price_data[backtest_start_date:backtest_end_date]
    benchmark_data_backtest = benchmark_data[backtest_start_date:backtest_end_date]

    if price_data_backtest.empty or benchmark_data_backtest.empty:
        print(f"Error: Not enough historical data to run a {years}-year backtest.")
        return

    rebalancing_dates = price_data_backtest.resample('ME').last().index
    portfolio_returns = {}

    for i in range(len(rebalancing_dates) - 1):
        rebal_date = rebalancing_dates[i]
        next_rebal_date = rebalancing_dates[i+1]

        lookback_start = rebal_date - pd.DateOffset(months=MONTHS_OF_DATA)
        lookback_data = all_price_data[lookback_start:rebal_date]

        if lookback_data.shape[0] < MIN_TRADING_DAYS:
            continue

        momentum_scores = calculate_momentum_metrics(lookback_data)
        if momentum_scores is None or momentum_scores.empty:
            continue

        top_stocks = momentum_scores.sort_values(by='Normalized_Score', ascending=False).head(TOP_N_STOCKS)
        selected_tickers = top_stocks.index.tolist()

        holding_period_data = price_data_backtest.loc[rebal_date:next_rebal_date, selected_tickers].dropna(axis=1, how='any')
        if holding_period_data.shape[1] == 0:
            continue

        start_prices = holding_period_data.iloc[0]
        end_prices = holding_period_data.iloc[-1]

        monthly_stock_returns = (end_prices / start_prices) - 1
        monthly_portfolio_return = monthly_stock_returns.mean()

        if not np.isnan(monthly_portfolio_return):
            portfolio_returns[next_rebal_date] = monthly_portfolio_return

    if not portfolio_returns:
        print("Could not generate any valid trades during the backtest period.")
        return

    portfolio_monthly_returns = pd.Series(portfolio_returns)
    benchmark_monthly_prices = benchmark_data_backtest.resample('ME').last()
    benchmark_monthly_returns = benchmark_monthly_prices.pct_change().dropna()
    benchmark_monthly_returns = benchmark_monthly_returns[benchmark_monthly_returns.index.isin(portfolio_monthly_returns.index)]

    strategy_metrics = calculate_performance_metrics(portfolio_monthly_returns, years)
    benchmark_metrics = calculate_performance_metrics(benchmark_monthly_returns, years)

    results_df = pd.DataFrame({'Strategy': strategy_metrics, 'Benchmark': benchmark_metrics})

    # Format the output for better readability
    formatted_df = results_df.copy()
    for col in formatted_df.columns:
        formatted_df.loc['Total Return', col] = f"{results_df.loc['Total Return', col]:.2%}"
        formatted_df.loc['CAGR', col] = f"{results_df.loc['CAGR', col]:.2%}"
        formatted_df.loc['Annualized Volatility', col] = f"{results_df.loc['Annualized Volatility', col]:.2%}"
        formatted_df.loc['Sharpe Ratio', col] = f"{results_df.loc['Sharpe Ratio', col]:.2f}"
        formatted_df.loc['Max Drawdown', col] = f"{results_df.loc['Max Drawdown', col]:.2%}"
        formatted_df.loc['Calmar Ratio', col] = f"{results_df.loc['Calmar Ratio', col]:.2f}"

    print(formatted_df)


def main():
    """
    Main function to execute the Nifty 200 momentum strategy and run backtests.
    """
    print("--- Starting Momentum Strategy Backtesting ---")

    # 1. Get stock list
    nifty200_stocks = get_nifty200_stocks()
    if not nifty200_stocks:
        print("Could not retrieve stock list. Exiting.")
        return
    print(f"Successfully scraped {len(nifty200_stocks)} potential tickers.")

    # 2. Define data download period (longest backtest + lookback)
    total_years_of_data = 10 + (MONTHS_OF_DATA / 12)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=int(total_years_of_data * 365.25))

    # 3. Get all required price data
    all_price_data = get_price_data(nifty200_stocks, start_date, end_date)
    benchmark_data = get_benchmark_data('^CNX200', start_date, end_date)

    if all_price_data.empty or benchmark_data is None:
        print("Failed to download necessary price data for backtesting. Exiting.")
        return
    print(f"Successfully downloaded data for {all_price_data.shape[1]} stocks and the Nifty 200 benchmark.")

    # 4. Run backtests for different periods
    for years in [1, 3, 5, 10]:
        run_backtest(all_price_data, benchmark_data, years)

    print("\n--- Backtesting Complete ---")


if __name__ == "__main__":
    main()