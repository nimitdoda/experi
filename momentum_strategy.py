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
import time

# --- Constants ---
# URL for scraping Nifty 200 constituents
SCREENER_URL = "https://www.screener.in/screens/3174778/for-momentum/"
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
# Retry mechanism for yfinance downloads
MAX_RETRIES = 3
RETRY_DELAY = 5 # seconds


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
        for attempt in range(MAX_RETRIES):
            try:
                # auto_adjust=True provides adjusted prices, making 'Close' the adjusted close.
                data = yf.download(chunk, start=start_date, end=end_date, progress=False, auto_adjust=True, timeout=30)['Close']
                if not data.empty:
                    all_data_chunks.append(data)
                break  # Success, exit retry loop
            except Exception as e:
                print(f"Warning: Chunk download failed on attempt {attempt + 1}/{MAX_RETRIES}. Error: {e}")
                if attempt + 1 == MAX_RETRIES:
                    print(f"Error: Skipping chunk after {MAX_RETRIES} failed attempts.")
                else:
                    print(f"Retrying in {RETRY_DELAY} seconds...")
                    time.sleep(RETRY_DELAY)

    if not all_data_chunks:
        return pd.DataFrame()

    full_df = pd.concat(all_data_chunks, axis=1)
    full_df.dropna(axis=1, how='all', inplace=True)
    full_df = full_df.loc[:,~full_df.columns.duplicated()]

    return full_df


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

    # Step 5a: Identify and report stocks with null values before dropping them
    null_metrics = metrics_df[metrics_df.isnull().any(axis=1)]
    if not null_metrics.empty:
        print(f"\nWarning: The following {len(null_metrics)} stocks have insufficient data and will be excluded:")
        for stock in null_metrics.index:
            # Identify the specific reason for exclusion
            reasons = [col for col in null_metrics.columns if pd.isnull(null_metrics.loc[stock, col])]
            print(f"- {stock}: Missing data for {', '.join(reasons)}")

    # Drop stocks with NaN values (insufficient data for a specific calculation)
    metrics_df.dropna(inplace=True)
    if metrics_df.empty:
        print("\nError: No stocks remaining after filtering for data sufficiency.")
        return None

    # Step 6: Calculate Z-scores for each Momentum Ratio
    # Formula: [Value - Mean] / Std.Dev
    metrics_df['MR12_ZScore'] = (metrics_df['MR12'] - metrics_df['MR12'].mean()) / metrics_df['MR12'].std()
    metrics_df['MR6_ZScore'] = (metrics_df['MR6'] - metrics_df['MR6'].mean()) / metrics_df['MR6'].std()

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


def main():
    """
    Main function to execute the Nifty 200 momentum strategy.
    """
    print("--- Running Nifty 200 Momentum Strategy ---")

    # 1. Get stock list
    nifty200_stocks = get_nifty200_stocks()
    if not nifty200_stocks:
        print("Could not retrieve stock list. Exiting.")
        return
    print(f"Successfully scraped {len(nifty200_stocks)} potential tickers.")

    # 2. Get price data
    end_date = datetime.now()
    start_date = end_date - timedelta(days=MONTHS_OF_DATA * 30)
    price_data = get_price_data(nifty200_stocks, start_date, end_date)

    if price_data.empty:
        print("No price data downloaded. Exiting.")
        return
    print(f"Successfully downloaded price data for {price_data.shape[1]} stocks.")

    # 3. Calculate momentum metrics
    momentum_scores = calculate_momentum_metrics(price_data)

    if momentum_scores is None or momentum_scores.empty:
        print("Could not calculate momentum scores due to data issues. Exiting.")
        return
    print(f"Calculated momentum metrics for {len(momentum_scores)} eligible stocks.")

    # 4. Select and display top stocks
    top_stocks = momentum_scores.sort_values(by='Normalized_Score', ascending=False).head(TOP_N_STOCKS)

    print(f"\n--- Top {TOP_N_STOCKS} Momentum Stocks ---")
    print(top_stocks)
    print("\n--- Strategy Execution Complete ---")


if __name__ == "__main__":
    main()