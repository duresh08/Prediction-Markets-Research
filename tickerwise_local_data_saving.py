import gc
import os
import sys
from tqdm import tqdm
from pathlib import Path
import glob
import pandas as pd
from database_tools.database_helpers import DbAccess
from killswitch_engage import resaving_l1_l2_data


def save_data(
        table: str,
        platform: str,
        ticker: str,
        dir_name: str = "./tickerwise_data",
        db: DbAccess = None,
        timestamp_col: str = "timestamp",
) -> None:
    """
    Function to save l1/l2/trade data into directory
    """
    # check if it already exists
    if os.path.exists(f'{dir_name}/{platform}/{table}/{ticker}.parquet'):
        return

    # pulling l1 data from database
    data = db.read_table(
        table=table,
        platform_id=platform,
        ticker_id=ticker
    )

    # create directories if they do not exist
    os.makedirs(f'{dir_name}/{platform}/{table}', exist_ok=True)

    # remove duplicates
    data = (
        data.drop_duplicates([timestamp_col])
        .sort_values([timestamp_col])
        .reset_index(drop=True)
    )

    # push data into the directories as parquet files
    data.to_parquet(f'{dir_name}/{platform}/{table}/{ticker}.parquet')

    return


def check_processed_tickers(
        dir_name: str
) -> set:
    """
    Check for processed tickers and return unique set of processed tickers
    """
    if os.path.exists(dir_name + "\\processed_tickers.csv"):
        processed_tickers = pd.read_csv(dir_name + "\\processed_tickers.csv")["ticker"]
        processed_tickers = set(processed_tickers)
    else:
        processed_tickers = set()

    return processed_tickers


def level_data_saving(
        db_directory: str,
        predexon_api_key: str,
        dir_name: str,
) -> None:
    """
    Function to save l1/l2 data into directory
    """
    # create database access object by passing in database path
    db = DbAccess(db_dir=db_directory)

    try:
        # get the ticker level data from existing db
        ticker_info = db.read_table(table="ticker_info")
    except Exception as e:
        raise ValueError(f"error raised while reading ticker_info: {e}")

    # get processed tickers
    processed_tickers = check_processed_tickers(dir_name=dir_name)

    # iterate over the platforms
    # for platform in ticker_info["platform_id"].unique():
    for platform in ["Kalshi"]:
        # initialize all tickers under said platform
        tickers = sorted(ticker_info[ticker_info["platform_id"] == platform]["ticker_id"].unique())

        # iterate over tickers
        for ticker in tqdm(tickers, desc="processing ticker data", total=len(tickers), file=sys.stdout):
            # log
            tqdm.write(f"processing ticker {ticker}, platform {platform}")

            # saving trades, l1 and l2 data
            save_data(table="l1_data", platform=platform, ticker=ticker, dir_name=dir_name, db=db)
            save_data(table="l2_data", platform=platform, ticker=ticker, dir_name=dir_name, db=db)
            save_data(table="trades", platform=platform, ticker=ticker, dir_name=dir_name, db=db)

            if platform == "Kalshi":
                # check size of l1/l2 versus the trade data for kalshi
                try:
                    rerun_condition_checker(
                        dir_name=dir_name,
                        platform=platform,
                        ticker=ticker,
                        db_directory=db_directory,
                        predexon_api_key=predexon_api_key,
                        processed_tickers=processed_tickers
                    )
                except:
                    continue

            # clear ram
            gc.collect()

            # add processed_tickers into the dataframe
            pd.DataFrame({"ticker": list(processed_tickers)}).to_csv(".\\processed_tickers.csv", index=False)

    return


def rerun_condition_checker(
        dir_name: str,
        platform: str,
        ticker: str,
        db_directory: str,
        predexon_api_key: str,
        processed_tickers: set
) -> None:
    """
    Check if the l1/l2 data has to be replaced
    """
    # check if it exists in the processed tickers
    if ticker in processed_tickers:
        print(f"ticker: {ticker} already processed and checked, early return")
        return

        # check the range of timestamps covered by the trade data and l1 data
    (trade_data, trade_start_timestamp, trade_end_timestamp) = get_dataframe_min_max_timestamp(
        dir_name=dir_name, platform=platform, ticker=ticker, table="trades", timestamp_col="timestamp"
    )
    (l1_data, l1_start_timestamp, l1_end_timestamp) = get_dataframe_min_max_timestamp(
        dir_name=dir_name, platform=platform, ticker=ticker, table="l1_data", timestamp_col="timestamp"
    )

    # trade and l1 seconds window
    trade_window = (pd.to_datetime(trade_end_timestamp) - pd.to_datetime(trade_start_timestamp)).total_seconds()
    l1_window = (pd.to_datetime(l1_end_timestamp) - pd.to_datetime(l1_start_timestamp)).total_seconds()

    # trade amd l1 seconds shape
    trade_shape = trade_data.shape[0]
    l1_shape = l1_data.shape[0]

    # ratio of time window or taio of shape threshold
    if l1_window / trade_window < 0.9 or l1_shape / trade_shape < 1:
        # re-save data if required
        if resaving_l1_l2_data(
                ticker=ticker,
                db_path=db_directory,
                predexon_api_key=predexon_api_key,
                l1_data_shape=l1_shape
        ):
            # re-saving l1 and l2 data
            save_data(table="l1_data", platform=platform, ticker=ticker, dir_name=dir_name,
                      db=DbAccess(db_dir=db_directory))
            save_data(table="l2_data", platform=platform, ticker=ticker, dir_name=dir_name,
                      db=DbAccess(db_dir=db_directory))

    # add ticker to already processed ticker set
    processed_tickers.add(ticker)

    return


def get_dataframe_min_max_timestamp(
        dir_name: str,
        platform: str,
        ticker: str,
        table: str,
        timestamp_col: str = "timestamp"
) -> tuple[pd.DataFrame, str, str]:
    """
    Read dataframe based on metadata passed, return dataframe, minimum and maximum timestamp value
    """

    # check the range of timestamps covered by the trade data
    df = pd.read_parquet(f'{dir_name}/{platform}/{table}/{ticker}.parquet')

    # if empty raise exception
    if df.empty:
        raise IndexError(f"no {table} data for ticker: {ticker} platform: {platform}")

    # get start and end trade timestamp
    start_timestamp = df[timestamp_col].min()
    end_timestamp = df[timestamp_col].max()

    return df, start_timestamp, end_timestamp


def fetch_resolution_price(
        ticker: str,
        db_directory: str
) -> int | None:
    """
    Helper to get the resolution price of the ticker
    """
    try:
        # create database access object by passing in database path
        db = DbAccess(db_dir=db_directory)

        # reading the resolution price from ticker_info table
        resolution = db.read_table(
            table="ticker_info",
            ticker_id=ticker
        )

        # if non empty result, return the outcome logged
        if not resolution.empty:
            # fetch outcome string
            outcome = resolution.iloc[0]["outcome"]

            # positive outcome
            if outcome == "Yes" or outcome == "Up":
                return 1

            # negative outcome
            if outcome == "No" or outcome == "Down":
                return 0

            else:
                return None

        # return none if no ticker row found matching this
        else:
            print(f"no ticker_info found matching: {ticker}")
            return None

    except Exception as e:
        raise RuntimeError(f"error raised while searching for resolution price: {e}")


def fetch_ticker_open_close_timestamp(
        ticker: str,
        db_directory: str
) -> tuple[str, str] | None:
    """
    Helper to get the resolution price of the ticker
    """
    try:
        # create database access object by passing in database path
        db = DbAccess(db_dir=db_directory)

        # reading the open and close time row
        resolution = db.read_table(
            table="ticker_info",
            ticker_id=ticker
        )

        # if non empty result, return the outcome logged
        if not resolution.empty:
            # fetch outcome open and close time
            start_time = resolution.iloc[0]["start_timestamp"]
            end_time = resolution.iloc[0]["end_timestamp"]

            return start_time, end_time

        # return none if no ticker row found matching this
        else:
            print(f"no ticker_info found matching: {ticker}")
            return None

    except Exception as e:
        raise RuntimeError(f"error raised while searching for "
                           f"open and close time: {e}")


if __name__ == '__main__':
    # output path dir name
    out = "parquet_output"

    # predexon api key
    predexon_api_key = "PREDEXON_API_KEY"

    # directory containing all database files
    db_iter_path = ".\\db_motherload"

    # get iterable list of all database objects within
    db_iter = glob.glob(os.path.join(db_iter_path, "*db"))

    # iterating over database .db files
    for db_path in db_iter:
        # log
        db = db_path.split("\\")[-1]
        print(f'processing database file: {db}')

        # Absolute path to data directory
        tickerwise_dir = PROJECT_ROOT / out

        try:
            # saving all the database l1, l2 and trade data
            level_data_saving(
                db_directory=str(db_path),
                predexon_api_key=predexon_api_key,
                dir_name=str(tickerwise_dir)
            )

        except:
            continue
