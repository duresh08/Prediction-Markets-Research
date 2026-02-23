import glob
import os
from datetime import datetime, timezone
import pandas as pd
import requests
from tqdm import tqdm
import json
from src.database_tools.database_helpers import DbAccess
from src.data_types import Level, L2Data, L1Data, PlatformId
import numpy as np


def get_all_platform_tickers(
        platform: str,
        db_directory: str
) -> list[str] | None:
    """
    Helper to get all tickers under a certain platform
    """
    try:
        # create database access object by passing in database path
        db = DbAccess(db_dir=db_directory)

        # reading all the market ticker rows
        resolution = db.read_table(
            table="ticker_info",
            platform_id=platform
        )

        # if non empty result, return the outcome logged
        if not resolution.empty:
            # fetch all tickers under this platform
            return sorted(resolution["ticker_id"].unique())

        # return none if no data row found matching platform
        else:
            print(f"no ticker_info found matching platform: {platform}")
            return None

    except Exception as e:
        raise RuntimeError(f"error raised while searching for platform {platform} tickers {e}")


def get_tickers(
        path: str
):
    """
    Get list of tickers and corresponding platform
    """
    try:
        # get all kalshi tickers
        tickers = get_all_platform_tickers(
            platform="Kalshi",
            db_directory=path
        )

        return "Kalshi", tickers

    except:
        pass

    try:
        # get all polymarket tickers
        tickers = get_all_platform_tickers(
            platform="Polymarket",
            db_directory=path
        )

        return "Polymarket", tickers

    except:
        pass

    raise RuntimeError("unforseen exception while getting tickers for database file")


def get_predexon_historical_order_book(
        predexon_api_key: str,
        ticker: str,
        start_time: str,
        end_time: str,
        limit: int = 200,
) -> pd.DataFrame:
    """
    Make predexon request for historical order book data
    """

    # if predexon API key not provided, return early
    if not predexon_api_key:
        raise RuntimeError("no predexon  api key provided, cannot backfill "
                           "orderbook data or L1 data for Kalshi")

    # base url
    url = f"https://api.predexon.com/v1/kalshi/orderbooks"

    # get the start and the current time in ms from child data
    start_time = int(pd.to_datetime(start_time, utc=True).timestamp() * 1000)
    end_time = int(pd.to_datetime(end_time, utc=True).timestamp() * 1000)

    # request parameters
    params = {
        "ticker": ticker,
        "start_time": start_time,
        "end_time": end_time,
        "limit": limit
    }

    # headers for request
    headers = {
        "x-api-key": predexon_api_key,
    }

    # compiling all the orderbook snapshots
    historical_orderbook = []
    page_num = 1

    # keep parsing requests paginations while there is more data present
    while True:
        # get response
        response = requests.get(
            url=url,
            params=params,
            headers=headers
        )
        data = response.json()

        # output dataframe
        historical_orderbook.extend(data["snapshots"])

        # pagination details
        response_len = data["pagination"]["count"]
        has_more = data["pagination"]["has_more"]
        pagination_key = data["pagination"]["pagination_key"]

        print((f"Page {page_num}: " if page_num is not None else "") +
              f"Fetched {response_len} snapshots of the order book for Kalshi market {ticker}")

        page_num += 1
        # proceed if more pagination cursors are present
        if has_more and pagination_key:
            # more data present, add pagination cursor in to the query params
            params["pagination_key"] = pagination_key
        else:
            break

    # dataframe viz
    df = pd.DataFrame(historical_orderbook)

    # sort by timestamp if not empty
    if not df.empty:
        # sort by timestamp after dropping duplicates
        df = (
            df.drop_duplicates(subset=["timestamp"])
            .sort_values(["timestamp"])
            .reset_index(drop=True)
        )

    return df


def get_utc_time_col(
        df: pd.DataFrame
) -> pd.DataFrame:
    """
    Get the UTC time column for a dataframe
    """
    try:
        df["utc_time"] = df["timestamp"].apply(lambda x: datetime.fromtimestamp(x / 1000, tz=timezone.utc))
        return df
    except:
        return df


def fetch_ticker_open_close_timestamp(
        ticker: str,
        db_directory: str
) -> tuple[str, str] | None:
    """
    Helper to get the open and close time of the select ticker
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


def fetch_ticker_parent(
        ticker: str,
        db_directory: str
) -> str | None:
    """
    Helper to get the parent id of the select ticker
    """
    try:
        # create database access object by passing in database path
        db = DbAccess(db_dir=db_directory)

        # reading the parent ticker row
        resolution = db.read_table(
            table="ticker_info",
            ticker_id=ticker
        )

        # if non empty result, return the outcome logged
        if not resolution.empty:
            # fetch outcome parent id
            parent = resolution.iloc[0]["parent_event_id"]

            return parent

        # return none if no ticker row found matching this
        else:
            print(f"no ticker_info found matching: {ticker}")
            return None

    except Exception as e:
        raise RuntimeError(f"error raised while searching for ticker: {ticker} "
                           f"parent id: {e}")


def get_backfill_orderbook_snapshot(
        orderbook: pd.Series,
        ticker: str,
        db_path: str,
        cent_convert: int = 100,
) -> tuple[L1Data, L2Data]:
    """
    Backfill the order book information and append into the queue
    """
    # convert dataframe into a dict
    orderbook = orderbook.to_dict()

    # convert internal dict {price: size} to List[Level] for Yes side
    yes_levels = [
        Level(price=round(level["price"] / cent_convert, 2), size=level["size"])
        for level in sorted(orderbook["yes_bids"], key=lambda x: x["price"], reverse=True)
    ]

    # convert no bid levels into yes ask levels by computing (1 - price) conversion
    no_levels = [
        Level(price=round(level["price"] / cent_convert, 2), size=level["size"])
        for level in sorted(orderbook["yes_asks"], key=lambda x: x["price"], reverse=False)
    ]

    # use the last delta time or current time if missing
    ts_ms = orderbook["timestamp"]

    # L2 data saving
    l2_data = L2Data(
        parent_event_id=orderbook.get("market_id", fetch_ticker_parent(ticker=ticker, db_directory=db_path)),
        ticker_id=orderbook.get("market_ticker", ticker),
        platform_id=PlatformId.KLSH,
        timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
        bids=yes_levels,
        asks=no_levels,
        outcome="Yes",
        metadata=""
    )

    # L1 data saving
    if not yes_levels:
        best_bid = Level(price=np.nan, size=np.nan)
    else:
        best_bid = yes_levels[0]

    # get best ask
    if not no_levels:
        best_ask = Level(price=np.nan, size=np.nan)
    else:
        best_ask = no_levels[0]

    # compute spread
    spread = round(best_ask.price - best_bid.price, 2)

    # create L1 data object with Yes order book reference point
    l1_data = L1Data(
        parent_event_id=orderbook.get("market_id", fetch_ticker_parent(ticker=ticker, db_directory=db_path)),
        ticker_id=orderbook.get("market_ticker", ticker),
        platform_id=PlatformId.KLSH,
        timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
        best_bid=best_bid,
        best_ask=best_ask,
        outcome="Yes",
        metadata="",
        spread=spread
    )

    return l1_data, l2_data


def _serialize_l1(l1: L1Data) -> dict:
    return {
        "parent_event_id": l1.parent_event_id,
        "ticker_id": l1.ticker_id,
        "platform_id": l1.platform_id.value,
        "timestamp": l1.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%f"),
        "best_bid": json.dumps({"price": l1.best_bid.price, "size": l1.best_bid.size}),
        "best_ask": json.dumps({"price": l1.best_ask.price, "size": l1.best_ask.size}),
        "outcome": l1.outcome,
        "metadata": l1.metadata,
        "spread": l1.spread,
    }


def _serialize_l2(l2: L2Data) -> dict:
    return {
        "parent_event_id": l2.parent_event_id,
        "ticker_id": l2.ticker_id,
        "platform_id": l2.platform_id.value,
        "timestamp": l2.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%f"),
        "bids": json.dumps([{"price": l.price, "size": l.size} for l in l2.bids]),
        "asks": json.dumps([{"price": l.price, "size": l.size} for l in l2.asks]),
        "outcome": l2.outcome,
        "metadata": l2.metadata,
    }


def replace_l1_l2_data_into_db(
        l1_list: list[L1Data],
        l2_list: list[L2Data],
        ticker: str,
        db_path: str,
) -> None:
    db = DbAccess(db_dir=db_path)

    # delete all existing rows for this ticker once
    db.delete_rows("l1_data", ticker_id=ticker)
    db.delete_rows("l2_data", ticker_id=ticker)

    # bulk insert all rows in one shot
    l1_df = pd.DataFrame([_serialize_l1(l1) for l1 in l1_list])
    l2_df = pd.DataFrame([_serialize_l2(l2) for l2 in l2_list])

    l1_df.to_sql("l1_data", db.con, if_exists="append", index=False)
    l2_df.to_sql("l2_data", db.con, if_exists="append", index=False)


def resaving_l1_l2_data(
        ticker: str,
        db_path: str,
        predexon_api_key: str,
        l1_data_shape: int
) -> bool:
    """
    Replace database l1 and l2 data from predexon for select ticker if method called
    """

    # get start and end time for select ticker
    start_time, end_time = fetch_ticker_open_close_timestamp(
        ticker=ticker,
        db_directory=db_path
    )

    # get the historical orderbook response from predexon
    df = get_predexon_historical_order_book(
        predexon_api_key=predexon_api_key,
        ticker=ticker,
        start_time=start_time,
        end_time=end_time
    )

    # if data size is the same, early return
    if df.shape[0] == l1_data_shape:
        print(f"orderbook data for ticker: {ticker} same as parquet early return")
        return False

    # output list to push into the database
    l1_list = []
    l2_list = []

    # iterating over each row in the predexon dataframe
    for index, row in tqdm(df.iterrows(), total=len(df), desc="pushing historical l1+l2 to database in place"):
        # build l1 and l2 data from response
        l1, l2 = get_backfill_orderbook_snapshot(
            orderbook=row,
            ticker=ticker,
            db_path=db_path
        )

        # append to the output list
        l1_list.append(l1)
        l2_list.append(l2)

    # one delete + one bulk insert
    replace_l1_l2_data_into_db(
        l1_list=l1_list,
        l2_list=l2_list,
        ticker=ticker,
        db_path=db_path
    )

    return True
