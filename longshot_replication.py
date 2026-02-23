import glob
import json
import os
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from src.database_tools.database_helpers import DbAccess
import statsmodels.api as sm
import numpy as np
from linearmodels.iv import IV2SLS

plt.style.use("dark_background")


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


def get_all_ticker_info(
        db_iter_path: str,
        table: str = "ticker_info"
) -> pd.DataFrame:
    """
    Get ticker_info dataframes for all the database files in a directory
    """
    # get iterable list of all database objects within
    db_iter = glob.glob(os.path.join(db_iter_path, "*db"))

    # output result
    ret = []

    # iterating over database .db files
    for db_path in tqdm(db_iter, desc="processing all ticker_info tables for db directory"):
        # log
        db_str = db_path.split("\\")[-1]
        print(f'processing database file: {db_str}')

        # get ticker_info table
        ticker_info = DbAccess(db_dir=db_path).read_table(
            table=table,
        )

        # add to output
        ret.append(ticker_info)

    # concatenate as dataframe and return
    ret = pd.concat(ret, ignore_index=True)

    return ret


def extract_category(metadata):
    """
    Get category column from metadata in parent_events table
    """
    try:
        return json.loads(metadata).get("category")
    except Exception:
        return None


def panel_building(
        db_iter_path: str,
        files_directory: str,
        platform: str = "Polymarket",
        data_ratio_thresh: float = 0.9,
        data_shape_thresh: int = 10
) -> pd.DataFrame:
    """
    Helper to build panel data for grouping
    """
    # initializing all ticker_info into one table
    ticker_info = get_all_ticker_info(db_iter_path=db_iter_path, table="ticker_info")
    parent_events = get_all_ticker_info(db_iter_path=db_iter_path, table="parent_events")
    parent_events["category"] = parent_events["metadata"].apply(extract_category)

    # output list
    res = []

    # fetching ticker files iteratble list
    ticker_files = os.listdir(f"{files_directory}\\{platform}\\l2_data")

    # iterating over the parquet files
    for file in tqdm(ticker_files, desc=f"processing ticker-wise files for platform: {platform}"):
        try:
            # read l2 and trade data from parquet files
            l2_data = pd.read_parquet(f"{files_directory}/{platform}/l2_data/{file}")
            trades = pd.read_parquet(f"{files_directory}/{platform}/trades/{file}")

            # get ticker, parent event, category, outcome and payoff of the ticker
            ticker = file.split(".parquet")[0]
            parent_event_id = ticker_info[ticker_info["ticker_id"] == ticker].iloc[0]["parent_event_id"]
            category = parent_events[parent_events["slug"] == parent_event_id].iloc[0]["category"]
            outcome = ticker_info[ticker_info["ticker_id"] == ticker].iloc[0]["outcome"]

            if outcome == "Yes":
                payoff = 1
            elif outcome == "No":
                payoff = 0

            if outcome == "Up":
                payoff = 1
            elif outcome == "Down":
                payoff = 0

            # continue is empty l2 or trade data
            if l2_data.empty or trades.empty:
                print(f"empty l2 or trade data for ticker: {ticker}, continue")
                continue

            # computing the ratio of l2 timestamp seconds available compared to trades
            data_ratio = (
                    (pd.to_datetime(l2_data["timestamp"].max()) -
                     pd.to_datetime(l2_data["timestamp"].min())).total_seconds() /
                    (pd.to_datetime(trades["timestamp"].max()) -
                     pd.to_datetime(trades["timestamp"].min())).total_seconds()
            )

            # checking for data ratio and shape threshold
            if (data_ratio > data_ratio_thresh and
                    l2_data.shape[0] > data_shape_thresh and
                    trades.shape[0] > data_shape_thresh
            ):
                # building panel for analysis
                panel_df = build_panel_from_l2_and_trades(
                    l2_data=l2_data,
                    trades=trades,
                    payoff=payoff,
                    ticker=ticker,
                    category=category,
                )

                # append to output
                res.append(panel_df)

        except Exception as e:
            print(e)

    # build list into dataframe
    res = pd.concat(res, ignore_index=True)

    # mid price returns
    res["ret"] = res["outcome"] - res["mid"]

    # vwap returns
    res["vwap_ret"] = res["outcome"] - res["vwap"]

    return res


def build_panel_from_l2_and_trades(
        l2_data: pd.DataFrame,
        trades: pd.DataFrame,
        payoff: int,
        ticker: str,
        category: str,
        cum_volume_thresh: int = 100,
        spread_thresh: float = 0.1,
        depth_diameter: float = 0.1,
        depth_threshold: int = 100
) -> pd.DataFrame:
    """
    Actual building process of panel data for grouping once l2 and trade data provided
    """
    # remove redundant column and sort l2 and trade data
    temp_l2 = (
        l2_data.drop(columns=['parent_event_id', 'ticker_id', 'platform_id', 'metadata'])
        .sort_values(["timestamp"])
        .reset_index(drop=True)
    )
    temp_trades = (
        trades.drop(columns=['trade_id', 'parent_event_id', 'ticker_id', 'platform_id', 'metadata', 'maker_address',
                             'taker_address'])
        .sort_values(["timestamp"])
        .reset_index(drop=True)
    )

    # output to save panel data into
    rows = []

    # iterating over l2 data rows
    for idx, row in tqdm(temp_l2.iterrows(), desc=f"processing level 2 for ticker: {ticker} data to build panel"):

        # building timestamp, bids, ask and cumulative volume data
        timestamp = row["timestamp"]
        bids = json.loads(row["bids"])
        asks = json.loads(row["asks"])
        cum_volume = temp_trades[temp_trades["timestamp"] < timestamp]

        # cumulative volume calculation
        if not cum_volume.empty:
            cum_volume = cum_volume["size"].sum()
        else:
            print("no trade data before this timestamp, continue")
            print('-' * 69)
            continue

        # threshold
        if cum_volume < cum_volume_thresh:
            print(f"cumulative volume: {cum_volume} traded less than {cum_volume_thresh}, continue")
            print('-' * 69)
            continue

        # get best bid and best ask information
        try:
            best_bid_level = bids[0]
            best_bid_price = best_bid_level["price"]
            best_bid_size = best_bid_level["size"]
        except IndexError:
            print("no bid levels present")
            print('-' * 69)
            continue

        try:
            best_ask_level = asks[0]
            best_ask_price = best_ask_level["price"]
            best_ask_size = best_ask_level["size"]
        except IndexError:
            print("no ask levels present")
            print('-' * 69)
            continue

        # compute spread, mid and vwap price
        spread = best_ask_price - best_bid_price
        mid_price = (best_bid_price + best_ask_price) / 2
        vwap = (
                (
                        (best_bid_price * best_bid_size) +
                        (best_ask_price * best_ask_size)
                ) /
                (
                        best_bid_size + best_ask_size
                )
        )

        # spread over threshold check for validity
        if spread > spread_thresh:
            print(f"spread: {spread: 0.2f} > {spread_thresh} level, ignore orderbook snapshot")
            print('-' * 69)
            continue

        # build order depths
        bids_df = pd.DataFrame(bids)
        bid_depth = bids_df[bids_df["price"] >= (mid_price - (depth_diameter / 2))]

        asks_df = pd.DataFrame(asks)
        ask_depth = asks_df[asks_df["price"] <= (mid_price + (depth_diameter / 2))]

        depth = (bid_depth["size"].sum() + ask_depth["size"].sum()) / 2

        # depth threshold cutoff check
        if depth < depth_threshold:
            print(f"depth for orderbook snapshot < {depth_threshold}, continue")
            print('-' * 69)
            continue

        # append to output
        rows.append({
            "timestamp": timestamp,
            "bid": best_bid_price,
            "ask": best_ask_price,
            "mid": mid_price,
            "vwap": vwap,
            "spread": spread,
            "depth": depth,
            "cum_volume": cum_volume,
            "outcome": payoff,
            "market_id": ticker,
            "category": category
        })

    # check if the output list is empty
    if not rows:
        print("no data to concatenate")
        return pd.DataFrame()

    # return panel dataframe
    panel_df = pd.DataFrame(rows)

    return panel_df


# =========================
# --- SIGNIFICANCE STARS ---
# =========================
def get_stars(p):
    if p < 0.01:
        return "***"
    elif p < 0.05:
        return "**"
    elif p < 0.1:
        return "*"
    return ""


# =========================
# --- SPREAD BUCKETS ---
# =========================
def assign_spread_bucket(s):
    if s <= 1:
        return "S <= 1"
    elif s <= 3:
        return "1 < S <= 3"
    elif s <= 5:
        return "3 < S <= 5"
    else:
        return "S > 5"


# =========================
# --- REGRESSION ---
# =========================
def run_longshot_regression(g: pd.DataFrame):
    g = g.dropna(subset=["price_bin", "ret"])

    X = pd.get_dummies(g["price_bin"], prefix="bin")

    for i in range(5):
        if f"bin_{i}" not in X.columns:
            X[f"bin_{i}"] = 0

    X = X[[f"bin_{i}" for i in range(5)]]
    y = g["ret"]

    model = sm.OLS(y, X).fit(
        cov_type="cluster",
        cov_kwds={"groups": g["expiration_date"]}
    )

    return model, g


# =========================
# --- FORMAT COEF + SE ---
# =========================
def format_coef_se(model, var):
    coef = model.params[var]
    se = model.bse[var]
    p = model.pvalues[var]

    return f"{coef:.2f}{get_stars(p)}", f"({se:.2f})"


# =========================
# --- BUILD ONE COLUMN ---
# =========================
def build_column(model, g: pd.DataFrame):
    col = {}

    # bins
    for i in range(5):
        coef, se = format_coef_se(model, f"bin_{i}")
        col[f"bin_{i}"] = coef
        col[f"bin_{i}_se"] = se

    # small / large
    small = (model.params["bin_0"] + model.params["bin_1"]) / 2
    large = (
                    model.params["bin_2"]
                    + model.params["bin_3"]
                    + model.params["bin_4"]
            ) / 3

    col["Small Probabilities"] = f"{small:.2f}"
    col["Small Probabilities_se"] = ""

    col["Large Probabilities"] = f"{large:.2f}"
    col["Large Probabilities_se"] = ""

    diff = large - small
    col["Large - Small"] = f"{diff:.2f}"
    col["Large - Small_se"] = ""

    # stats
    col["R2"] = f"{model.rsquared:.4f}"
    col["Expiration Days"] = str(g["expiration_date"].nunique())
    col["Observations"] = str(int(model.nobs))

    return col


def plot_figure_1(table: pd.DataFrame, results_dir="results"):
    """
    Replicate Figure 1 from Table II output.
    """

    os.makedirs(results_dir, exist_ok=True)

    # =========================
    # --- EXTRACT BIN VALUES ---
    # =========================
    # NOTE: your table has multi-line rows, so we take only coefficient rows

    bin_rows = [
        "0 <= Price < 20",
        "20 <= Price < 40",
        "40 <= Price < 60",
        "60 <= Price < 80",
        "80 <= Price < 100",
    ]

    plot_df = table.loc[bin_rows].copy()

    # convert to numeric (strip stars if present)
    def to_float(x):
        if isinstance(x, str):
            return float(x.replace("*", ""))
        return float(x)

    plot_df = plot_df.applymap(to_float)

    # =========================
    # --- SETUP ---
    # =========================
    x = np.arange(len(bin_rows))  # 0..4
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    cols = plot_df.columns.tolist()

    # =========================
    # --- BAR PLOTS ---
    # =========================
    for i, col in enumerate(cols):
        ax.bar(
            x + i * width - width,
            plot_df[col].values,
            width,
            label=col
        )

    # =========================
    # --- FORMATTING ---
    # =========================
    ax.set_xticks(x)
    ax.set_xticklabels(["1", "2", "3", "4", "5"])

    ax.set_xlabel("Pricing Quantile")
    ax.set_ylabel("Returns to Expiration")

    ax.axhline(0, linewidth=1)

    ax.legend()

    plt.tight_layout()

    # =========================
    # --- SAVE ---
    # =========================
    path = os.path.join(results_dir, "figure_1.png")
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved Figure 1 to {path}")


def add_price_bins(df: pd.DataFrame, price_col="mid"):
    """
    Adds price_bin column (0–4) based on fixed intervals.
    Matches paper exactly but scaled for [0,1].

    Returns updated df.
    """

    df = df.copy()

    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    df["price_bin"] = pd.cut(
        df[price_col],
        bins=bins,
        labels=False,
        include_lowest=False,  # (0, 0.2]
        right=False  # [a, b)
    )

    return df


def build_table_2(df: pd.DataFrame, results_dir="results"):
    # =========================
    # --- EXPIRATION DATE ---
    # =========================
    df = df.copy()

    df["tickdate"] = pd.to_datetime(df["timestamp"], format="mixed", utc=True).dt.date

    exp_group = (
        df.groupby("market_id")
        .agg(expiration_date=("tickdate", "max"))
        .reset_index()
    )

    df = pd.merge(df, exp_group, how="left", on="market_id")

    os.makedirs(results_dir, exist_ok=True)

    results = {}

    # =========================
    # --- ALL ---
    # =========================
    model, g = run_longshot_regression(df)
    results["All"] = build_column(model, g)

    # =========================
    # --- CATEGORY ---
    # =========================
    # preserve original category order as they appear in the df
    categories_in_order = (
        df["category"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    for category in categories_in_order:
        subdf = df[df["category"].astype(str) == category]
        if subdf.empty:
            continue
        model, g = run_longshot_regression(subdf)
        results[category] = build_column(model, g)

    # =========================
    # --- BUILD MULTI-LINE TABLE ---
    # =========================
    table = pd.DataFrame(results)

    # --- dynamic column ordering ---
    # if Sports/Financial exist, put them first, then any remaining categories, and always end with All
    preferred_first = [c for c in ["Sports", "Financial"] if c in table.columns]
    remaining = [c for c in table.columns if c not in preferred_first and c != "All"]
    col_order = preferred_first + remaining + (["All"] if "All" in table.columns else [])

    table = table[col_order]

    # =========================
    # --- ROW STRUCTURE ---
    # =========================
    rows = [
        "bin_0", "bin_0_se",
        "bin_1", "bin_1_se",
        "bin_2", "bin_2_se",
        "bin_3", "bin_3_se",
        "bin_4", "bin_4_se",
        "Small Probabilities",
        "Large Probabilities",
        "Large - Small",
        "R2",
        "Expiration Days",
        "Observations",
    ]
    table = table.loc[rows]

    # rename rows
    row_names = [
        "0 <= Price < 20", "",
        "20 <= Price < 40", "",
        "40 <= Price < 60", "",
        "60 <= Price < 80", "",
        "80 <= Price < 100", "",
        "Small Probabilities",
        "Large Probabilities",
        "Large - Small",
        "R Squared",
        "Expiration Days",
        "Observations",
    ]
    table.index = row_names

    # =========================
    # --- SAVE ---
    # =========================
    path = os.path.join(results_dir, "table_2.csv")
    table.to_csv(path)

    print(f"Saved Table II to {path}")
    return table


def plot_figure_2(
        table_spread: pd.DataFrame,
        table_depth: pd.DataFrame,
        table_volume: pd.DataFrame,
        results_dir="results"
):
    """
    Full Figure II using spread, depth, volume tables.
    """

    os.makedirs(results_dir, exist_ok=True)

    # =========================
    # --- HELPER ---
    # =========================
    def extract_bias(table):
        row = "Large - Small"
        s = table.loc[row].copy()

        def to_float(x):
            if isinstance(x, str):
                return float(x.replace("*", ""))
            return float(x)

        s = s.apply(to_float)

        parsed = {}

        for col in s.index:
            if "|" not in col:
                continue

            category, bucket = col.split("|")
            category = category.strip()
            bucket = bucket.strip()

            if category not in parsed:
                parsed[category] = []

            parsed[category].append((bucket, s[col]))

        return parsed

    # =========================
    # --- EXTRACT ---
    # =========================
    spread_data = extract_bias(table_spread)
    depth_data = extract_bias(table_depth)
    volume_data = extract_bias(table_volume)

    # =========================
    # --- ORDERING ---
    # =========================

    def sort_vals(parsed):
        def extract_q(x):
            return int(x[0].replace("Q", ""))

        return {k: sorted(v, key=extract_q) for k, v in parsed.items()}

    spread_data = sort_vals(spread_data)
    depth_data = sort_vals(depth_data)
    volume_data = sort_vals(volume_data)

    # =========================
    # --- PLOT ---
    # =========================
    x = np.arange(1, 5)

    plt.figure(figsize=(10, 6))

    for category in spread_data:

        # --- SPREAD (solid) ---
        y = [v[1] for v in spread_data[category]]
        plt.plot(
            x, y,
            linestyle="-",
            linewidth=2,
            label=f"{category} Spreads"
        )

        # --- DEPTH (dashed) ---
        if category in depth_data:
            y = [v[1] for v in depth_data[category]]
            plt.plot(
                x, y,
                linestyle="--",
                linewidth=2,
                label=f"{category} Depth"
            )

        # --- VOLUME (light) ---
        if category in volume_data:
            y = [v[1] for v in volume_data[category]]
            plt.plot(
                x, y,
                linestyle="-",
                alpha=0.4,
                linewidth=2,
                label=f"{category} Volume"
            )

    # =========================
    # --- FORMAT ---
    # =========================
    plt.xlabel("Liquidity Quantile")
    plt.ylabel("Favorite - Longshot Bias in Returns to Expiration")

    plt.title("Figure II: Effect of Liquidity on Bias")

    plt.axhline(0)

    plt.legend()
    plt.tight_layout()

    # =========================
    # --- SAVE ---
    # =========================
    path = os.path.join(results_dir, "figure_2.png")
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved Figure II to {path}")


# =========================
# --- MAIN TABLE III ---
# =========================
def build_table_3(df: pd.DataFrame, results_dir="results"):
    df = df.copy()

    # =========================
    # --- EXPIRATION DATE ---
    # =========================
    df["tickdate"] = pd.to_datetime(
        df["timestamp"], format="mixed", utc=True
    ).dt.date

    exp_group = (
        df.groupby("market_id")
        .agg(expiration_date=("tickdate", "max"))
        .reset_index()
    )

    df = pd.merge(df, exp_group, on="market_id", how="left")

    # =========================
    # --- SPREAD BUCKETS ---
    # =========================
    df["spread_q"] = pd.qcut(
        df["spread"],
        4,
        labels=False,
        duplicates="drop"
    )

    os.makedirs(results_dir, exist_ok=True)

    results = {}

    # =========================
    # --- LOOP: category × spread bucket ---
    # =========================
    for category, g_cat in df.groupby("category"):

        for q, sub in g_cat.groupby("spread_q"):

            if sub.empty:
                continue

            model, g = run_longshot_regression(sub)

            col_name = f"{category} | Q{int(q) + 1}"
            results[col_name] = build_column(model, g)

    # =========================
    # --- BUILD TABLE ---
    # =========================
    table = pd.DataFrame(results)

    # =========================
    # --- COLUMN ORDER (Panel A / B style) ---
    # =========================
    spread_order = ["Q1", "Q2", "Q3", "Q4"]

    final_cols = []

    for category in df["category"].dropna().unique():
        for s in spread_order:
            col = f"{category} | {s}"
            if col in table.columns:
                final_cols.append(col)

    table = table[final_cols]

    # =========================
    # --- ROW STRUCTURE ---
    # =========================
    rows = [
        "bin_0", "bin_0_se",
        "bin_1", "bin_1_se",
        "bin_2", "bin_2_se",
        "bin_3", "bin_3_se",
        "bin_4", "bin_4_se",
        "Small Probabilities",
        "Large Probabilities",
        "Large - Small",
        "R2",
        "Expiration Days",
        "Observations",
    ]

    table = table.loc[rows]

    # =========================
    # --- RENAME ROWS ---
    # =========================
    table.index = [
        "0 <= Price < 20", "",
        "20 <= Price < 40", "",
        "40 <= Price < 60", "",
        "60 <= Price < 80", "",
        "80 <= Price < 100", "",
        "Small Probabilities",
        "Large Probabilities",
        "Large - Small",
        "R^2",
        "Expiration Days",
        "Observations",
    ]

    # =========================
    # --- SAVE ---
    # =========================
    path = os.path.join(results_dir, "table_3.csv")
    table.to_csv(path)

    print(f"Saved Table III to {path}")

    return table


def build_liquidity_table(
        df: pd.DataFrame,
        liquidity_col: str,
        label: str,
        results_dir="results"
):
    """
    General Table III builder for any liquidity measure.
    liquidity_col: "spread", "depth", or "cum_volume"
    label: used for saving (e.g., "depth", "volume")
    """

    df = df.copy()

    # =========================
    # --- EXPIRATION DATE ---
    # =========================
    df["tickdate"] = pd.to_datetime(
        df["timestamp"], format="mixed", utc=True
    ).dt.date

    exp_group = (
        df.groupby("market_id")
        .agg(expiration_date=("tickdate", "max"))
        .reset_index()
    )

    df = pd.merge(df, exp_group, on="market_id", how="left")

    # =========================
    # --- QUANTILES ---
    # =========================
    q_col = f"{liquidity_col}_q"
    df[q_col] = pd.qcut(df[liquidity_col], 4, labels=False)

    results = {}

    # =========================
    # --- LOOP: category × quantile ---
    # =========================
    for category, g_cat in df.groupby("category"):

        for q in sorted(g_cat[q_col].dropna().unique()):

            sub = g_cat[g_cat[q_col] == q]

            if sub.empty:
                continue

            model, g = run_longshot_regression(sub)

            col_name = f"{category} | Q{int(q) + 1}"  # 1–4 indexing
            results[col_name] = build_column(model, g)

    table = pd.DataFrame(results)

    # =========================
    # --- COLUMN ORDER ---
    # =========================
    quantile_order = ["Q1", "Q2", "Q3", "Q4"]

    final_cols = []

    for category in df["category"].dropna().unique():
        for q in quantile_order:
            col = f"{category} | {q}"
            if col in table.columns:
                final_cols.append(col)

    table = table[final_cols]

    # =========================
    # --- ROW STRUCTURE ---
    # =========================
    rows = [
        "bin_0", "bin_0_se",
        "bin_1", "bin_1_se",
        "bin_2", "bin_2_se",
        "bin_3", "bin_3_se",
        "bin_4", "bin_4_se",
        "Small Probabilities",
        "Large Probabilities",
        "Large - Small",
        "R2",
        "Expiration Days",
        "Observations",
    ]

    table = table.loc[rows]

    table.index = [
        "0 <= Price < 20", "",
        "20 <= Price < 40", "",
        "40 <= Price < 60", "",
        "60 <= Price < 80", "",
        "80 <= Price < 100", "",
        "Small Probabilities",
        "Large Probabilities",
        "Large - Small",
        "R^2",
        "Expiration Days",
        "Observations",
    ]

    # =========================
    # --- SAVE ---
    # =========================
    os.makedirs(results_dir, exist_ok=True)

    path = os.path.join(results_dir, f"table_3_{label}.csv")
    table.to_csv(path)

    print(f"Saved {label} Table III to {path}")

    return table


def build_table_3_depth(df: pd.DataFrame):
    return build_liquidity_table(
        df=df,
        liquidity_col="depth",
        label="depth"
    )


def build_table_3_volume(df: pd.DataFrame):
    return build_liquidity_table(
        df=df,
        liquidity_col="cum_volume",
        label="volume"
    )


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)
    return path


def plot_correlation_heatmap(
        corr_df: pd.DataFrame,
        title: str,
        save_path: str | None = None,
        show: bool = True,
):
    """
    Plot a seaborn heatmap for a correlation matrix.
    Optionally save to PNG.
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        square=True,
        cbar=True
    )
    plt.title(title)
    plt.tight_layout()

    # save before show/close
    if save_path is not None:
        plt.savefig(save_path, dpi=300)

    if show:
        plt.show()

    plt.close()  # IMPORTANT in loops


def extract_pairwise_corrs(corr_df: pd.DataFrame):
    """
    Extract specific correlations like in the paper table.
    """
    return {
        "LnSpread-LnDepth": corr_df.loc["log_spread", "log_depth"],
        "LnSpread-LnVolm": corr_df.loc["log_spread", "log_volume"],
        "LnDepth-LnVolm": corr_df.loc["log_depth", "log_volume"],
    }


def compute_summary_stats(g: pd.DataFrame):
    """
    Compute equal-weighted means + counts.
    """
    summary = {}

    # equal-weighted means
    summary["Equal-weighted Spread"] = g["spread"].mean()
    summary["Equal-weighted Depth"] = g["depth"].mean()
    summary["Equal-weighted Volume"] = g["cum_volume"].mean()

    # counts
    summary["Number of Observations"] = len(g)

    # number of securities
    if "market_id" in g.columns:
        summary["Number of Securities"] = g["market_id"].nunique()
    else:
        summary["Number of Securities"] = np.nan

    return summary


def _safe_log_series(x: pd.Series) -> pd.Series:
    """
    Safe log: converts <=0 to NaN before taking log.
    """
    x = pd.to_numeric(x, errors="coerce")
    x = x.where(x > 0, np.nan)
    return np.log(x)


def ensure_log_columns(
        df: pd.DataFrame,
        *,
        spread_col: str = "spread",
        depth_col: str = "depth",
        volume_col: str = "cum_volume",
        overwrite: bool = False,
) -> pd.DataFrame:
    """
    Ensure log_spread/log_depth/log_volume exist and are well-defined.
    If overwrite=False, only creates missing log columns.
    """
    out = df.copy()

    if overwrite or "log_spread" not in out.columns:
        out["log_spread"] = _safe_log_series(out[spread_col])

    if overwrite or "log_depth" not in out.columns:
        out["log_depth"] = _safe_log_series(out[depth_col])

    if overwrite or "log_volume" not in out.columns:
        out["log_volume"] = _safe_log_series(out[volume_col])

    return out


def compute_block(
        g: pd.DataFrame,
        label: str,
        *,
        results_dir: str | None = None,
        plot: bool = True,
        show: bool = False,
):
    """
    Compute everything for a given subset (All or category),
    and optionally save a heatmap.
    """

    # --- correlation matrix ---
    corr_df = g[["log_spread", "log_depth", "log_volume"]].corr()

    # --- optional heatmap ---
    if plot:
        save_path = None
        if results_dir is not None:
            safe_label = str(label).replace(" ", "_").replace("/", "_")
            save_path = os.path.join(results_dir, f"heatmap_{safe_label}.png")

        plot_correlation_heatmap(
            corr_df,
            title=f"Correlation Heatmap ({label})",
            save_path=save_path,
            show=show,
        )

    # --- extract correlations ---
    corr_stats = extract_pairwise_corrs(corr_df)

    # --- summary stats ---
    summary_stats = compute_summary_stats(g)

    return {**corr_stats, **summary_stats}


def build_table_1(
        df: pd.DataFrame,
        *,
        results_dir: str = "results",
        save: bool = True,
        plot: bool = True,
        show_heatmaps: bool = False,
        make_logs_if_missing: bool = True,
):
    """
    Replicates Table 1 structure:
    Includes 'All' + each category.

    Also optionally writes:
    - results/table_1.csv
    - results/heatmap_All.png
    - results/heatmap_<category>.png
    """

    # --- ensure logs exist (optional) ---
    if make_logs_if_missing:
        df = ensure_log_columns(df, overwrite=False)

    # --- ensure output folder ---
    if save:
        results_dir = ensure_dir(results_dir)
    else:
        results_dir = None

    results = {}

    # =========================
    # --- ALL DATA FIRST ---
    # =========================
    print("\nProcessing: All")
    results["All"] = compute_block(
        df,
        label="All",
        results_dir=results_dir,
        plot=plot,
        show=show_heatmaps,
    )

    # =========================
    # --- CATEGORY GROUPS ---
    # =========================
    for category, g in df.groupby("category"):
        print(f"\nProcessing category: {category}")
        results[category] = compute_block(
            g,
            label=category,
            results_dir=results_dir,
            plot=plot,
            show=show_heatmaps,
        )

    # =========================
    # --- BUILD FINAL TABLE ---
    # =========================
    table = pd.DataFrame(results)

    row_order = [
        "LnSpread-LnDepth",
        "LnSpread-LnVolm",
        "LnDepth-LnVolm",
        "Equal-weighted Spread",
        "Equal-weighted Depth",
        "Equal-weighted Volume",
        "Number of Observations",
        "Number of Securities",
    ]
    table = table.loc[row_order]

    # nice formatting
    table = table.round(3)
    for r in ["Number of Observations", "Number of Securities"]:
        if r in table.index:
            table.loc[r] = table.loc[r].astype(float).astype("Int64")

    # =========================
    # --- SAVE TABLE ---
    # =========================
    if save and results_dir is not None:
        csv_path = os.path.join(results_dir, "table_1.csv")
        table.to_csv(csv_path)
        print(f"\nSaved table to: {csv_path}")
        if plot:
            print(f"Saved heatmaps to: {results_dir}/heatmap_*.png")

    return table


if __name__ == '__main__':
    # parquet files directory
    files_directory = ".\\parquet_output"

    # db parent directory with all .db files
    db_iter_path = ".\\db_motherload"

    # market variable
    market = "Polymarket"

    # results saving directory
    results_dir = "results"

    # build panel data
    df = panel_building(
        db_iter_path=db_iter_path,
        files_directory=files_directory,
        platform=market,
    )

    # add price bins
    df = add_price_bins(df)

    # compute table I
    build_table_1(
        df=df,
        results_dir=results_dir,
        save=True,
        plot=True,
        show_heatmaps=False
    )

    # compute table II
    table_2 = build_table_2(
        df=df,
        results_dir=results_dir,
    )

    # saving figure 1
    plot_figure_1(table=table_2)

    # compute table III liquidity measures - spread, volume, depth
    spread_data = build_table_3(
        df=df,
        results_dir=results_dir,
    )
    depth_data = build_table_3_depth(
        df=df
    )
    volume_data = build_table_3_volume(
        df=df
    )

    # plot figure II
    plot_figure_2(
        table_spread=spread_data,
        table_depth=depth_data,
        table_volume=volume_data
    )

    print("done")
