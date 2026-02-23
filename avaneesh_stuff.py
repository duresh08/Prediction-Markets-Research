
''' avaneesh
Note to suresh & john when they see this:

After replicating the long shot paper we have several extensions we want to make. With the goal of looking at user level behaviour in the bias.

1. How does the long shot bias change as % time through a market changes.
    We expect it to decrease as a market nears completion as more info is revealed but does it actually?
    To answer this we must:
        a) Time Normalization: Calculate time_to_expiry_pct (0.0 to 1.0) for every trade by comparing the trade timestamp to the market's total lifespan.
        b) We can then plot bias against % time to see if it in fact erodes as a market nears completion with a smoothed spline (or maybe rolling avg) through the scatter

2. Who is driving the bias? Is it small retail traders or is it big whales?
    This is the important one Ali would like - we look at how behaviour changes according to the trader characteristics.
    To answer this we must:
        a) On a growing window level, categorise whales. Implement a "Shadow Ledger" that chronologically updates the net
            position of every unique wallet (both maker and taker) after every trade. After every trade, For every trade, calculate the absolute position size
            of all active participants and stratify them into deciles. Top deciles are whales with big position sizes in that window.
        b) Now for every window we know BOTH the time normalized bias for that window and we need to calculate the bias of every decile in the window.
            We can now add to the plot from 1b) -> but this time showing how each decile's bias changes over % time -> we have controlled for the time factor
            as we know what the market avg bias at, say 10% of the way through a market, should look like.
            Hopefully we see whales (decile 1) have way lower bias or way higher bias.
            Notable findings we want to fish for: !!!!!!
                    - If whales are "informed," their positions should correlate strongly with the final resolution (low bias) even when taken early in the market.
                    - If they are merely "arbitrageurs," their predictive power will only spike in the late stages of the market.
                            (bias drops drastically as % time progresses as information is revealed)

3. How does commenting impact this?
    Both presence of a comment and how strong it is. We have classified whales on a growing window basis. But now we further subdivide them
    a) On a growing window basis we look at our deciles of position size and further split each user by commenter or not in that window. We now know, as % time progresses,
        what users are whales and which are VOCAL (commenters) -> we can further assign metrics to HOW vocal a person is by the strength of their sentiment in the comment
        (but this isnt strictly required for this to work).
    b) We can study 2 things here.
        One: We repeat the tests in 2b) but instead of looking at whales we only compare vocal vs not vocal traders.
         We see if vocal traders are more biased than nonvocal ones and how it changes as % time progresses.
         Maybe vocal traders have greater bias but the non vocal ones are more informed and sit quietly on their info and have lower bias.
        Two: We put it all together we look at vocal whales, vs non vocal whales. Which has more bias
            -> the exact comparisons we do here will be based on digging more into whatever we find in 2b)


I didn't want to fuck up dhruvs code so I will try to make some functions we will need for this below and you can adjust and use as required.
'''


def prepare_market_data(trades_df, comments_df):
    """
    1a) Normalizes time and aligns social data.

    Expected Trades DF Format:
        - timestamp (datetime64[ns, UTC]): Trade execution time.
        - ticker (str): Unique ticker identifier.
        - adj_price (float): Price in range [0, 1].
        - adj_side (str): 'BUY' or 'SELL'.
        - maker_address (str): Proxy wallet of maker.
        - taker_address (str): Proxy wallet of taker.
        - outcome_num (int): 0 or 1 (the final resolution).

    Expected Comments DF Format:
        - user_id (str): Proxy wallet of the commenter.
        - timestamp (datetime64[ns, UTC]): Comment post time.

    Returns:
        - trades_df: With added 'time_pct' column.
        - comment_map: Dict mapping wallet -> sorted list of comment timestamps.
    """
    mkt_start = trades_df['timestamp'].min()
    mkt_end = trades_df['timestamp'].max()

    # Calculate % progress through market life
    trades_df['time_pct'] = (trades_df['timestamp'] - mkt_start) / (mkt_end - mkt_start)

    # Group comments by user for rapid lookup during simulation
    comment_map = comments_df.groupby('user_id')['timestamp'].apply(lambda x: sorted(list(x))).to_dict()

    return trades_df, comment_map


def run_dynamic_ledger_simulation(trades_df, comment_map):
    """
    2a & 3a) Simulates a growing window to track positions, deciles, and vocal status.

    Expected Trades DF: See prepare_market_data output.

    Returns Simulation DF Format:
        - time_pct (float): Progress through market [0, 1].
        - taker_decile (int): 1-10 (10 = Whale) based on absolute position size at trade time.
        - is_vocal (bool): True if taker has commented at any point before this trade.
        - taker_ret (float): Ex-post return of the trade (Outcome - Price if Buy, else Price - Outcome).
        - adj_price (float): The price at which the trade occurred.
        - is_longshot (bool): True if price was < 0.25 (standard longshot threshold).
    """
    trades_df = trades_df.sort_values('timestamp')

    # ledger = {address: {'pos': float, 'vocal': bool}}
    ledger = {}
    results = []

    for idx, row in trades_df.iterrows():
        ts = row['timestamp']
        taker = row['taker_address']
        maker = row['maker_address']
        size = row['size']
        change = size if row['adj_side'] == 'BUY' else -size

        # Update Taker & Maker State
        for addr, sign in [(taker, 1), (maker, -1)]:
            if addr not in ledger:
                ledger[addr] = {'pos': 0, 'vocal': False}

            # 2a) Update Position
            ledger[addr]['pos'] += (change * sign)

            # 3a) Update Vocal Status (One-way switch: once vocal, always vocal)
            if not ledger[addr]['vocal'] and addr in comment_map:
                if any(c_ts <= ts for c_ts in comment_map[addr]):
                    ledger[addr]['vocal'] = True

        # 2a) Calculate Deciles of Absolute Position Size
        current_abs_sizes = pd.Series({addr: abs(vals['pos']) for addr, vals in ledger.items()})

        if len(current_abs_sizes) >= 10:
            # pd.qcut assigns 0-9; we add 1 for 1-10 scale (10 = Whale)
            decile_ranks = pd.qcut(current_abs_sizes, 10, labels=False, duplicates='drop')
            taker_decile = decile_ranks.get(taker, 0) + 1
        else:
            taker_decile = 1

        # Calculate Taker's ex-post return
        ret = (row['outcome_num'] - row['adj_price']) if row['adj_side'] == 'BUY' else (
                row['adj_price'] - row['outcome_num'])

        results.append({
            'time_pct': row['time_pct'],
            'taker_decile': taker_decile,
            'is_vocal': ledger[taker]['vocal'],
            'taker_ret': ret,
            'adj_price': row['adj_price'],
            'is_longshot': row['adj_price'] < 0.25
        })

    return pd.DataFrame(results)


def plot_behavioral_bias(sim_df, group_col='taker_decile'):
    """
    1b, 2b, 3b) Plots bias erosion against % time.

    Expected Simulation DF Format:
        - time_pct (float)
        - taker_ret (float)
        - is_longshot (bool)
        - taker_decile (int)
        - is_vocal (bool)

    Args:
        group_col: 'taker_decile', 'is_vocal', or 'vocal_whale'
    """
    # Filter for Longshots to isolate the bias
    data = sim_df[sim_df['is_longshot']].copy()

    # Handle composite grouping for 3b Part Two (Vocal Whales vs Quiet Whales)
    if group_col == 'vocal_whale':
        data['group'] = 'Retail/Other'
        data.loc[(data['taker_decile'] >= 9) & (data['is_vocal']), 'group'] = 'Vocal Whale'
        data.loc[(data['taker_decile'] >= 9) & (~data['is_vocal']), 'group'] = 'Quiet Whale'
    else:
        data['group'] = data[group_col]

    plt.figure(figsize=(12, 6))

    # Seaborn lineplot with confidence interval = smoothed spline equivalent
    sns.lineplot(data=data, x='time_pct', y='taker_ret', hue='group')

    plt.axhline(0, color='red', linestyle='--', label='Efficiency (Bias = 0)')
    plt.title(f"Bias Erosion vs % Time (Grouped by {group_col})")
    plt.xlabel("% Time through Market")
    plt.ylabel("Ex-post Return (Taker)")
    plt.legend()
    plt.show()
