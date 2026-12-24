"""
Run with:
    streamlit run src/dashboard/Index_Builder.py
"""
import io
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import altair as alt
import pandas as pd

import config
import data_store
import storage
import index_engine
import optimizer
import analytics
import factor_exposure

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Optional local package that fetches market data. The dashboard works without it.
try:
    import src.data_fetcher.panel as data_connector
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith("src.data_fetcher"):
        raise
    data_connector = None


def clear_data_caches() -> None:
    """Clear every dashboard cache backed by processed data files."""
    index_engine._load_returns_month_cached.cache_clear()
    index_engine.load_official_index_series.cache_clear()
    storage.load_esg_scores.cache_clear()


@st.dialog("Clear all stored data?")
def confirm_clear_data() -> None:
    folders = data_store.stored_indexes()
    if not folders:
        st.write("There is no stored data to remove.")
        return
    st.write("This permanently deletes the data stored in this project for:")
    st.markdown("\n".join(
        f"- {config.AVAILABLE_INDEXES.get(folder.name, folder.name)}" for folder in folders
    ))
    st.caption(f"Folder: {config.PROCESSED_DIR}. Nothing outside it is touched.")
    st.write(
        "The demo index can be restored at any time. Any other data has to be added again "
        "from its source."
    )
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete stored data", type="primary", width="stretch"):
        try:
            removed = data_store.clear_stored_data()
        except (data_store.UnsafeDataPathError, OSError) as exc:
            st.error(f"Stored data was not fully cleared: {exc}")
            return
        finally:
            clear_data_caches()
            st.session_state.pop("results", None)
        names = ", ".join(config.AVAILABLE_INDEXES.get(name, name) for name in removed)
        st.session_state["_notice"] = ("success", f"Stored data removed: {names}.")
        st.rerun()


def restore_demo() -> None:
    with st.spinner("Creating the demo index…"):
        data_store.restore_demo_data()
    clear_data_caches()
    st.session_state.pop("results", None)
    st.session_state["_notice"] = ("success", "Demo index restored.")
    st.session_state["_select_index"] = config.DEMO_INDEX
    st.rerun()


st.set_page_config(page_title="Custom Indexing", page_icon="📈", layout="wide")

heading, demo_action, clear_action = st.columns([6, 1.3, 1.3], vertical_alignment="center")
heading.title("📈 Custom Indexing")
if clear_action.button("🗑️ Clear stored data", width="stretch"):
    confirm_clear_data()
if not (config.PROCESSED_DIR / config.DEMO_INDEX).exists():
    if demo_action.button("Restore demo", width="stretch"):
        restore_demo()
st.caption("Select an index, apply exclusions, choose a redistribution method, and analyze the result.")
notice = st.session_state.pop("_notice", None)
if notice:
    notice_status, notice_message = notice
    (st.success if notice_status == "success" else st.warning)(notice_message)
if "_select_index" in st.session_state:
    # A widget's value can only be set before the widget is created.
    st.session_state["index_key"] = st.session_state.pop("_select_index")

default_excluded = []
default_excl_sectors = []
default_excl_industries = []
default_method = list(config.WEIGHTING_METHODS)[0]

# ---------------------------------------------------------------------------
# The four input boxes
# ---------------------------------------------------------------------------
box1, box2, box3, box4 = st.columns(4)

with box1:
    st.subheader("1. Index")
    # Without a connector, offer only the indexes that have files.
    index_options = [
        key for key in config.AVAILABLE_INDEXES
        if data_connector is not None or config.MEMBERS_DIR[key].exists()
    ] or [config.DEMO_INDEX]
    if st.session_state.get("index_key") not in index_options:
        st.session_state.pop("index_key", None)
    index_key = st.selectbox(
        "Choose an index",
        options=index_options,
        format_func=lambda k: config.AVAILABLE_INDEXES[k],
        key="index_key",
    )
    if index_key == config.DEMO_INDEX:
        st.caption("**Simulated data.** The companies and numbers are made up, not real market data.")
    latest_membership = index_engine.latest_membership_snapshot(index_key)
    if latest_membership is None:
        st.caption("⚠️ No stored data for this index.")

with box2:
    st.subheader("2. Exclusions")
    ticker_universe = storage.get_ticker_universe(index_key)
    ticker_company_names = storage.get_ticker_company_names(index_key)
    if ticker_universe:
        excluded_stocks = st.multiselect(
            "Individual stocks",
            options=ticker_universe,
            default=[t for t in default_excluded if t in ticker_universe],
            format_func=lambda ticker: (
                f"{ticker} - {ticker_company_names[ticker]}"
                if ticker in ticker_company_names
                else ticker
            ),
        )
    else:
        st.caption("No stored members for this index. Type tickers instead.")
        manual = st.text_area("Comma-separated tickers to exclude", value=", ".join(default_excluded))
        excluded_stocks = [t.strip().upper() for t in manual.split(",") if t.strip()]

    with st.expander("Exclude by sector / industry / upload a list"):
        sector_options = storage.get_sector_list(index_key)
        excluded_sectors = st.multiselect(
            "Exclude whole GICS sectors",
            options=sector_options,
            default=[s for s in default_excl_sectors if s in sector_options],
        )
        industry_options = storage.get_industry_group_list(index_key)
        excluded_industry_groups = st.multiselect(
            "Exclude whole Industry Groups",
            options=industry_options,
            default=[g for g in default_excl_industries if g in industry_options],
        )
        uploaded = st.file_uploader("Or upload a CSV of tickers to exclude", type="csv")
        uploaded_tickers = storage.parse_uploaded_ticker_csv(uploaded) if uploaded else []
        if uploaded_tickers:
            st.caption(f"{len(uploaded_tickers)} tickers loaded from {uploaded.name}")

        esg_available = storage.load_esg_scores(index_key) is not None
        esg_tickers = []
        if esg_available:
            use_esg = st.checkbox("Exclude by ESG disclosure score")
            if use_esg:
                esg_min = st.slider(
                    "Minimum ESG Disclosure Score (excludes below this, and anything with no score on file)",
                    min_value=0, max_value=100, value=30,
                )
                esg_tickers = storage.tickers_below_esg_threshold(index_key, esg_min)
                st.caption(f"{len(esg_tickers)} tickers excluded by this ESG filter")

    excluded_stocks = sorted(set(excluded_stocks) | set(uploaded_tickers) | set(esg_tickers))

with box3:
    st.subheader("3. Weighting method")
    method_options = list(config.WEIGHTING_METHODS)
    has_factor_data = False
    if latest_membership is not None:
        available_factor_cols = [
            c for c in optimizer.FACTOR_COLUMNS if c in latest_membership.columns
        ]
        if available_factor_cols:
            numeric_factors = latest_membership[available_factor_cols].apply(
                pd.to_numeric, errors="coerce"
            )
            has_factor_data = bool(numeric_factors.notna().all(axis=1).any())
    if not has_factor_data:
        method_options.remove("risk_factor")

    method_key = st.selectbox(
        "Choose a weighting method",
        options=method_options,
        format_func=lambda k: config.WEIGHTING_METHODS[k],
        index=method_options.index(default_method)
        if default_method in method_options
        else 0,
    )
    if not has_factor_data and latest_membership is not None:
        st.caption("Method 5 becomes available when complete factor scores are present.")
    lambda_sector, lambda_industry, lambda_factor = (
        optimizer.DEFAULT_LAMBDA_SECTOR, optimizer.DEFAULT_LAMBDA_INDUSTRY, optimizer.DEFAULT_LAMBDA_FACTOR
    )
    if method_key == "risk_factor":
        with st.expander("Optimizer weights (λ) — how much each term counts", expanded=False):
            weight_defaults = {
                "Sector": optimizer.DEFAULT_LAMBDA_SECTOR,
                "Industry": optimizer.DEFAULT_LAMBDA_INDUSTRY,
                "Factor": optimizer.DEFAULT_LAMBDA_FACTOR,
            }
            calculated_weight = st.selectbox(
                "Weight to calculate automatically",
                options=list(weight_defaults), index=2,
            )
            st.caption(
                "Move either editable slider. The selected automatic slider "
                "is recalculated as 1 minus the other two weights."
            )

            editable_weights = [
                name for name in weight_defaults if name != calculated_weight
            ]
            slider_keys = {
                name: f"optimizer_weight_{name.lower()}" for name in weight_defaults
            }

            # Normalize saved widget values before creating the sliders. The
            # second editable slider cannot exceed the budget left by the first.
            first_name, second_name = editable_weights
            first_value = min(
                max(float(st.session_state.get(
                    slider_keys[first_name], weight_defaults[first_name]
                )), 0.0),
                1.0,
            )
            second_max = round(1.0 - first_value, 10)
            second_value = min(
                max(float(st.session_state.get(
                    slider_keys[second_name], weight_defaults[second_name]
                )), 0.0),
                second_max,
            )
            automatic_value = round(1.0 - first_value - second_value, 10)

            st.session_state[slider_keys[first_name]] = first_value
            st.session_state[slider_keys[second_name]] = second_value
            st.session_state[slider_keys[calculated_weight]] = automatic_value

            weights = {}
            for name in weight_defaults:
                is_automatic = name == calculated_weight
                max_value = (
                    1.0
                    if name == first_name or is_automatic
                    else second_max
                )
                weights[name] = st.slider(
                    f"{name} match weight"
                    + (" (automatically calculated)" if is_automatic else ""),
                    min_value=0.0,
                    max_value=max_value,
                    step=0.05,
                    key=slider_keys[name],
                    disabled=is_automatic,
                )

            st.caption("The three optimizer weights always add up to 1.00.")
            lambda_sector, lambda_industry, lambda_factor = (
                weights["Sector"], weights["Industry"], weights["Factor"]
            )

with box4:
    st.subheader("4. Date range")
    stored_dates = index_engine.available_dates(index_key)
    if stored_dates:
        default_end = stored_dates[1]
        default_start = max(stored_dates[0], default_end - timedelta(days=365))
        st.caption(f"Stored data: {stored_dates[0]} to {stored_dates[1]}")
    else:
        default_end = date.today()
        default_start = default_end - timedelta(days=365)
    date_range = st.date_input(
        "Backtest period",
        value=(default_start, default_end),
        max_value=date.today(),
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        # Streamlit returns a single date while the user is mid-pick;
        # fall back to the last known-good range until they finish.
        start_date, end_date = default_start, default_end

st.divider()

if latest_membership is None:
    st.info(
        "No data is stored for this index. Press Restore demo at the top to bring back the "
        "simulated demo, or add your own files as described in docs/data_format.md."
    )

if data_connector is not None:
    data_connector.render(clear_data_caches)


def _run_calculation():
    with st.spinner("Crunching the numbers..." if method_key != "risk_factor" else "Solving the optimizer..."):
        try:
            return index_engine.build_index_series(
                index_key=index_key,
                start=start_date,
                end=end_date,
                excluded_tickers=excluded_stocks,
                method=method_key,
                excluded_sectors=excluded_sectors,
                excluded_industry_groups=excluded_industry_groups,
                lambda_sector=lambda_sector,
                lambda_industry=lambda_industry,
                lambda_factor=lambda_factor,
            )
        except optimizer.OptimizerError as e:
            st.error(f"Optimizer couldn't solve this configuration: {e}")
            return None


# ---------------------------------------------------------------------------
# Results — Tab 1 Historical Performance / Tab 2 Risk & Performance /
# Tab 3 Sector & Industry / Tab 4 Factor Exposure
# ---------------------------------------------------------------------------
def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="data")
    return buf.getvalue()


def _level_chart(results: pd.DataFrame):
    chart_df = (
        results[["custom_index", "benchmark_index"]]
        .rename(columns={"custom_index": "Custom index", "benchmark_index": "Benchmark"})
        .reset_index()
        .melt("date", var_name="series", value_name="level")
    )
    chart = (
        alt.Chart(chart_df)
        .mark_line()
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("level:Q", title="Index level", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "series:N", title=None,
                scale=alt.Scale(domain=["Custom index", "Benchmark"], range=["#1f77b4", "#ff7f0e"]),
            ),
        )
    )
    st.altair_chart(chart, width="stretch")


def _tab_performance(result: index_engine.IndexResult):
    results = result.series
    latest = results.iloc[-1]
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Custom index", f"{latest['custom_index']:.2f}", f"{latest['custom_index'] - 100:.2f}%")
    col_b.metric("Benchmark (unmodified)", f"{latest['benchmark_index']:.2f}", f"{latest['benchmark_index'] - 100:.2f}%")
    col_c.metric("Constituents (last day)", int(latest["n_constituents"]))

    _level_chart(results)

    port_r, bench_r = results["custom_return"], results["benchmark_return"]
    stats = pd.DataFrame(
        {
            "Custom Portfolio": [
                analytics.annualized_return(port_r),
                analytics.annualized_vol(port_r),
                analytics.sharpe_ratio(port_r),
            ],
            "Benchmark": [
                analytics.annualized_return(bench_r),
                analytics.annualized_vol(bench_r),
                analytics.sharpe_ratio(bench_r),
            ],
        },
        index=["Annualized Return", "Annualized Volatility", "Sharpe Ratio (rf=0)"],
    )
    st.dataframe(
        stats.style
        .format("{:.2%}", subset=pd.IndexSlice[["Annualized Return", "Annualized Volatility"], :])
        .format("{:.2f}", subset=pd.IndexSlice[["Sharpe Ratio (rf=0)"], :])
    )

    with st.expander("Daily detail"):
        st.dataframe(results)
    st.download_button(
        "⬇️ Download daily series as CSV",
        data=results.to_csv().encode("utf-8"),
        file_name=f"{index_key}_exclusion_index_{start_date}_{end_date}.csv",
        mime="text/csv",
    )


def _tab_risk(result: index_engine.IndexResult):
    results = result.series
    port_r, bench_r = results["custom_return"], results["benchmark_return"]

    summary = analytics.summary_table(port_r, bench_r, results["custom_index"])
    fmt_pct = ["Alpha (annualized)", "Tracking Error (annualized)", "Max Drawdown"]
    fmt_ratio = ["Beta (vs. benchmark)", "Information Ratio", "Up-Capture", "Down-Capture"]
    display = summary.copy()
    # Pandas 3 rejects assigning formatted strings into a float column.
    # The display copy intentionally holds mixed presentation values, while
    # `summary` remains numeric for any subsequent calculations.
    display["Value"] = display["Value"].astype(object)
    display.loc[fmt_pct, "Value"] = display.loc[fmt_pct, "Value"].map(lambda v: f"{v:.2%}" if pd.notna(v) else "—")
    display.loc[fmt_ratio, "Value"] = display.loc[fmt_ratio, "Value"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
    st.dataframe(display, width="stretch")

    dd_worst, dd_series = analytics.max_drawdown(results["custom_index"])
    if not dd_series.empty:
        st.caption(f"Max drawdown: {dd_worst:.2%}")
        dd_df = dd_series.reset_index()
        dd_df.columns = ["date", "drawdown"]
        dd_chart = (
            alt.Chart(dd_df)
            .mark_area(opacity=0.5, color="#d62728")
            .encode(x=alt.X("date:T", title=None), y=alt.Y("drawdown:Q", title="Drawdown", axis=alt.Axis(format="%")))
            .properties(
                title="Rolling 12 month drawdown of optimized portfolio relative to Benchmark"
            )
        )
        st.altair_chart(dd_chart, width="stretch")


def _bar_compare(df: pd.DataFrame, title: str):
    if df.empty:
        st.caption("No data available.")
        return
    idx_name = df.index.name or "index"
    chart_df = df.reset_index().melt(idx_name, value_vars=["Original %", "Optimized %"],
                                      var_name="series", value_name="weight")
    chart_df = chart_df.rename(columns={idx_name: "group"})
    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("group:N", title=None, sort="-y"),
            y=alt.Y("weight:Q", title="Weight (%)"),
            color=alt.Color("series:N", title=None),
            xOffset="series:N",
        )
        .properties(title=title)
    )
    st.altair_chart(chart, width="stretch")
    st.dataframe(df, width="stretch")


def _tab_sector_industry(result: index_engine.IndexResult):
    sector_df = index_engine.group_weight_comparison(result.last_day_membership, result.last_day_weights, "GICS Sector")
    sector_df.index.name = "GICS Sector"
    industry_df = index_engine.group_weight_comparison(result.last_day_membership, result.last_day_weights, "Industry Group")
    industry_df.index.name = "Industry Group"

    st.markdown("**GICS Sector weights — original index vs. optimized portfolio**")
    _bar_compare(sector_df, "Sector weights")
    st.markdown("**Industry Group weights — original index vs. optimized portfolio**")
    _bar_compare(industry_df, "Industry Group weights")


def _tab_factors(result: index_engine.IndexResult):
    st.caption(
        "Factor scores come from the latest membership snapshot. Exposures are "
        "weighted averages for the optimized portfolio and original index."
    )
    bench_w = index_engine.benchmark_weights(result.last_day_membership)
    factor_exposures = factor_exposure.compute_factor_exposures(
        result.last_day_membership, result.last_day_weights, bench_w
    )

    st.markdown("**Factor exposure**")
    if factor_exposures.empty or factor_exposures["Portfolio"].isna().all():
        st.info("No factor scores are available for this snapshot.")
        return

    chart_df = factor_exposures.reset_index().melt(
        "Factor", value_vars=["Portfolio", "Original Index"],
        var_name="series", value_name="exposure",
    )
    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X(
                "Factor:N", title=None, sort=factor_exposure.FACTOR_COLUMNS
            ),
            y=alt.Y("exposure:Q", title="Weighted-average factor score"),
            color=alt.Color("series:N", title=None),
            xOffset="series:N",
        )
        .properties(title="Factor exposure")
    )
    st.altair_chart(chart, width="stretch")
    st.dataframe(factor_exposures.style.format("{:.3f}"), width="stretch")


def _tab_components(result: index_engine.IndexResult):
    if result.last_day_membership.empty:
        st.caption("No components to show.")
        return

    membership_columns = [
        "ticker", "ISIN", "Full Company Name", "GICS Sector",
        "Industry Group", "Price", "Index Weight (%)",
    ]
    df = result.last_day_membership[
        [c for c in membership_columns if c in result.last_day_membership.columns]
    ].dropna(subset=["ISIN"]).drop_duplicates("ISIN").copy()
    new_weights = result.last_day_weights.set_index("ISIN")["weight"]
    df["New Weight (%)"] = df["ISIN"].map(new_weights).fillna(0.0) * 100
    df["Original Weight (%)"] = pd.to_numeric(
        df["Index Weight (%)"], errors="coerce"
    ).fillna(0.0)
    df["Delta (pp)"] = df["New Weight (%)"] - df["Original Weight (%)"]

    exclusion_mask = df["ticker"].isin(excluded_stocks)
    if excluded_sectors:
        exclusion_mask |= df["GICS Sector"].isin(excluded_sectors)
    if excluded_industry_groups:
        exclusion_mask |= df["Industry Group"].isin(excluded_industry_groups)
    df["Status"] = exclusion_mask.map({True: "Excluded", False: "Included"})

    df = df.rename(columns={
        "ticker": "Ticker", "Full Company Name": "Company", "GICS Sector": "Sector",
        "Industry Group": "Industry Group", "Price": "Price",
    })
    display_cols = ["Ticker", "Company", "Status", "Sector", "Industry Group", "Price",
                     "Original Weight (%)", "New Weight (%)", "Delta (pp)"]
    if df["Price"].isna().all():
        display_cols.remove("Price")
    df = df[display_cols].sort_values(
        ["New Weight (%)", "Original Weight (%)"], ascending=False
    )

    st.dataframe(df, width="stretch", hide_index=True)

    col_csv, col_xlsx = st.columns(2)
    with col_csv:
        st.download_button(
            "⬇️ Download as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"{index_key}_components_{result.last_day}.csv",
            mime="text/csv",
        )
    with col_xlsx:
        st.download_button(
            "⬇️ Download as Excel",
            data=_to_excel_bytes(df),
            file_name=f"{index_key}_components_{result.last_day}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def _show_results(result):
    if result is None:
        return
    results = result.series
    if results.empty:
        st.warning(
            "No data found for that index/date range. Check that "
            f"data/processed/{index_key}/members/ and .../returns/ have files "
            "covering these dates."
        )
        return

    if result.biased_months:
        st.warning(
            f"{result.biased_months} month(s) in this period have incomplete returns or "
            "members, so the result may be biased. Add the missing data before relying on this "
            "backtest (see docs/data_format.md)."
        )

    st.subheader(f"Optimized portfolio components — as of {result.last_day}")
    _tab_components(result)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Historical Performance", "⚠️ Risk & Performance", "🏭 Sector & Industry", "🎯 Factor Exposure"]
    )
    with tab1:
        _tab_performance(result)
    with tab2:
        _tab_risk(result)
    with tab3:
        _tab_sector_industry(result)
    with tab4:
        _tab_factors(result)


# ---------------------------------------------------------------------------
# Run the calculation or download the current configuration.
# ---------------------------------------------------------------------------
config_payload = storage.build_payload(
    username="local_user",
    index_key=index_key,
    excluded_stocks=excluded_stocks,
    weighting_method_key=method_key,
    start_date=start_date,
    end_date=end_date,
    excluded_sectors=excluded_sectors,
    excluded_industry_groups=excluded_industry_groups,
)
col_dl, col_calc = st.columns(2)
with col_dl:
    st.download_button(
        "⬇️ Download configuration as JSON",
        data=json.dumps(config_payload, indent=2),
        file_name="custom_index_config.json",
        mime="application/json",
    )
with col_calc:
    if st.button("📊 Calculate", type="primary", disabled=latest_membership is None):
        st.session_state["results"] = _run_calculation()

if "results" in st.session_state:
    st.subheader("Results")
    _show_results(st.session_state["results"])
