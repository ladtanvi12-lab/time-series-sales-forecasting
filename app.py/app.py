
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Retail Sales Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #14243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.block-container {
    padding-top: 2rem;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #14243A;
}

.sub-title {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 25px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E5EAF2;
    box-shadow: 0 3px 12px rgba(20,36,58,0.05);
}

.metric-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #14243A;
    font-size: 25px;
    font-weight: 800;
    margin-top: 7px;
}

.section-title {
    color: #14243A;
    font-size: 22px;
    font-weight: 750;
    margin-top: 20px;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HEADER
# =========================================================

st.markdown(
    '<div class="main-title">📊 Retail Sales Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Sales Analytics | Business Insights | Future Demand Forecasting'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# =========================================================
# 4. DATA LOADING
# =========================================================

@st.cache_data
def load_data(uploaded_file):

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

    else:
        filenames = [
            "final_walmart_sales.csv",
            "cleaned_walmart_sales.csv"
        ]

        df = None

        for filename in filenames:
            try:
                df = pd.read_csv(filename)
                break
            except FileNotFoundError:
                continue

        if df is None:
            raise FileNotFoundError(
                "Dataset not found. Upload your CSV file."
            )

    required_columns = [
        "Store",
        "Dept",
        "Date",
        "Weekly_Sales"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["Weekly_Sales"] = pd.to_numeric(
        df["Weekly_Sales"],
        errors="coerce"
    )

    df["Store"] = pd.to_numeric(
        df["Store"],
        errors="coerce"
    )

    df["Dept"] = pd.to_numeric(
        df["Dept"],
        errors="coerce"
    )

    df = df.dropna(
        subset=required_columns
    )

    df = df.drop_duplicates(
        subset=["Store", "Dept", "Date"]
    )

    return df


# =========================================================
# 5. REUSABLE FUNCTIONS
# =========================================================

def metric_card(label, value, icon):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                {icon} {label}
            </div>
            <div class="metric-value">
                {value}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def chart_layout(fig, height=400):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(
            l=20,
            r=20,
            t=55,
            b=20
        ),
        font=dict(
            family="Arial",
            color="#14243A"
        ),
        hovermode="x unified"
    )

    return fig


# =========================================================
# 6. FEATURE ENGINEERING
# =========================================================

def make_training_features(sales):

    rows = []

    for i in range(12, len(sales)):

        history = sales.iloc[:i]

        date = sales.index[i]

        rows.append({

            "Date": date,

            "Lag_1": history.iloc[-1],
            "Lag_2": history.iloc[-2],
            "Lag_3": history.iloc[-3],
            "Lag_4": history.iloc[-4],
            "Lag_8": history.iloc[-8],
            "Lag_12": history.iloc[-12],

            "Rolling_4": history.tail(4).mean(),
            "Rolling_8": history.tail(8).mean(),
            "Rolling_12": history.tail(12).mean(),

            "Month": date.month,
            "Quarter": date.quarter,
            "Year": date.year,
            "Week": int(date.isocalendar().week),

            "Sales": sales.iloc[i]

        })

    return pd.DataFrame(rows)


def make_future_features(history, date):

    return pd.DataFrame([{

        "Lag_1": history.iloc[-1],
        "Lag_2": history.iloc[-2],
        "Lag_3": history.iloc[-3],
        "Lag_4": history.iloc[-4],
        "Lag_8": history.iloc[-8],
        "Lag_12": history.iloc[-12],

        "Rolling_4": history.tail(4).mean(),
        "Rolling_8": history.tail(8).mean(),
        "Rolling_12": history.tail(12).mean(),

        "Month": date.month,
        "Quarter": date.quarter,
        "Year": date.year,
        "Week": int(date.isocalendar().week)

    }])


# =========================================================
# 7. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("# 📊 RETAIL INSIGHTS")

st.sidebar.markdown("### Dashboard Navigation")

uploaded_file = st.sidebar.file_uploader(
    "Upload Sales Dataset",
    type=["csv"]
)

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Sales Analysis",
        "Forecasting",
        "Data Explorer"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Forecast Settings")

forecast_period = st.sidebar.slider(
    "Future Forecast (Weeks)",
    min_value=1,
    max_value=12,
    value=4
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Retail Sales Intelligence Dashboard"
)


# =========================================================
# 8. LOAD DATA
# =========================================================

try:

    df = load_data(uploaded_file)

except Exception as e:

    st.error(f"Data loading error: {e}")

    st.info(
        "Place cleaned_walmart_sales.csv in the same "
        "folder as app.py or upload your CSV file."
    )

    st.stop()


if df.empty:

    st.error("No valid records found in the dataset.")

    st.stop()


# =========================================================
# 9. STORE AND DEPARTMENT FILTERS
# =========================================================

st.sidebar.markdown("### Store Filters")

stores = sorted(
    df["Store"].unique()
)

selected_store = st.sidebar.selectbox(
    "Select Store",
    stores
)

store_data = df[
    df["Store"] == selected_store
]

departments = sorted(
    store_data["Dept"].unique()
)

selected_dept = st.sidebar.selectbox(
    "Select Department",
    departments
)

data = store_data[
    store_data["Dept"] == selected_dept
].copy()

data = data.sort_values("Date")


# =========================================================
# 10. PREPARE SALES SERIES
# =========================================================

series = (
    data.groupby("Date")["Weekly_Sales"]
    .sum()
    .sort_index()
)

if len(series) < 20:

    st.error(
        "Not enough historical records for analysis. "
        "Please select another department."
    )

    st.stop()


total_sales = series.sum()

average_sales = series.mean()

maximum_sales = series.max()

minimum_sales = series.min()


# =========================================================
# 11. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">'
        'Business Overview'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Sales performance for Store {selected_store}, "
        f"Department {selected_dept}."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        metric_card(
            "Total Sales",
            f"${total_sales:,.0f}",
            "💰"
        )

    with c2:

        metric_card(
            "Average Weekly Sales",
            f"${average_sales:,.0f}",
            "📈"
        )

    with c3:

        metric_card(
            "Highest Sales",
            f"${maximum_sales:,.0f}",
            "🏆"
        )

    with c4:

        metric_card(
            "Total Records",
            f"{len(series):,}",
            "📋"
        )

    st.markdown(
        '<div class="section-title">'
        'Historical Sales Performance'
        '</div>',
        unsafe_allow_html=True
    )

    history_fig = px.area(
        x=series.index,
        y=series.values,
        labels={
            "x": "Date",
            "y": "Weekly Sales"
        }
    )

    history_fig.update_traces(
        line=dict(
            color="#2563EB",
            width=3
        ),
        fillcolor="rgba(37,99,235,0.12)"
    )

    st.plotly_chart(
        chart_layout(history_fig),
        use_container_width=True
    )

    # Monthly sales

    monthly = (
        data.set_index("Date")["Weekly_Sales"]
        .resample("ME")
        .sum()
        .reset_index()
    )

    col1, col2 = st.columns(2)

    with col1:

        monthly_fig = px.bar(
            monthly,
            x="Date",
            y="Weekly_Sales",
            title="Monthly Sales",
            color="Weekly_Sales",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(
            chart_layout(monthly_fig, 350),
            use_container_width=True
        )

    with col2:

        yearly = (
            data.assign(
                Year=data["Date"].dt.year
            )
            .groupby("Year")["Weekly_Sales"]
            .sum()
            .reset_index()
        )

        yearly_fig = px.bar(
            yearly,
            x="Year",
            y="Weekly_Sales",
            title="Yearly Sales",
            color="Weekly_Sales",
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            chart_layout(yearly_fig, 350),
            use_container_width=True
        )


# =========================================================
# 12. SALES ANALYSIS PAGE
# =========================================================

elif page == "Sales Analysis":

    st.markdown(
        '<div class="section-title">'
        'Sales Analytics'
        '</div>',
        unsafe_allow_html=True
    )

    analysis = data.copy()

    analysis["Year"] = analysis["Date"].dt.year

    analysis["Month"] = analysis["Date"].dt.month

    years = sorted(
        analysis["Year"].unique()
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_year = st.selectbox(
            "Select Year",
            years
        )

    with col2:

        selected_month = st.selectbox(
            "Select Month",
            ["All"] + list(range(1, 13))
        )

    filtered = analysis[
        analysis["Year"] == selected_year
    ]

    if selected_month != "All":

        filtered = filtered[
            filtered["Month"] == selected_month
        ]

    if filtered.empty:

        st.warning(
            "No sales records available for this selection."
        )

    else:

        c1, c2 = st.columns(2)

        c1.metric(
            "Filtered Sales",
            f"${filtered['Weekly_Sales'].sum():,.2f}"
        )

        c2.metric(
            "Average Weekly Sales",
            f"${filtered['Weekly_Sales'].mean():,.2f}"
        )

        trend_data = (
            filtered.groupby("Date")["Weekly_Sales"]
            .sum()
            .reset_index()
        )

        trend_fig = px.line(
            trend_data,
            x="Date",
            y="Weekly_Sales",
            markers=True,
            title="Sales Trend"
        )

        st.plotly_chart(
            chart_layout(trend_fig),
            use_container_width=True
        )

        # Holiday analysis

        if "IsHoliday" in filtered.columns:

            holiday_data = filtered.copy()

            holiday_data["Period"] = (
                holiday_data["IsHoliday"]
                .astype(str)
                .str.lower()
                .map({
                    "true": "Holiday",
                    "false": "Non-Holiday",
                    "1": "Holiday",
                    "0": "Non-Holiday"
                })
            )

            holiday_data = holiday_data.dropna(
                subset=["Period"]
            )

            if not holiday_data.empty:

                holiday_sales = (
                    holiday_data.groupby("Period")["Weekly_Sales"]
                    .mean()
                    .reset_index()
                )

                holiday_fig = px.bar(
                    holiday_sales,
                    x="Period",
                    y="Weekly_Sales",
                    color="Period",
                    title="Holiday vs Non-Holiday Sales"
                )

                st.plotly_chart(
                    chart_layout(holiday_fig, 350),
                    use_container_width=True
                )


# =========================================================
# 13. FORECASTING PAGE
# =========================================================

elif page == "Forecasting":

    st.markdown(
        '<div class="section-title">'
        '🔮 Future Sales Forecast'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analyze historical sales patterns and estimate "
        "future weekly sales."
    )

    st.info(
        f"Selected Store: {selected_store} | "
        f"Department: {selected_dept} | "
        f"Forecast: {forecast_period} weeks"
    )

    if st.button(
        "🚀 Generate Future Forecast",
        use_container_width=True
    ):

        with st.spinner(
            "Analyzing sales history and generating forecast..."
        ):

            training = make_training_features(series)

            if len(training) < 8:

                st.error(
                    "Not enough observations for forecasting."
                )

                st.stop()

            feature_cols = [
                "Lag_1",
                "Lag_2",
                "Lag_3",
                "Lag_4",
                "Lag_8",
                "Lag_12",
                "Rolling_4",
                "Rolling_8",
                "Rolling_12",
                "Month",
                "Quarter",
                "Year",
                "Week"
            ]

            X = training[feature_cols]

            y = training["Sales"]

            # Chronological test split

            split = max(
                1,
                int(len(training) * 0.80)
            )

            X_train = X.iloc[:split]

            X_test = X.iloc[split:]

            y_train = y.iloc[:split]

            y_test = y.iloc[split:]

            if len(X_test) == 0:

                st.error(
                    "Not enough testing observations."
                )

                st.stop()

            # Train using historical records

            engine = RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )

            engine.fit(
                X_train,
                y_train
            )

            predictions = engine.predict(
                X_test
            )

            # Calculate performance

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions
                )
            )

            nonzero = y_test != 0

            if nonzero.any():

                mape = np.mean(
                    np.abs(
                        (
                            y_test[nonzero]
                            - predictions[nonzero]
                        )
                        / y_test[nonzero]
                    )
                ) * 100

            else:

                mape = np.nan

            # Final training

            final_engine = RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )

            final_engine.fit(
                X,
                y
            )

            # Generate future predictions

            history = series.copy()

            future_results = []

            for _ in range(forecast_period):

                next_date = (
                    history.index[-1]
                    + pd.Timedelta(days=7)
                )

                next_features = make_future_features(
                    history,
                    next_date
                )

                future_value = float(
                    final_engine.predict(
                        next_features
                    )[0]
                )

                future_value = max(
                    0,
                    future_value
                )

                future_results.append({

                    "Date": next_date,

                    "Predicted_Sales": future_value

                })

                history.loc[next_date] = future_value

            forecast_df = pd.DataFrame(
                future_results
            )

            comparison_df = pd.DataFrame({

                "Date": y_test.index,

                "Actual Sales": y_test.values,

                "Predicted Sales": predictions

            })

            st.session_state["forecast_df"] = forecast_df

            st.session_state["comparison_df"] = comparison_df

            st.session_state["forecast_metrics"] = {
                "MAE": mae,
                "RMSE": rmse,
                "MAPE": mape
            }

    # Display results after generation

    if "forecast_df" in st.session_state:

        forecast_df = st.session_state["forecast_df"]

        comparison_df = st.session_state["comparison_df"]

        metrics = st.session_state["forecast_metrics"]

        st.success(
            "Future sales forecast generated successfully!"
        )

        st.markdown("### 📊 Forecast Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAE",
            f"${metrics['MAE']:,.2f}"
        )

        c2.metric(
            "RMSE",
            f"${metrics['RMSE']:,.2f}"
        )

        c3.metric(
            "MAPE",
            (
                f"{metrics['MAPE']:.2f}%"
                if np.isfinite(metrics["MAPE"])
                else "N/A"
            )
        )

        st.caption(
            "Performance is measured on a chronological holdout "
            "period. Lower error values indicate better accuracy."
        )

        st.markdown("### 💰 Future Sales Insights")

        f1, f2 = st.columns(2)

        f1.metric(
            "Total Expected Sales",
            f"${forecast_df['Predicted_Sales'].sum():,.2f}"
        )

        f2.metric(
            "Average Expected Sales",
            f"${forecast_df['Predicted_Sales'].mean():,.2f}"
        )

        # Historical and future chart

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name="Historical Sales",
                line=dict(
                    color="#2563EB",
                    width=3
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["Predicted_Sales"],
                mode="lines+markers",
                name="Future Sales",
                line=dict(
                    color="#F59E0B",
                    width=3,
                    dash="dash"
                )
            )
        )

        fig.update_layout(
            title="Historical vs Future Sales",
            xaxis_title="Date",
            yaxis_title="Weekly Sales"
        )

        st.plotly_chart(
            chart_layout(fig, 450),
            use_container_width=True
        )

        # Actual vs predicted chart

        st.markdown("### 📉 Actual vs Predicted Sales")

        comparison_fig = go.Figure()

        comparison_fig.add_trace(
            go.Scatter(
                x=comparison_df["Date"],
                y=comparison_df["Actual Sales"],
                mode="lines+markers",
                name="Actual Sales"
            )
        )

        comparison_fig.add_trace(
            go.Scatter(
                x=comparison_df["Date"],
                y=comparison_df["Predicted Sales"],
                mode="lines+markers",
                name="Predicted Sales"
            )
        )

        comparison_fig.update_layout(
            title="Historical Prediction Comparison",
            xaxis_title="Date",
            yaxis_title="Weekly Sales"
        )

        st.plotly_chart(
            chart_layout(comparison_fig),
            use_container_width=True
        )

        # Forecast table

        st.markdown("### 📋 Forecast Report")

        st.dataframe(
            forecast_df.style.format({
                "Predicted_Sales": "${:,.2f}"
            }),
            use_container_width=True
        )

        # Download report

        csv = forecast_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Forecast CSV",
            data=csv,
            file_name="retail_sales_forecast.csv",
            mime="text/csv",
            use_container_width=True
        )


# =========================================================
# 14. DATA EXPLORER PAGE
# =========================================================

elif page == "Data Explorer":

    st.markdown(
        '<div class="section-title">'
        '🗂️ Dataset Explorer'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore and download historical sales records."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Rows",
        f"{len(data):,}"
    )

    c2.metric(
        "Total Columns",
        len(data.columns)
    )

    c3.metric(
        "Missing Values",
        f"{data.isnull().sum().sum():,}"
    )

    st.markdown("### Sales Records")

    st.dataframe(
        data,
        use_container_width=True,
        height=450
    )

    csv = data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Selected Data",
        data=csv,
        file_name="selected_retail_data.csv",
        mime="text/csv",
        use_container_width=True
    )

    with st.expander("Dataset Statistics"):

        st.write(
            data.describe(include="all")
        )

        st.write(
            "Dataset Columns:",
            data.columns.tolist()
        )


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; padding:15px;">

     

    </div>
    """,
    unsafe_allow_html=True
)
