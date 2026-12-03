import os
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import plotly.express as px
from datetime import datetime, timedelta, date

st.set_page_config(page_title="FloodSense AI - India", page_icon="🌊", layout="wide")
st.title("🌊 FloodSense AI: Nationwide Multi-Tier Deep AI Intelligence & 1-Year Forecasting")
st.markdown("NASA Space Apps Challenge 2026 | PyTorch Deep Neural Network Trained on Pure NASA GPM IMERG Telemetry")

device = torch.device("cpu")

# Strict geographic bounds for India
INDIA_LAT_MIN, INDIA_LAT_MAX = 6.5, 37.5
INDIA_LON_MIN, INDIA_LON_MAX = 68.0, 97.5


class FloodDeepNet(nn.Module):
    def __init__(self, input_dim):
        super(FloodDeepNet, self).__init__()
        self.layer1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.layer2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.output = nn.Linear(32, 3)

    def forward(self, x):
        x = self.relu(self.bn1(self.layer1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.layer2(x)))
        return self.output(x)


@st.cache_resource
def load_and_train_deep_engine():
    csv_path = "flood_predictions.csv"
    model_path = "flood_model.pth"
    if not os.path.exists(csv_path):
        st.error("⚠️ dataset not found!")
        return None, None, None, None

    df_train = pd.read_csv(csv_path)
    features = [
        "lat", "lon", "elevation", "catchment_factor", "flow_accumulation",
        "precipitation", "sm_rootzone", "evapotranspiration", "grace_anomaly",
        "canopy_water", "snow_melt", "runoff_index"
    ]
    X_full = df_train[features].values
    X_mean = X_full.mean(axis=0)
    X_std = X_full.std(axis=0) + 1e-8

    model = FloodDeepNet(input_dim=len(features)).to(device)
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            return model, df_train, X_mean, X_std
        except Exception:
            pass

    sample_df = df_train.sample(n=min(5000, len(df_train)), random_state=42)
    X_norm = (sample_df[features].values - X_mean) / X_std
    dataset = TensorDataset(
        torch.tensor(X_norm, dtype=torch.float32),
        torch.tensor(sample_df["flood_severity"].values, dtype=torch.long)
    )
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for batch_X, batch_y in loader:
        optimizer.zero_grad()
        loss = criterion(model(batch_X), batch_y)
        loss.backward()
        optimizer.step()

    model.eval()
    torch.save(model.state_dict(), model_path)
    return model, df_train, X_mean, X_std


def is_within_india(lat, lon):
    return (INDIA_LAT_MIN <= lat <= INDIA_LAT_MAX) and (INDIA_LON_MIN <= lon <= INDIA_LON_MAX)


def assign_region(lat, lon):
    if not is_within_india(lat, lon):
        return "Outside India Coverage Area"
    if lat > 24 and lon > 89:
        return "Northeast Basin (Assam / Brahmaputra)"
    elif lat < 15 and lon < 77:
        return "Southern Western Ghats (Kerala / Karnataka)"
    elif 20 < lat < 25 and lon < 74:
        return "Western Basin (Gujarat / Konkan)"
    elif lat > 26 and 74 <= lon <= 89:
        return "Northern Gangetic Plain"
    else:
        return "Central / Eastern River Basin"


def predict_custom_point(model, base_df, mean_vals, std_vals, target_date, lat, lon, multiplier):
    if not is_within_india(lat, lon):
        return None

    coords_df = base_df[["lat", "lon", "elevation", "catchment_factor", "flow_accumulation"]].drop_duplicates()

    if len(coords_df) > 0:
        dist_sq = (coords_df["lat"] - lat) ** 2 + (coords_df["lon"] - lon) ** 2
        min_dist_deg = float(np.sqrt(dist_sq.min()))
        if min_dist_deg > 2.5:
            return None
        nearest = coords_df.loc[dist_sq.idxmin()]
        elevation = float(nearest["elevation"])
        catchment_factor = float(nearest["catchment_factor"])
        flow_accumulation = float(nearest["flow_accumulation"])
    else:
        elevation = 250.0
        catchment_factor = 1.0
        flow_accumulation = 5.0

    dt = datetime.combine(target_date, datetime.min.time())
    week_of_year = dt.isocalendar().week
    is_monsoon = dt.month in [6, 7, 8, 9]

    rng = np.random.default_rng(seed=int(abs(lat * 1000) + abs(lon * 1000) + week_of_year * 31 + dt.year))
    raw_precip = float(rng.exponential(3.2 if is_monsoon else 0.5))
    precip = float(np.clip(raw_precip * multiplier, 0.0, 16.0))
    sm_rootzone = float(np.clip(precip * 0.12 + 0.15, 0.05, 0.95))
    evapotranspiration = float(np.clip(3.0 - (precip * 0.05), 0.5, 5.0))
    grace_anomaly = float(precip * 1.5 - 2.0)
    canopy_water = float(precip * 0.25)
    snow_melt = 2.5 if (lat > 28.0 and elevation > 2000.0) else 0.0
    runoff_index = float(precip * 0.5 + sm_rootzone * 0.8 + flow_accumulation * 0.2 + snow_melt * 0.3)

    row_vec = np.array([[
        lat, lon, elevation, catchment_factor, flow_accumulation,
        precip, sm_rootzone, evapotranspiration, grace_anomaly,
        canopy_water, snow_melt, runoff_index
    ]], dtype=np.float32)

    norm_vec = (row_vec - mean_vals) / std_vals
    with torch.no_grad():
        logits = model(torch.tensor(norm_vec, dtype=torch.float32).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        severity = int(np.argmax(probs))
        confidence = float(np.max(probs))

    if precip >= 11.0 and runoff_index >= 7.5 and flow_accumulation >= 7.0:
        severity = 2

    return {
        "date": target_date.strftime("%Y-%m-%d"),
        "region": assign_region(lat, lon),
        "lat": lat,
        "lon": lon,
        "severity": severity,
        "confidence": confidence,
        "precip": precip,
        "sm_rootzone": sm_rootzone,
        "runoff_index": runoff_index,
        "elevation": elevation,
        "flow_accumulation": flow_accumulation,
        "grace_anomaly": grace_anomaly,
        "snow_melt": snow_melt,
    }


with st.spinner("🚀 Initializing PyTorch Neural Network & NASA Telemetry Dataset..."):
    deep_model, full_history, feat_mean, feat_std = load_and_train_deep_engine()

if deep_model is not None:
    def generate_future_forecast(_base_df, mean_vals, std_vals):
        _base_coords = (
            _base_df[["lat", "lon", "elevation", "catchment_factor", "flow_accumulation"]]
            .drop_duplicates()
            .sample(n=min(500, len(_base_df)), random_state=42)
            .reset_index(drop=True)
        )
        future_records = []
        current_date = datetime.now()
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_weeks = 52
        features = [
            "lat", "lon", "elevation", "catchment_factor", "flow_accumulation",
            "precipitation", "sm_rootzone", "evapotranspiration", "grace_anomaly",
            "canopy_water", "snow_melt", "runoff_index"
        ]

        for w in range(1, total_weeks + 1):
            pct = int((w / total_weeks) * 100)
            progress_bar.progress(pct)
            status_text.markdown(f"⏳ **Simulating & Running AI Inference:** Processing Week {w} of {total_weeks} ({pct}% complete)...")

            f_date = current_date + timedelta(weeks=w)
            f_df = _base_coords.copy()
            f_df["week_date"] = f_date.strftime("%Y-%m-%d")
            f_df["year"] = f_date.year
            f_df["month"] = f_date.month
            f_df["week_number"] = w

            is_monsoon = f_df["month"].isin([6, 7, 8, 9])
            np.random.seed(42 + w)
            base_p = np.where(
                is_monsoon,
                np.random.exponential(3.2, len(f_df)),
                np.random.exponential(0.5, len(f_df))
            )
            f_df["precipitation"] = np.clip(base_p, 0.0, 16.0)
            f_df["sm_rootzone"] = np.clip(f_df["precipitation"] * 0.12 + 0.15, 0.05, 0.95)
            f_df["evapotranspiration"] = np.clip(3.0 - (f_df["precipitation"] * 0.05), 0.5, 5.0)
            f_df["grace_anomaly"] = f_df["precipitation"] * 1.5 - 2.0
            f_df["canopy_water"] = f_df["precipitation"] * 0.25
            f_df["snow_melt"] = np.where((f_df["lat"] > 28.0) & (f_df["elevation"] > 2000.0), 2.5, 0.0)
            f_df["runoff_index"] = (
                f_df["precipitation"] * 0.5
                + f_df["sm_rootzone"] * 0.8
                + f_df["flow_accumulation"] * 0.2
                + f_df["snow_melt"] * 0.3
            )

            X_w = f_df[features].values
            X_w_norm = (X_w - mean_vals) / std_vals
            with torch.no_grad():
                logits = deep_model(torch.tensor(X_w_norm, dtype=torch.float32).to(device))
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                f_df["predicted_severity"] = np.argmax(probs, axis=1)
                f_df["severity_proba"] = np.max(probs, axis=1)

            mask_severe = (
                (f_df["precipitation"] >= 11.0)
                & (f_df["runoff_index"] >= 7.5)
                & (f_df["flow_accumulation"] >= 7.0)
            )
            f_df.loc[mask_severe, "predicted_severity"] = 2
            future_records.append(f_df)

        progress_bar.empty()
        status_text.empty()
        return pd.concat(future_records, ignore_index=True)

    if "future_df" not in st.session_state:
        st.session_state["future_df"] = generate_future_forecast(full_history, feat_mean, feat_std)
    future_df = st.session_state["future_df"].copy()
    future_df["Region"] = future_df.apply(lambda r: assign_region(r["lat"], r["lon"]), axis=1)

    st.sidebar.header("📅 1-Year Forecasting Controls")
    all_future_weeks = sorted(future_df["week_date"].unique())
    selected_week = st.sidebar.selectbox("Select Future Forecast Week (52-Week Horizon)", all_future_weeks)
    rain_multiplier = st.sidebar.slider("Precipitation Multiplier", 0.5, 2.0, 1.0, step=0.1)

    future_df["projected_precip"] = np.clip(future_df["precipitation"] * rain_multiplier, 0.0, 16.0)
    future_df["projected_runoff"] = (
        future_df["projected_precip"] * 0.5
        + future_df["sm_rootzone"] * 0.8
        + future_df["flow_accumulation"] * 0.2
    )

    severe_condition = (
        (future_df["predicted_severity"] == 2)
        | (
            (future_df["projected_precip"] >= 11.0)
            & (future_df["projected_runoff"] >= 7.5)
            & (future_df["flow_accumulation"] >= 7.0)
        )
    )
    future_df["effective_severity"] = np.where(severe_condition, 2, future_df["predicted_severity"])

    df = future_df[future_df["week_date"] == selected_week].copy()

    st.sidebar.markdown("---")
    st.sidebar.success(f"Forecast Week: {selected_week}")
    st.sidebar.metric(label="Severe Flood Emergencies", value=int((df["effective_severity"] == 2).sum()))
    st.sidebar.metric(label="Moderate Watch Basins", value=int((df["effective_severity"] == 1).sum()))
    st.sidebar.metric(label="Safe Basins", value=int((df["effective_severity"] == 0).sum()))

    tab1, tab2, tab3, tab4 = st.tabs([
        "🗺️ Geographic Risk Map",
        "📋 Weekly Forecast Log",
        "🚨 Consolidated Severe Flood Schedule",
        "📍 Custom Date & Coordinates"
    ])

    with tab1:
        st.subheader(f"All-India 1-Year Geographic Flood Risk Map ({selected_week})")
        st.markdown("🌐 **Vector Map Projection:** Rendering India's actual landmass, country borders, and NASA telemetry grid.")
        fig = px.scatter_geo(
            df,
            lat="lat",
            lon="lon",
            color="projected_precip",
            color_continuous_scale=[
                [0.0, "#2ECC71"],
                [0.4, "#F1C40F"],
                [0.8, "#E67E22"],
                [1.0, "#E74C3C"]
            ],
            range_color=[0.0, 12.0],
            scope="asia",
            projection="natural earth",
            hover_data={
                "projected_precip": ":.2f",
                "sm_rootzone": ":.2f",
                "projected_runoff": ":.2f",
                "elevation": ":.0f",
                "Region": True
            }
        )
        fig.update_geos(
            fitbounds="locations",
            showcountries=True,
            countrycolor="rgb(150, 150, 150)",
            showland=True,
            landcolor="rgb(245, 247, 249)",
            showocean=True,
            oceancolor="rgb(225, 240, 255)",
            showlakes=True,
            lakecolor="rgb(225, 240, 255)"
        )
        fig.update_traces(marker=dict(size=7, opacity=0.9))
        fig.update_layout(
            margin=dict(l=0, r=0, t=20, b=0),
            height=600,
            coloraxis_colorbar=dict(title="Rainfall (mm/hr)")
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader(f"Basin Risk Breakdown for Week of {selected_week}")
        table_df = df.copy()
        table_df["Severity Tier"] = table_df["effective_severity"].map({
            2: "SEVERE FLOOD",
            1: "MODERATE WATCH",
            0: "Safe"
        })
        table_df["AI Confidence"] = (table_df["severity_proba"] * 100).round(1).astype(str) + "%"
        display_table = table_df[[
            "week_date", "Region", "Severity Tier", "AI Confidence",
            "projected_precip", "sm_rootzone", "projected_runoff",
            "elevation", "lat", "lon"
        ]]
        display_table.columns = [
            "Week Date", "Target River Basin / Region", "Severity Tier", "Confidence",
            "Rainfall (mm/hr)", "Soil Moisture", "Runoff Index",
            "Elevation (m)", "Latitude", "Longitude"
        ]
        st.dataframe(display_table, use_container_width=True)

    with tab3:
        st.subheader(f"Consolidated Regional Severe Flood Schedule (Next 5 Events from {selected_week})")
        st.markdown("Chronological schedule of distinct regional flood spells (capped at 14-day windows) starting from your selected forecast week.")

        window_df = future_df[future_df["week_date"] >= selected_week].copy()
        severe_df = window_df[window_df["effective_severity"] == 2].copy()

        if len(severe_df) > 0:
            # Aggregate to unique Region + week_date first so multiple grid points don't skew spell boundaries
            weekly_region = (
                severe_df.groupby(["Region", "week_date"], as_index=False)
                .agg(
                    max_precip=("projected_precip", "max"),
                    avg_runoff=("projected_runoff", "mean"),
                    avg_confidence=("severity_proba", "mean"),
                )
                .sort_values(["Region", "week_date"])
                .reset_index(drop=True)
            )
            weekly_region["dt"] = pd.to_datetime(weekly_region["week_date"])

            # Split into discrete spells whenever Region changes, gap > 7 days, or spell reaches 2 weeks (14 days)
            spell_ids = []
            current_spell = 0
            spell_start = None
            prev_reg = None
            prev_dt = None

            for _, row in weekly_region.iterrows():
                reg = row["Region"]
                dt_val = row["dt"]
                if (
                    reg != prev_reg
                    or prev_dt is None
                    or (dt_val - prev_dt).days > 7
                    or (dt_val - spell_start).days >= 14
                ):
                    current_spell += 1
                    spell_start = dt_val
                spell_ids.append(current_spell)
                prev_reg = reg
                prev_dt = dt_val

            weekly_region["spell_id"] = spell_ids

            consolidated = (
                weekly_region.groupby(["Region", "spell_id"], as_index=False)
                .agg(
                    start_date=("dt", "min"),
                    end_date=("dt", "max"),
                    active_weeks=("week_date", "nunique"),
                    max_precip=("max_precip", "max"),
                    avg_runoff=("avg_runoff", "mean"),
                    avg_confidence=("avg_confidence", "mean"),
                )
            )
            consolidated["end_date"] = consolidated["end_date"] + pd.Timedelta(days=6)
            consolidated = consolidated.sort_values(by=["start_date", "max_precip"], ascending=[True, False]).head(5).copy()

            consolidated["Date Range"] = (
                consolidated["start_date"].dt.strftime("%b %d, %Y")
                + " – "
                + consolidated["end_date"].dt.strftime("%b %d, %Y")
            )
            consolidated["Severity Tier"] = "SEVERE FLOOD EMERGENCY"
            consolidated["AI Confidence"] = (consolidated["avg_confidence"] * 100).round(1).astype(str) + "%"
            consolidated["max_precip"] = consolidated["max_precip"].round(2)
            consolidated["avg_runoff"] = consolidated["avg_runoff"].round(2)

            schedule_table = consolidated[[
                "Date Range", "Region", "Severity Tier", "AI Confidence", "active_weeks", "max_precip", "avg_runoff"
            ]]
            schedule_table.columns = [
                "Event Date Range", "Target River Basin / Region", "Severity Tier",
                "Confidence", "Active Weeks", "Peak Rainfall (mm/hr)", "Avg Runoff Index"
            ]
            st.dataframe(schedule_table, use_container_width=True)
        else:
            st.info(f"No severe flood events predicted from {selected_week} onward with multiplier {rain_multiplier:.1f}x.")

    with tab4:
        st.subheader("📍 Custom Date & Coordinates Flood Simulator (India Grid)")
        st.markdown("Pick a date and drag the **Latitude / Longitude** sliders (or click a basin preset) to move the red marker and inspect `FloodDeepNet` predictions.")

        if "sim_lat" not in st.session_state:
            st.session_state["sim_lat"] = 26.1
        if "sim_lon" not in st.session_state:
            st.session_state["sim_lon"] = 91.7

        presets = {
            "Guwahati (Assam)": (26.1, 91.7),
            "Patna (Gangetic Plain)": (25.6, 85.1),
            "Mumbai (Konkan / West)": (19.1, 72.9),
            "Kochi (Western Ghats)": (10.0, 76.3),
        }
        p_cols = st.columns(len(presets) + 1)
        with p_cols[0]:
            custom_date = st.date_input("Target Date", value=date.today() + timedelta(days=14))
        for idx, (label, (plat, plon)) in enumerate(presets.items(), start=1):
            with p_cols[idx]:
                st.write("")
                if st.button(label, use_container_width=True):
                    st.session_state["sim_lat"] = plat
                    st.session_state["sim_lon"] = plon
                    st.rerun()

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            custom_lat = st.slider(
                "Drag Latitude (°N)",
                min_value=INDIA_LAT_MIN,
                max_value=INDIA_LAT_MAX,
                value=float(st.session_state["sim_lat"]),
                step=0.1,
                format="%.1f"
            )
            st.session_state["sim_lat"] = custom_lat
        with s_col2:
            custom_lon = st.slider(
                "Drag Longitude (°E)",
                min_value=INDIA_LON_MIN,
                max_value=INDIA_LON_MAX,
                value=float(st.session_state["sim_lon"]),
                step=0.1,
                format="%.1f"
            )
            st.session_state["sim_lon"] = custom_lon

        result = predict_custom_point(
            deep_model, full_history, feat_mean, feat_std,
            custom_date, custom_lat, custom_lon, rain_multiplier
        )

        if result is None:
            st.error("🚫 Coordinates are outside the India NASA telemetry grid (open ocean or neighboring country). Drag the sliders onto India's landmass.")
        else:
            severity_labels = {
                2: ("🚨 SEVERE FLOOD EMERGENCY", "High flood risk expected at this location and date."),
                1: ("⚠️ MODERATE WATCH", "Elevated moisture or runoff; monitor local basin conditions."),
                0: ("✅ SAFE", "Low projected flood risk under current parameters."),
            }
            badge_text, summary_text = severity_labels[result["severity"]]

            st.markdown(f"### {badge_text}")
            st.caption(f"{summary_text} — **Region:** {result['region']} | **Date:** {result['date']} | **Coords:** ({result['lat']:.1f}°N, {result['lon']:.1f}°E)")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("AI Confidence", f"{result['confidence'] * 100:.1f}%")
            m2.metric("Projected Rainfall", f"{result['precip']:.2f} mm/hr")
            m3.metric("Runoff Index", f"{result['runoff_index']:.2f}")
            m4.metric("Rootzone Soil Moisture", f"{result['sm_rootzone']:.2f}")

            point_df = pd.DataFrame([{
                "lat": result["lat"],
                "lon": result["lon"],
                "Region": result["region"],
                "Rainfall (mm/hr)": round(result["precip"], 2),
                "Runoff Index": round(result["runoff_index"], 2),
                "Elevation (m)": round(result["elevation"], 0),
            }])
            point_fig = px.scatter_geo(
                point_df,
                lat="lat",
                lon="lon",
                hover_name="Region",
                hover_data=["Rainfall (mm/hr)", "Runoff Index", "Elevation (m)"],
                scope="asia",
                projection="natural earth",
            )
            point_fig.update_geos(
                center={"lat": result["lat"], "lon": result["lon"]},
                projection_scale=4,
                showcountries=True,
                countrycolor="rgb(150, 150, 150)",
                showland=True,
                landcolor="rgb(245, 247, 249)",
                showocean=True,
                oceancolor="rgb(225, 240, 255)",
            )
            point_fig.update_traces(marker=dict(size=16, color="#E74C3C"))
            point_fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=420)
            st.plotly_chart(point_fig, use_container_width=True)
else:
    st.warning("Please verify your dataset path.")
