# 14. GENERATE STREAMLIT DASHBOARD (factory_dashboard.py)
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------
st.set_page_config(page_title="Nassau Candy Optimizer", layout="wide")
st.title("🍬 Nassau Candy Distributor – Factory Reallocation & Shipping Optimizer")
st.markdown("### Reduce lead times, increase profit, and manage risk with AI‑driven recommendations")

# ------------------------------------------------------------
# Load all saved artifacts
# ------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('best_model.pkl')
        scaler = joblib.load('scaler.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        factory_dict = joblib.load('factory_dict.pkl')
        region_centroids = joblib.load('region_centroids.pkl')
        numeric_feats = joblib.load('numeric_feats.pkl')
        categorical_cols = joblib.load('categorical_cols.pkl')
        sim_df = pd.read_csv('simulation_results.csv')
        top_recos = pd.read_csv('top_recommendations.csv')
        return (model, scaler, label_encoders, factory_dict, region_centroids,
                numeric_feats, categorical_cols, sim_df, top_recos)
    except FileNotFoundError as e:
        st.error(f"Missing artifact: {e}\n\nPlease run the training notebook first to generate all .pkl and .csv files.")
        st.stop()

(model, scaler, label_encoders, factory_dict, region_centroids,
 numeric_feats, categorical_cols, sim_df, top_recos) = load_artifacts()

# ------------------------------------------------------------
# Sidebar: user inputs
# ------------------------------------------------------------
st.sidebar.header("🔧 Select a product and region")
products = sorted(sim_df['Product Name'].unique())
regions = sorted(sim_df['Region'].unique())

selected_product = st.sidebar.selectbox("Product", products)
selected_region = st.sidebar.selectbox("Region", regions)

# Filter simulation data for the chosen product & region
filtered = sim_df[(sim_df['Product Name'] == selected_product) &
                  (sim_df['Region'] == selected_region)].copy()

if filtered.empty:
    st.warning("No simulation data for this product‑region pair.")
    st.stop()

# Identify current factory for this product (from original data)
current_factory = filtered[filtered['is_current']]['Factory'].values
if len(current_factory) > 0:
    current_factory = current_factory[0]
else:
    current_factory = "Unknown"

# ------------------------------------------------------------
# Main area – two columns
# ------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader(f"📦 Product: {selected_product}")
    st.metric("Region", selected_region)
    st.metric("Current Factory", current_factory)

    # Best recommendation (max lead time reduction)
    best = filtered.loc[filtered['lead_time_reduction'].idxmax()]
    st.metric("Best Alternative Factory", best['Factory'])
    st.metric("Lead Time Reduction", f"{best['lead_time_reduction']:.1f} days",
              delta=f"{best['lead_time_reduction_pct']:.1f}%")
    st.metric("Profit Impact per Unit", f"${best['profit_impact']:.2f}")
    st.metric("Risk Score", f"{best['risk_score']:.2f} (lower = better)")

with col2:
    st.subheader("🏭 Lead Time Reduction by Factory")
    # Sort factories by reduction (positive only)
    plot_df = filtered[filtered['lead_time_reduction'] > 0].copy()
    if plot_df.empty:
        st.info("No alternative factory provides a lead time reduction for this product‑region.")
    else:
        fig = px.bar(plot_df, x='Factory', y='lead_time_reduction',
                     title='Lead time reduction (days)',
                     color='profit_impact', color_continuous_scale='RdYlGn',
                     text='lead_time_reduction')
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        # ✅ FIXED: replaced use_container_width with width='stretch'
        st.plotly_chart(fig, width='stretch')

# ------------------------------------------------------------
# Detailed comparison table
# ------------------------------------------------------------
st.subheader("🔍 Detailed Factory Comparison")
display_cols = ['Factory', 'lead_time_reduction', 'lead_time_reduction_pct',
                'profit_impact', 'risk_score', 'is_current']
if all(col in filtered.columns for col in display_cols):
    show_df = filtered[display_cols].copy()
    show_df['is_current'] = show_df['is_current'].map({True: '✅ Current', False: ''})
    show_df = show_df.sort_values('lead_time_reduction', ascending=False)
    st.dataframe(show_df.style.format({
        'lead_time_reduction': '{:.1f}',
        'lead_time_reduction_pct': '{:.1f}%',
        'profit_impact': '${:.2f}',
        'risk_score': '{:.2f}'
    }))
else:
    st.warning("Detailed comparison columns missing in simulation data.")

# ------------------------------------------------------------
# Global top recommendations (from pre‑computed CSV)
# ------------------------------------------------------------
st.subheader("🌟 Global Top Factory Reassignments")
if not top_recos.empty:
    st.dataframe(top_recos[['Product Name', 'Factory', 'lead_time_reduction',
                            'lead_time_reduction_pct', 'profit_impact', 'risk_score']]
                 .style.format({
                     'lead_time_reduction': '{:.1f}',
                     'lead_time_reduction_pct': '{:.1f}%',
                     'profit_impact': '${:.2f}',
                     'risk_score': '{:.2f}'
                 }))
    # Download button for global recommendations
    csv = top_recos.to_csv(index=False)
    st.download_button("📥 Download Global Recommendations (CSV)", csv,
                       file_name='nassau_global_recommendations.csv',
                       mime='text/csv')
else:
    st.info("No global recommendations available (top_recommendations.csv empty).")

# ------------------------------------------------------------
# KPIs from your notebook
# ------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("📊 System KPIs")
if not top_recos.empty:
    avg_reduction = top_recos['lead_time_reduction_pct'].mean()
    profit_std = top_recos['profit_impact'].std()
    st.sidebar.metric("Avg. Lead Time Reduction (top 5)", f"{avg_reduction:.1f}%")
    st.sidebar.metric("Profit Impact Stability", f"±${profit_std:.2f}")
else:
    st.sidebar.info("Run optimization to see KPIs.")

# Model performance note (your R² is negative – still show it)
st.sidebar.markdown("---")
st.sidebar.caption("📊 Recommendations are based on relative factory rankings.")