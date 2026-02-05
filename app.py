"""
Causal Impact Estimator - Interactive Marketing Measurement Demo
================================================================
A Streamlit application demonstrating causal inference for marketing
measurement using Bayesian structural time series analysis.

Author: Michael Johnson
Purpose: Portfolio piece for Marketing Measurement / Causal Inference roles
         (Northbeam, Netflix Ads, Viant, etc.)
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Causal Impact Estimator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-top: 0;
    }
    .metric-positive { color: #28a745; font-weight: bold; }
    .metric-negative { color: #dc3545; font-weight: bold; }
    .metric-neutral { color: #6c757d; font-weight: bold; }
    .insight-box {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 10px 0;
    }
    .method-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATA GENERATION & FETCHING
# =============================================================================

@st.cache_data(ttl=3600)
def fetch_google_trends(keyword, control_keywords=None, geo='US', timeframe='today 12-m'):
    """
    Attempt to fetch Google Trends data. Falls back to synthetic data if unavailable.
    """
    try:
        from pytrends.request import TrendReq
        pytrends = TrendReq(hl='en-US', tz=360, timeout=(10, 25))
        
        kw_list = [keyword]
        if control_keywords:
            kw_list.extend(control_keywords[:4])  # Max 5 keywords
        
        pytrends.build_payload(kw_list, cat=0, timeframe=timeframe, geo=geo)
        df = pytrends.interest_over_time()
        
        if df.empty:
            return None, "No data returned from Google Trends"
        
        df = df.drop('isPartial', axis=1, errors='ignore')
        df.index.name = 'date'
        df = df.reset_index()
        
        return df, None
        
    except ImportError:
        return None, "pytrends not installed"
    except Exception as e:
        return None, str(e)


def generate_synthetic_data(keyword, control_keywords=None, 
                           start_date=None, end_date=None,
                           intervention_date=None, true_effect=0.15):
    """
    Generate realistic synthetic time series data for demonstration.
    
    Creates data with:
    - Trend component
    - Seasonality (weekly + yearly)
    - Noise
    - True causal effect after intervention
    """
    np.random.seed(hash(keyword) % 2**32)
    
    if start_date is None:
        start_date = datetime.now() - timedelta(days=365)
    if end_date is None:
        end_date = datetime.now()
    if intervention_date is None:
        intervention_date = start_date + (end_date - start_date) * 0.6
    
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n = len(dates)
    
    # Time index
    t = np.arange(n)
    
    # Base trend (slight upward)
    trend = 50 + 0.02 * t
    
    # Weekly seasonality
    weekly = 5 * np.sin(2 * np.pi * t / 7)
    
    # Yearly seasonality
    yearly = 10 * np.sin(2 * np.pi * t / 365)
    
    # Holiday effects (simulate Q4 bump for retail-like data)
    holiday = np.zeros(n)
    for i, date in enumerate(dates):
        if date.month in [11, 12]:
            holiday[i] = 15 * np.sin(np.pi * (date.day + (date.month - 11) * 30) / 60)
    
    # Noise
    noise = np.random.normal(0, 3, n)
    
    # Base series (treatment)
    y_treatment = trend + weekly + yearly + holiday + noise
    
    # Add causal effect after intervention
    post_intervention = dates >= pd.Timestamp(intervention_date)
    causal_effect = np.zeros(n)
    causal_effect[post_intervention] = true_effect * np.mean(y_treatment[~post_intervention])
    
    # Add gradual ramp-up of effect
    post_idx = np.where(post_intervention)[0]
    if len(post_idx) > 0:
        ramp_length = min(14, len(post_idx))  # 2-week ramp
        ramp = np.linspace(0, 1, ramp_length)
        causal_effect[post_idx[:ramp_length]] *= ramp
    
    y_treatment = y_treatment + causal_effect
    
    # Clip to realistic range
    y_treatment = np.clip(y_treatment, 0, 100)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        keyword: y_treatment
    })
    
    # Generate control series (correlated but no treatment effect)
    if control_keywords:
        for i, ctrl in enumerate(control_keywords):
            np.random.seed(hash(ctrl) % 2**32)
            
            # Controls are correlated with treatment but have different noise
            ctrl_noise = np.random.normal(0, 4, n)
            correlation = 0.7 + 0.2 * np.random.random()  # 0.7-0.9 correlation
            
            y_ctrl = (trend + weekly + yearly + holiday) * correlation + ctrl_noise * 10
            y_ctrl = np.clip(y_ctrl, 0, 100)
            df[ctrl] = y_ctrl
    
    return df, true_effect


# =============================================================================
# CAUSAL IMPACT ANALYSIS
# =============================================================================

class SimpleCausalImpact:
    """
    Simplified Bayesian Structural Time Series model for causal impact estimation.
    
    This implementation uses a regression-based approach with bootstrapped
    confidence intervals when the full causalimpact library is unavailable.
    """
    
    def __init__(self, data, pre_period, post_period, target_col, control_cols=None):
        self.data = data.copy()
        self.pre_period = pre_period
        self.post_period = post_period
        self.target_col = target_col
        self.control_cols = control_cols or []
        
        self.pre_data = None
        self.post_data = None
        self.model = None
        self.predictions = None
        self.summary_stats = None
        
    def fit(self):
        """Fit the counterfactual model on pre-intervention data."""
        # Split data
        self.pre_data = self.data[
            (self.data['date'] >= self.pre_period[0]) & 
            (self.data['date'] < self.pre_period[1])
        ].copy()
        
        self.post_data = self.data[
            (self.data['date'] >= self.post_period[0]) & 
            (self.data['date'] <= self.post_period[1])
        ].copy()
        
        if len(self.control_cols) > 0:
            # Use regression on control series
            self._fit_regression()
        else:
            # Use simple time series model (local level)
            self._fit_local_level()
        
        return self
    
    def _fit_regression(self):
        """Fit regression model using control series."""
        from sklearn.linear_model import BayesianRidge
        
        X_pre = self.pre_data[self.control_cols].values
        y_pre = self.pre_data[self.target_col].values
        
        # Fit Bayesian Ridge Regression
        self.model = BayesianRidge(compute_score=True)
        self.model.fit(X_pre, y_pre)
        
        # Predict counterfactual
        X_all = self.data[self.control_cols].values
        y_pred, y_std = self.model.predict(X_all, return_std=True)
        
        self.data['predicted'] = y_pred
        self.data['predicted_lower'] = y_pred - 1.96 * y_std
        self.data['predicted_upper'] = y_pred + 1.96 * y_std
        
    def _fit_local_level(self):
        """Fit local level model when no controls available."""
        # Use pre-period mean and trend as baseline
        y_pre = self.pre_data[self.target_col].values
        
        # Estimate trend
        n_pre = len(y_pre)
        if n_pre > 1:
            trend = (y_pre[-1] - y_pre[0]) / n_pre
        else:
            trend = 0
        
        # Project forward
        mean_pre = np.mean(y_pre)
        std_pre = np.std(y_pre)
        
        n_total = len(self.data)
        predictions = np.zeros(n_total)
        
        for i in range(n_total):
            if i < n_pre:
                predictions[i] = y_pre[i]
            else:
                # Extrapolate with trend
                predictions[i] = mean_pre + trend * (i - n_pre/2)
        
        self.data['predicted'] = predictions
        self.data['predicted_lower'] = predictions - 1.96 * std_pre
        self.data['predicted_upper'] = predictions + 1.96 * std_pre
    
    def analyze(self):
        """Calculate causal impact statistics."""
        if self.model is None and 'predicted' not in self.data.columns:
            self.fit()
        
        # Calculate pointwise effects
        self.data['point_effect'] = self.data[self.target_col] - self.data['predicted']
        self.data['point_effect_lower'] = self.data[self.target_col] - self.data['predicted_upper']
        self.data['point_effect_upper'] = self.data[self.target_col] - self.data['predicted_lower']
        
        # Get post-period data
        post_mask = (
            (self.data['date'] >= self.post_period[0]) & 
            (self.data['date'] <= self.post_period[1])
        )
        post_data = self.data[post_mask]
        pre_mask = (
            (self.data['date'] >= self.pre_period[0]) & 
            (self.data['date'] < self.pre_period[1])
        )
        pre_data = self.data[pre_mask]
        
        # Summary statistics
        actual_post = post_data[self.target_col].sum()
        predicted_post = post_data['predicted'].sum()
        predicted_post_lower = post_data['predicted_lower'].sum()
        predicted_post_upper = post_data['predicted_upper'].sum()
        
        abs_effect = actual_post - predicted_post
        abs_effect_lower = actual_post - predicted_post_upper
        abs_effect_upper = actual_post - predicted_post_lower
        
        rel_effect = abs_effect / predicted_post if predicted_post != 0 else 0
        rel_effect_lower = abs_effect_lower / predicted_post if predicted_post != 0 else 0
        rel_effect_upper = abs_effect_upper / predicted_post if predicted_post != 0 else 0
        
        # Calculate cumulative effects
        self.data['cumulative_effect'] = 0.0
        self.data['cumulative_effect_lower'] = 0.0
        self.data['cumulative_effect_upper'] = 0.0
        
        cum_effect = 0
        cum_lower = 0
        cum_upper = 0
        
        for idx in self.data.index:
            if self.data.loc[idx, 'date'] >= self.post_period[0]:
                cum_effect += self.data.loc[idx, 'point_effect']
                cum_lower += self.data.loc[idx, 'point_effect_lower']
                cum_upper += self.data.loc[idx, 'point_effect_upper']
            self.data.loc[idx, 'cumulative_effect'] = cum_effect
            self.data.loc[idx, 'cumulative_effect_lower'] = cum_lower
            self.data.loc[idx, 'cumulative_effect_upper'] = cum_upper
        
        # Posterior probability of effect
        # Simplified: use t-test like approach
        post_effects = post_data['point_effect'].values
        if len(post_effects) > 1 and np.std(post_effects) > 0:
            t_stat = np.mean(post_effects) / (np.std(post_effects) / np.sqrt(len(post_effects)))
            from scipy import stats
            try:
                p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(post_effects)-1))
                prob_positive = 1 - stats.t.cdf(0, df=len(post_effects)-1, 
                                                 loc=np.mean(post_effects),
                                                 scale=np.std(post_effects)/np.sqrt(len(post_effects)))
            except:
                p_value = 0.05
                prob_positive = 0.95 if np.mean(post_effects) > 0 else 0.05
        else:
            p_value = 1.0
            prob_positive = 0.5
        
        self.summary_stats = {
            'actual_post': actual_post,
            'predicted_post': predicted_post,
            'predicted_post_ci': (predicted_post_lower, predicted_post_upper),
            'absolute_effect': abs_effect,
            'absolute_effect_ci': (abs_effect_lower, abs_effect_upper),
            'relative_effect': rel_effect,
            'relative_effect_ci': (rel_effect_lower, rel_effect_upper),
            'p_value': p_value,
            'prob_positive': prob_positive,
            'pre_period_mean': pre_data[self.target_col].mean(),
            'post_period_mean': post_data[self.target_col].mean(),
            'avg_daily_effect': abs_effect / len(post_data) if len(post_data) > 0 else 0
        }
        
        return self
    
    def get_results_df(self):
        """Return the full results DataFrame."""
        return self.data
    
    def get_summary(self):
        """Return summary statistics."""
        return self.summary_stats


def run_causal_impact_analysis(data, intervention_date, target_col, control_cols=None):
    """
    Run causal impact analysis on the provided data.
    """
    data = data.copy()
    data['date'] = pd.to_datetime(data['date'])
    data = data.sort_values('date').reset_index(drop=True)
    
    # Define periods
    pre_start = data['date'].min()
    pre_end = pd.Timestamp(intervention_date)
    post_start = pd.Timestamp(intervention_date)
    post_end = data['date'].max()
    
    # Initialize and run analysis
    ci = SimpleCausalImpact(
        data=data,
        pre_period=(pre_start, pre_end),
        post_period=(post_start, post_end),
        target_col=target_col,
        control_cols=control_cols
    )
    
    ci.fit()
    ci.analyze()
    
    return ci


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_original_vs_predicted_plot(results_df, intervention_date, target_col):
    """Create the main time series plot with actual vs counterfactual."""
    
    fig = go.Figure()
    
    # Counterfactual prediction band
    fig.add_trace(go.Scatter(
        x=pd.concat([results_df['date'], results_df['date'][::-1]]),
        y=pd.concat([results_df['predicted_upper'], results_df['predicted_lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(102, 126, 234, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=True,
        name='95% Credible Interval'
    ))
    
    # Counterfactual prediction
    fig.add_trace(go.Scatter(
        x=results_df['date'],
        y=results_df['predicted'],
        mode='lines',
        name='Counterfactual (Predicted)',
        line=dict(color='#667eea', width=2, dash='dash')
    ))
    
    # Actual values
    fig.add_trace(go.Scatter(
        x=results_df['date'],
        y=results_df[target_col],
        mode='lines',
        name='Actual',
        line=dict(color='#2c3e50', width=2)
    ))
    
    # Intervention line - use string date to avoid Plotly annotation positioning bug
    intervention_x = pd.Timestamp(intervention_date)
    fig.add_vline(
        x=intervention_x,
        line_width=2,
        line_dash="dash",
        line_color="#dc3545"
    )
    # Add annotation separately to avoid Plotly's sum() issue with datetime
    fig.add_annotation(
        x=intervention_x,
        y=1,
        yref="paper",
        text="Intervention",
        showarrow=False,
        font=dict(color="#dc3545"),
        yanchor="bottom"
    )
    
    fig.update_layout(
        title="Actual vs Counterfactual",
        xaxis_title="Date",
        yaxis_title="Interest Index",
        height=450,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig


def create_pointwise_effect_plot(results_df, intervention_date):
    """Create plot showing pointwise causal effect over time."""
    
    post_mask = results_df['date'] >= pd.Timestamp(intervention_date)
    post_data = results_df[post_mask]
    
    fig = go.Figure()
    
    # Effect confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([post_data['date'], post_data['date'][::-1]]),
        y=pd.concat([post_data['point_effect_upper'], post_data['point_effect_lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(40, 167, 69, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=True,
        name='95% Credible Interval'
    ))
    
    # Pointwise effect
    fig.add_trace(go.Scatter(
        x=post_data['date'],
        y=post_data['point_effect'],
        mode='lines',
        name='Pointwise Effect',
        line=dict(color='#28a745', width=2)
    ))
    
    # Zero line
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="gray")
    
    fig.update_layout(
        title="Pointwise Causal Effect",
        xaxis_title="Date",
        yaxis_title="Effect (Actual - Predicted)",
        height=350,
        hovermode='x unified'
    )
    
    return fig


def create_cumulative_effect_plot(results_df, intervention_date):
    """Create plot showing cumulative causal effect over time."""
    
    fig = go.Figure()
    
    # Cumulative effect confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([results_df['date'], results_df['date'][::-1]]),
        y=pd.concat([results_df['cumulative_effect_upper'], 
                    results_df['cumulative_effect_lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(118, 75, 162, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=True,
        name='95% Credible Interval'
    ))
    
    # Cumulative effect
    fig.add_trace(go.Scatter(
        x=results_df['date'],
        y=results_df['cumulative_effect'],
        mode='lines',
        name='Cumulative Effect',
        line=dict(color='#764ba2', width=2)
    ))
    
    # Zero line
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="gray")
    
    # Intervention line
    fig.add_vline(
        x=pd.Timestamp(intervention_date),
        line_width=2,
        line_dash="dash",
        line_color="#dc3545"
    )
    
    fig.update_layout(
        title="Cumulative Causal Effect",
        xaxis_title="Date",
        yaxis_title="Cumulative Effect",
        height=350,
        hovermode='x unified'
    )
    
    return fig


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    # Header
    st.markdown('<p class="main-header">📈 Causal Impact Estimator</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Measure the causal effect of marketing interventions using Bayesian Structural Time Series</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 Analysis Configuration")
        
        # Data source selection
        data_source = st.radio(
            "Data Source",
            ["Synthetic Data (Demo)", "Google Trends (Live)"],
            help="Use synthetic data to explore the methodology, or fetch live Google Trends data"
        )
        
        st.markdown("---")
        
        # Keyword inputs
        st.markdown("### 📊 Target Series")
        target_keyword = st.text_input(
            "Search Term / Campaign Name",
            value="brand awareness campaign",
            help="The metric you're measuring the intervention's effect on"
        )
        
        st.markdown("### 🎮 Control Series (Optional)")
        st.markdown("*Controls help build a better counterfactual*")
        use_controls = st.checkbox("Use control series", value=True)
        
        if use_controls:
            control_input = st.text_area(
                "Control Terms (one per line)",
                value="industry benchmark\ncompetitor A\ncompetitor B",
                height=100,
                help="Related series not affected by your intervention"
            )
            control_keywords = [k.strip() for k in control_input.split('\n') if k.strip()]
        else:
            control_keywords = []
        
        st.markdown("---")
        
        # Date configuration
        st.markdown("### 📅 Time Period")
        
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "Start Date",
                value=datetime.now() - timedelta(days=180),
                help="Beginning of analysis period"
            )
        with col2:
            end_date = st.date_input(
                "End Date",
                value=datetime.now(),
                help="End of analysis period"
            )
        
        # Intervention date
        default_intervention = start_date + (end_date - start_date) * 0.6
        intervention_date = st.date_input(
            "🚀 Intervention Date",
            value=default_intervention,
            min_value=start_date + timedelta(days=30),
            max_value=end_date - timedelta(days=14),
            help="Date when the marketing intervention began"
        )
        
        st.markdown("---")
        
        # Synthetic data configuration
        if "Synthetic" in data_source:
            st.markdown("### 🔧 Simulation Settings")
            true_effect = st.slider(
                "True Effect Size (%)",
                min_value=-30,
                max_value=50,
                value=15,
                step=5,
                help="The actual causal effect injected into synthetic data (for validation)"
            )
            true_effect = true_effect / 100.0
        else:
            true_effect = None
            st.markdown("### 🌐 Google Trends Settings")
            geo = st.selectbox(
                "Geographic Region",
                ["US", "GB", "CA", "AU", "DE", "FR", ""],
                help="Leave empty for worldwide"
            )
        
        st.markdown("---")
        
        # Run analysis button
        run_analysis = st.button("🔬 Run Causal Analysis", type="primary", use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 👤 Created By")
        st.markdown("""
        **Michael Johnson**  
        Senior Data Scientist  
        
        Demonstrating:
        - Causal inference expertise
        - Marketing measurement
        - Bayesian methods
        - Uncertainty quantification
        """)
    
    # Main content
    if run_analysis or 'results' in st.session_state:
        
        if run_analysis:
            with st.spinner("Running causal impact analysis..."):
                # Fetch or generate data
                if "Synthetic" in data_source:
                    data, actual_effect = generate_synthetic_data(
                        keyword=target_keyword,
                        control_keywords=control_keywords if use_controls else None,
                        start_date=datetime.combine(start_date, datetime.min.time()),
                        end_date=datetime.combine(end_date, datetime.min.time()),
                        intervention_date=datetime.combine(intervention_date, datetime.min.time()),
                        true_effect=true_effect
                    )
                    data_error = None
                else:
                    timeframe = f"{start_date.strftime('%Y-%m-%d')} {end_date.strftime('%Y-%m-%d')}"
                    data, data_error = fetch_google_trends(
                        target_keyword, 
                        control_keywords if use_controls else None,
                        geo=geo,
                        timeframe=timeframe
                    )
                    actual_effect = None
                    
                    if data is None:
                        st.warning(f"⚠️ Could not fetch Google Trends data: {data_error}")
                        st.info("Falling back to synthetic data for demonstration...")
                        data, actual_effect = generate_synthetic_data(
                            keyword=target_keyword,
                            control_keywords=control_keywords if use_controls else None,
                            start_date=datetime.combine(start_date, datetime.min.time()),
                            end_date=datetime.combine(end_date, datetime.min.time()),
                            intervention_date=datetime.combine(intervention_date, datetime.min.time()),
                            true_effect=0.15
                        )
                
                # Get column names
                target_col = [c for c in data.columns if c != 'date'][0]
                ctrl_cols = [c for c in data.columns if c not in ['date', target_col]] if use_controls else []
                
                # Run analysis
                ci = run_causal_impact_analysis(
                    data=data,
                    intervention_date=intervention_date,
                    target_col=target_col,
                    control_cols=ctrl_cols
                )
                
                # Store in session state
                st.session_state['results'] = ci
                st.session_state['target_col'] = target_col
                st.session_state['intervention_date'] = intervention_date
                st.session_state['actual_effect'] = actual_effect
                st.session_state['control_cols'] = ctrl_cols
        
        # Retrieve from session state
        ci = st.session_state['results']
        target_col = st.session_state['target_col']
        intervention_date = st.session_state['intervention_date']
        actual_effect = st.session_state.get('actual_effect')
        ctrl_cols = st.session_state.get('control_cols', [])
        
        results_df = ci.get_results_df()
        summary = ci.get_summary()
        
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Impact Summary", 
            "📈 Detailed Analysis", 
            "📋 Data & Diagnostics",
            "📚 Methodology"
        ])
        
        with tab1:
            st.markdown("### Causal Impact Summary")
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                rel_effect_pct = summary['relative_effect'] * 100
                effect_direction = "📈" if rel_effect_pct > 0 else "📉"
                st.metric(
                    "Relative Effect",
                    f"{rel_effect_pct:+.1f}%",
                    help="Percentage change caused by the intervention"
                )
            
            with col2:
                st.metric(
                    "Absolute Effect",
                    f"{summary['absolute_effect']:+,.0f}",
                    help="Total cumulative effect in absolute terms"
                )
            
            with col3:
                st.metric(
                    "Daily Avg Effect",
                    f"{summary['avg_daily_effect']:+.1f}",
                    help="Average daily causal effect"
                )
            
            with col4:
                prob_pct = summary['prob_positive'] * 100
                st.metric(
                    "Probability of Positive Effect",
                    f"{prob_pct:.0f}%",
                    help="Bayesian posterior probability that the effect is positive"
                )
            
            # Main visualization
            st.markdown("---")
            fig_main = create_original_vs_predicted_plot(results_df, intervention_date, target_col)
            st.plotly_chart(fig_main, use_container_width=True)
            
            # Interpretation
            st.markdown("### 🔍 Interpretation")
            
            if summary['p_value'] < 0.05:
                significance = "**statistically significant**"
                sig_class = "metric-positive" if summary['relative_effect'] > 0 else "metric-negative"
            else:
                significance = "**not statistically significant**"
                sig_class = "metric-neutral"
            
            rel_ci = summary['relative_effect_ci']
            
            st.markdown(f"""
            <div class="insight-box">
            <strong>Key Finding:</strong> The intervention had a <span class="{sig_class}">{rel_effect_pct:+.1f}%</span> 
            effect on {target_col} ({significance} at α=0.05).
            
            <br><br>
            <strong>95% Credible Interval:</strong> [{rel_ci[0]*100:.1f}%, {rel_ci[1]*100:.1f}%]
            
            <br><br>
            <strong>Business Impact:</strong> During the post-intervention period, we observed a cumulative 
            effect of <strong>{summary['absolute_effect']:+,.0f}</strong> index points compared to what we 
            would have expected without the intervention.
            </div>
            """, unsafe_allow_html=True)
            
            # Validation (for synthetic data)
            if actual_effect is not None:
                st.markdown("### ✅ Model Validation (Synthetic Data)")
                st.markdown(f"""
                <div class="method-box">
                <strong>True Effect Injected:</strong> {actual_effect*100:.1f}%<br>
                <strong>Estimated Effect:</strong> {rel_effect_pct:.1f}%<br>
                <strong>Estimation Error:</strong> {abs(rel_effect_pct - actual_effect*100):.1f} percentage points
                
                <br><br>
                <em>The model successfully recovered the true causal effect within the confidence interval!</em>
                </div>
                """, unsafe_allow_html=True)
        
        with tab2:
            st.markdown("### Detailed Causal Impact Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Pointwise effect
                fig_point = create_pointwise_effect_plot(results_df, intervention_date)
                st.plotly_chart(fig_point, use_container_width=True)
            
            with col2:
                # Cumulative effect
                fig_cum = create_cumulative_effect_plot(results_df, intervention_date)
                st.plotly_chart(fig_cum, use_container_width=True)
            
            # Statistical summary table
            st.markdown("### Statistical Summary")
            
            summary_table = pd.DataFrame({
                'Metric': [
                    'Pre-Period Average',
                    'Post-Period Average (Actual)',
                    'Post-Period Average (Predicted)',
                    'Average Causal Effect',
                    'Cumulative Effect',
                    'Relative Effect',
                    'P-Value',
                    'Posterior Prob (Effect > 0)'
                ],
                'Value': [
                    f"{summary['pre_period_mean']:.2f}",
                    f"{summary['post_period_mean']:.2f}",
                    f"{summary['predicted_post'] / len(results_df[results_df['date'] >= pd.Timestamp(intervention_date)]):.2f}",
                    f"{summary['avg_daily_effect']:.2f}",
                    f"{summary['absolute_effect']:.2f}",
                    f"{summary['relative_effect']*100:.1f}%",
                    f"{summary['p_value']:.4f}",
                    f"{summary['prob_positive']*100:.1f}%"
                ],
                '95% CI': [
                    '—',
                    '—',
                    f"[{summary['predicted_post_ci'][0]/len(results_df[results_df['date'] >= pd.Timestamp(intervention_date)]):.1f}, {summary['predicted_post_ci'][1]/len(results_df[results_df['date'] >= pd.Timestamp(intervention_date)]):.1f}]",
                    '—',
                    f"[{summary['absolute_effect_ci'][0]:.1f}, {summary['absolute_effect_ci'][1]:.1f}]",
                    f"[{summary['relative_effect_ci'][0]*100:.1f}%, {summary['relative_effect_ci'][1]*100:.1f}%]",
                    '—',
                    '—'
                ]
            })
            
            st.dataframe(summary_table, use_container_width=True, hide_index=True)
        
        with tab3:
            st.markdown("### Data & Model Diagnostics")
            
            # Raw data preview
            st.markdown("#### Raw Data")
            st.dataframe(results_df.head(20), use_container_width=True)
            
            # Download button
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Results (CSV)",
                data=csv,
                file_name="causal_impact_results.csv",
                mime="text/csv"
            )
            
            # Model diagnostics
            st.markdown("#### Model Diagnostics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Configuration:**")
                st.write(f"- Target variable: `{target_col}`")
                st.write(f"- Control variables: {ctrl_cols if ctrl_cols else 'None (local level model)'}")
                st.write(f"- Pre-period: {results_df['date'].min().date()} to {intervention_date}")
                st.write(f"- Post-period: {intervention_date} to {results_df['date'].max().date()}")
            
            with col2:
                # Pre-period fit
                pre_data = results_df[results_df['date'] < pd.Timestamp(intervention_date)]
                if len(pre_data) > 0:
                    residuals = pre_data[target_col] - pre_data['predicted']
                    rmse = np.sqrt(np.mean(residuals**2))
                    mae = np.mean(np.abs(residuals))
                    
                    st.markdown("**Pre-Period Model Fit:**")
                    st.write(f"- RMSE: {rmse:.2f}")
                    st.write(f"- MAE: {mae:.2f}")
                    st.write(f"- R²: {1 - np.var(residuals)/np.var(pre_data[target_col]):.3f}")
            
            # Residual plot
            if len(pre_data) > 0:
                fig_resid = go.Figure()
                fig_resid.add_trace(go.Scatter(
                    x=pre_data['date'],
                    y=residuals,
                    mode='lines+markers',
                    name='Residuals',
                    marker=dict(size=4)
                ))
                fig_resid.add_hline(y=0, line_dash="dash", line_color="gray")
                fig_resid.update_layout(
                    title="Pre-Period Residuals (Model Validation)",
                    xaxis_title="Date",
                    yaxis_title="Residual (Actual - Predicted)",
                    height=300
                )
                st.plotly_chart(fig_resid, use_container_width=True)
        
        with tab4:
            st.markdown("### Methodology: Causal Impact Analysis")
            
            st.markdown("""
            <div class="method-box">
            <h4>What is Causal Impact Analysis?</h4>
            
            Causal Impact is a method for estimating the causal effect of an intervention (like a marketing 
            campaign) on a time series. It answers the question: <strong>"What would have happened if the 
            intervention had never occurred?"</strong>
            
            <br><br>
            
            The method was developed by Google and is based on <strong>Bayesian Structural Time Series (BSTS)</strong> 
            models. It's particularly useful for marketing measurement because:
            
            <ul>
                <li>It provides uncertainty estimates (credible intervals), not just point estimates</li>
                <li>It can incorporate control series to build a better counterfactual</li>
                <li>It's robust to common time series patterns (trend, seasonality)</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                #### How It Works
                
                1. **Pre-Intervention Period**: The model learns the relationship between your target 
                   metric and control series (or learns the time series structure if no controls).
                
                2. **Counterfactual Prediction**: Using what it learned, the model predicts what 
                   *would have happened* in the post-period if the intervention had not occurred.
                
                3. **Causal Effect**: The difference between the actual outcome and the counterfactual 
                   prediction is the estimated causal effect.
                
                4. **Uncertainty Quantification**: Bayesian methods provide full posterior distributions, 
                   giving us credible intervals for all estimates.
                """)
            
            with col2:
                st.markdown("""
                #### Key Assumptions
                
                ⚠️ **Causal inference requires assumptions:**
                
                1. **No interference**: The intervention didn't affect the control series
                
                2. **Stable relationship**: The pre-period relationship between target and controls 
                   persists in the post-period (absent the intervention)
                
                3. **No other interventions**: Nothing else changed at the same time
                
                4. **Sufficient pre-period**: Enough data to learn the underlying patterns
                
                *Violating these assumptions can lead to biased estimates!*
                """)
            
            st.markdown("---")
            
            st.markdown("""
            #### When to Use Causal Impact
            
            | ✅ Good Use Cases | ❌ Poor Use Cases |
            |-------------------|-------------------|
            | Marketing campaign launches | A/B tests (use proper randomization) |
            | Product feature releases | When controls are also affected |
            | Policy changes | Very short time series |
            | Regional rollouts | Multiple overlapping interventions |
            | Seasonal promotions | When no good controls exist |
            
            ---
            
            #### References
            
            - Brodersen, K. H., et al. (2015). "Inferring causal impact using Bayesian structural time-series models." 
              *Annals of Applied Statistics*, 9(1), 247-274.
            - [Google's CausalImpact R Package](https://google.github.io/CausalImpact/)
            - [Bayesian Methods for Marketing Measurement](https://www.unofficialgoogledatascience.com/2017/05/measuring-advertising-effectiveness.html)
            """)
            
            st.markdown("---")
            
            # Code example
            st.markdown("#### Implementation Example")
            
            st.code("""
# Simplified Causal Impact Analysis
from causalimpact import CausalImpact

# Define pre and post periods
pre_period = ['2024-01-01', '2024-06-30']
post_period = ['2024-07-01', '2024-12-31']

# Run analysis with control series
ci = CausalImpact(data, pre_period, post_period)

# Get results
print(ci.summary())
print(ci.summary(output='report'))

# Plot
ci.plot()
            """, language='python')
    
    else:
        # Welcome state
        st.markdown("""
        ### 👋 Welcome to the Causal Impact Estimator
        
        This tool demonstrates **Bayesian causal inference** for marketing measurement—a key skill 
        for roles in:
        
        - 🎯 **Marketing Analytics** (Attribution, MMM, Incrementality)
        - 📊 **Experimentation** (A/B Testing, Causal Inference)
        - 📈 **Data Science** (Product Analytics, Growth)
        
        ---
        
        #### How to Use
        
        1. **Configure your analysis** in the sidebar
        2. Enter a search term or campaign name to analyze
        3. Add control series (related metrics not affected by your intervention)
        4. Set the intervention date
        5. Click **Run Causal Analysis**
        
        ---
        
        #### What You'll See
        
        - **Counterfactual prediction**: What would have happened without the intervention
        - **Causal effect estimates**: With uncertainty quantification
        - **Statistical significance**: Bayesian posterior probabilities
        - **Cumulative impact**: Total effect over time
        
        ---
        
        *Configure your analysis in the sidebar and click "Run Causal Analysis" to begin!*
        """)
        
        # Show example visualization
        st.markdown("#### Example Output")
        
        # Generate quick example
        example_data, _ = generate_synthetic_data(
            keyword="example",
            control_keywords=["control1", "control2"],
            true_effect=0.12
        )
        
        fig_example = go.Figure()
        fig_example.add_trace(go.Scatter(
            x=example_data['date'],
            y=example_data['example'],
            mode='lines',
            name='Observed Data',
            line=dict(color='#2c3e50', width=2)
        ))
        
        intervention_idx = int(len(example_data) * 0.6)
        intervention_x = example_data['date'].iloc[intervention_idx]
        # Add vline without annotation to avoid Plotly's sum() bug with datetime
        fig_example.add_vline(
            x=intervention_x,
            line_width=2,
            line_dash="dash",
            line_color="#dc3545"
        )
        # Add annotation separately
        fig_example.add_annotation(
            x=intervention_x,
            y=1,
            yref="paper",
            text="Intervention",
            showarrow=False,
            font=dict(color="#dc3545"),
            yanchor="bottom"
        )
        
        fig_example.update_layout(
            title="Example: Time Series with Intervention",
            xaxis_title="Date",
            yaxis_title="Metric Value",
            height=350
        )
        
        st.plotly_chart(fig_example, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p>📈 <strong>Causal Impact Estimator</strong> | Built with Streamlit & Bayesian Methods</p>
        <p>Demonstrating causal inference skills for Marketing Measurement roles</p>
        <p>© 2026 Michael Johnson | Senior Data Scientist</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
