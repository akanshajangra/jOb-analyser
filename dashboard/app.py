import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Data loading — runs once at startup, NOT inside callbacks
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / 'data' / 'processed' / 'india_jobs_clean.csv'
SKILLS_PATH = BASE_DIR / 'data' / 'processed' / 'skills_matrix.csv'
MODEL_PATH = BASE_DIR / 'models' / 'salary_predictor_rf.pkl'

try:
    df = pd.read_csv(DATA_PATH)
    skills_df = pd.read_csv(SKILLS_PATH)
    df = df.merge(skills_df, on='job_id', how='left')
    print(f"Loaded {len(df):,} job postings.")
except FileNotFoundError:
    df = pd.DataFrame()
    print("WARNING: Run notebooks 01-07 first to generate data files.")

try:
    model = joblib.load(MODEL_PATH)
    print("Salary predictor model loaded.")
except FileNotFoundError:
    model = None
    print("WARNING: Run notebook 07 first to generate the model.")

# ---------------------------------------------------------------------------
# Helper constants derived from data (safe even when df is empty)
# ---------------------------------------------------------------------------

SKILL_COLS = [
    'Python', 'SQL', 'Power BI', 'Tableau', 'Excel',
    'Machine Learning', 'AWS', 'Azure', 'R', 'Spark',
    'Docker', 'Kafka', 'dbt', 'Looker', 'BigQuery',
]

ALL_ROLES = sorted(df['role_category'].dropna().unique().tolist()) if not df.empty else []
TOP_CITIES = (
    df['city_clean'].value_counts().head(15).index.tolist()
    if not df.empty else []
)
EXPERIENCE_LEVELS = ['Junior', 'Mid', 'Senior']
COMPANY_SIZES = ['1-50', '51-200', '201-500', '501-1000', '1001-5000', '5000+']

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
app.title = "India Data Jobs Analyzer"

# ---------------------------------------------------------------------------
# Utility: empty figure with a centred message
# ---------------------------------------------------------------------------

def empty_figure(message="Run notebooks first to generate data"):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14, color="#adb5bd"),
    )
    fig.update_layout(
        paper_bgcolor="#2d3038",
        plot_bgcolor="#2d3038",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


CHART_LAYOUT = dict(
    paper_bgcolor="#2d3038",
    plot_bgcolor="#2d3038",
    font=dict(color="#dee2e6"),
    margin=dict(l=20, r=20, t=40, b=20),
)

# ---------------------------------------------------------------------------
# Tab 1 — Market Overview
# ---------------------------------------------------------------------------

def kpi_card(value, label, color="primary"):
    return dbc.Col(
        dbc.Card(
            dbc.CardBody([
                html.H2(value, className=f"text-{color} mb-0"),
                html.P(label, className="text-muted small mb-0"),
            ]),
            className="text-center shadow-sm",
        ),
        md=3, sm=6, xs=12, className="mb-3",
    )


def build_kpis():
    if df.empty:
        return [
            kpi_card("—", "Total Jobs", "info"),
            kpi_card("—", "Cities Covered", "success"),
            kpi_card("—", "Remote Eligible", "warning"),
            kpi_card("—", "Avg Applications / Job", "danger"),
        ]

    total_jobs = f"{len(df):,}"
    cities_covered = str(df['city_clean'].nunique()) if 'city_clean' in df.columns else "—"
    remote_pct = (
        f"{df['remote_allowed'].mean() * 100:.1f}%"
        if 'remote_allowed' in df.columns else "—"
    )
    avg_apps = (
        f"{df['applies'].mean():.0f}"
        if 'applies' in df.columns else "—"
    )
    return [
        kpi_card(total_jobs, "Total Jobs", "info"),
        kpi_card(cities_covered, "Cities Covered", "success"),
        kpi_card(remote_pct, "Remote Eligible", "warning"),
        kpi_card(avg_apps, "Avg Applications / Job", "danger"),
    ]


def tab_overview_layout():
    role_options = [{"label": "All Roles", "value": "All"}] + [
        {"label": r, "value": r} for r in ALL_ROLES
    ]

    return html.Div([
        # KPI row
        dbc.Row(build_kpis(), className="mb-4"),

        # Filter
        dbc.Row([
            dbc.Col([
                html.Label("Filter by Role Category", className="text-muted small"),
                dcc.Dropdown(
                    id="overview-role-filter",
                    options=role_options,
                    value="All",
                    clearable=False,
                    className="mb-3",
                ),
            ], md=4),
        ]),

        # City chart + Role pie
        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Top 10 Cities by Job Count", className="text-muted"),
                    dcc.Graph(id="city-chart", config={"displayModeBar": False}),
                ])),
                md=6, className="mb-4",
            ),
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Role Category Distribution", className="text-muted"),
                    dcc.Graph(id="role-chart", config={"displayModeBar": False}),
                ])),
                md=6, className="mb-4",
            ),
        ]),

        # Experience level bar
        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Jobs by Experience Level", className="text-muted"),
                    dcc.Graph(id="exp-chart", config={"displayModeBar": False}),
                ])),
                md=12, className="mb-4",
            ),
        ]),
    ])


# ---------------------------------------------------------------------------
# Tab 2 — Skills Demand
# ---------------------------------------------------------------------------

def tab_skills_layout():
    role_options = [{"label": "All Roles", "value": "All"}] + [
        {"label": r, "value": r} for r in ALL_ROLES
    ]

    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Label("Select Role Category", className="text-muted small"),
                dcc.Dropdown(
                    id="skills-role-filter",
                    options=role_options,
                    value="All",
                    clearable=False,
                    className="mb-3",
                ),
            ], md=4),
        ]),

        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Top 20 Skills by Demand", className="text-muted"),
                    dcc.Graph(id="skills-bar", config={"displayModeBar": False}),
                ])),
                md=12, className="mb-4",
            ),
        ]),

        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Skill Co-occurrence Heatmap (Top 10 Skills)", className="text-muted"),
                    dcc.Graph(id="skills-heatmap", config={"displayModeBar": False}),
                ])),
                md=12, className="mb-4",
            ),
        ]),

        dbc.Row([
            dbc.Col(
                html.P(
                    "Select a role above to see which skills are most demanded. "
                    "The heatmap shows how often pairs of skills appear together in the same job posting — "
                    "darker cells = stronger co-occurrence.",
                    className="text-muted small",
                ),
            ),
        ]),
    ])


# ---------------------------------------------------------------------------
# Tab 3 — Company Insights
# ---------------------------------------------------------------------------

def tab_company_layout():
    city_options = [{"label": "All Cities", "value": "All"}] + [
        {"label": c, "value": c} for c in TOP_CITIES
    ]

    table_cols = [
        {"name": "Title", "id": "title"},
        {"name": "Company", "id": "company_name"},
        {"name": "Experience", "id": "experience_level_clean"},
        {"name": "Salary Tier", "id": "salary_tier"},
        {"name": "Remote", "id": "remote_allowed"},
    ]

    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Label("Filter by City", className="text-muted small"),
                dcc.Dropdown(
                    id="company-city-filter",
                    options=city_options,
                    value="All",
                    clearable=False,
                    className="mb-3",
                ),
            ], md=4),
        ]),

        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Top 15 Employers", className="text-muted"),
                    dcc.Graph(id="company-bar", config={"displayModeBar": False}),
                ])),
                md=6, className="mb-4",
            ),
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Company Size Distribution", className="text-muted"),
                    dcc.Graph(id="company-size-bar", config={"displayModeBar": False}),
                ])),
                md=6, className="mb-4",
            ),
        ]),

        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.H6("Recent Jobs in Selected City (top 10)", className="text-muted mb-3"),
                    dash_table.DataTable(
                        id="jobs-table",
                        columns=table_cols,
                        data=[],
                        page_size=10,
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#343a40",
                            "color": "#dee2e6",
                            "fontWeight": "bold",
                            "border": "1px solid #495057",
                        },
                        style_cell={
                            "backgroundColor": "#2d3038",
                            "color": "#dee2e6",
                            "border": "1px solid #495057",
                            "textAlign": "left",
                            "padding": "8px",
                            "maxWidth": "200px",
                            "overflow": "hidden",
                            "textOverflow": "ellipsis",
                        },
                        style_data_conditional=[
                            {
                                "if": {"row_index": "odd"},
                                "backgroundColor": "#32383e",
                            }
                        ],
                    ),
                ])),
                md=12, className="mb-4",
            ),
        ]),
    ])


# ---------------------------------------------------------------------------
# Tab 4 — Salary Predictor
# ---------------------------------------------------------------------------

def tab_predictor_layout():
    role_options = [{"label": r, "value": r} for r in ALL_ROLES] or [
        {"label": "Data Analyst", "value": "Data Analyst"},
        {"label": "Data Engineer", "value": "Data Engineer"},
        {"label": "Data Scientist", "value": "Data Scientist"},
    ]
    city_options = [{"label": c, "value": c} for c in TOP_CITIES] or [
        {"label": "Bangalore", "value": "Bangalore"},
        {"label": "Mumbai", "value": "Mumbai"},
        {"label": "Delhi", "value": "Delhi"},
    ]
    size_options = [{"label": s, "value": s} for s in COMPANY_SIZES]
    skill_options = [{"label": s, "value": s} for s in SKILL_COLS[:8]]

    return html.Div([
        dbc.Row([
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        html.P(
                            "Enter job details below to predict the salary tier. "
                            "Tiers reflect approximate annual CTC: "
                            "Entry = <6 LPA, Mid = 6–15 LPA, Senior = >15 LPA.",
                            className="mb-0 text-muted",
                        )
                    ),
                    className="mb-4",
                ),
            ),
        ]),

        dbc.Card(dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Role Category", className="text-muted small"),
                    dcc.Dropdown(
                        id="pred-role",
                        options=role_options,
                        value=role_options[0]["value"] if role_options else None,
                        clearable=False,
                        className="mb-3",
                    ),
                ], md=6),
                dbc.Col([
                    html.Label("Experience Level", className="text-muted small"),
                    dcc.Dropdown(
                        id="pred-exp",
                        options=[{"label": e, "value": e} for e in EXPERIENCE_LEVELS],
                        value="Mid",
                        clearable=False,
                        className="mb-3",
                    ),
                ], md=6),
            ]),

            dbc.Row([
                dbc.Col([
                    html.Label("City", className="text-muted small"),
                    dcc.Dropdown(
                        id="pred-city",
                        options=city_options,
                        value=city_options[0]["value"] if city_options else None,
                        clearable=False,
                        className="mb-3",
                    ),
                ], md=6),
                dbc.Col([
                    html.Label("Company Size", className="text-muted small"),
                    dcc.Dropdown(
                        id="pred-size",
                        options=size_options,
                        value="201-500",
                        clearable=False,
                        className="mb-3",
                    ),
                ], md=6),
            ]),

            dbc.Row([
                dbc.Col([
                    html.Label("Remote Eligible", className="text-muted small"),
                    dcc.Checklist(
                        id="pred-remote",
                        options=[{"label": "  Yes, this is a remote-eligible role", "value": 1}],
                        value=[],
                        className="mb-3",
                        inputStyle={"marginRight": "6px"},
                    ),
                ], md=6),
                dbc.Col([
                    html.Label("Key Skills (select all that apply)", className="text-muted small"),
                    dcc.Checklist(
                        id="pred-skills",
                        options=skill_options,
                        value=[],
                        inline=True,
                        className="mb-3",
                        inputStyle={"marginRight": "4px", "marginLeft": "8px"},
                    ),
                ], md=6),
            ]),

            dbc.Row([
                dbc.Col(
                    dbc.Button(
                        "Predict Salary Tier",
                        id="predict-btn",
                        color="primary",
                        className="w-100",
                        n_clicks=0,
                    ),
                    md=4,
                ),
            ]),

            html.Div(id="prediction-output", className="mt-4"),
        ])),
    ])


# ---------------------------------------------------------------------------
# Root layout
# ---------------------------------------------------------------------------

app.layout = dbc.Container([
    html.H1("India Data Jobs Analyzer 2023", className="text-center my-4"),
    html.P(
        "Analyzing 10,000+ LinkedIn job postings for data roles across India",
        className="text-center text-muted mb-4",
    ),

    dbc.Tabs(
        [
            dbc.Tab(label="📊 Market Overview", tab_id="tab-overview"),
            dbc.Tab(label="🛠️ Skills Demand",   tab_id="tab-skills"),
            dbc.Tab(label="🏢 Company Insights", tab_id="tab-company"),
            dbc.Tab(label="🔮 Salary Predictor", tab_id="tab-predictor"),
        ],
        id="main-tabs",
        active_tab="tab-overview",
    ),

    html.Div(id="tab-content", className="mt-4"),

    html.Hr(),
    html.P(
        "Data: LinkedIn Job Postings 2023 (Kaggle) | Built with Plotly Dash",
        className="text-center text-muted small mb-4",
    ),
], fluid=True)


# ===========================================================================
# CALLBACKS
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Tab switching
# ---------------------------------------------------------------------------

@app.callback(
    Output("tab-content", "children"),
    Input("main-tabs", "active_tab"),
)
def render_tab(active_tab):
    if active_tab == "tab-overview":
        return tab_overview_layout()
    elif active_tab == "tab-skills":
        return tab_skills_layout()
    elif active_tab == "tab-company":
        return tab_company_layout()
    elif active_tab == "tab-predictor":
        return tab_predictor_layout()
    return html.P("Select a tab above.")


# ---------------------------------------------------------------------------
# 2. Overview: role filter → city chart + exp chart + role pie
# ---------------------------------------------------------------------------

@app.callback(
    Output("city-chart", "figure"),
    Output("role-chart", "figure"),
    Output("exp-chart", "figure"),
    Input("overview-role-filter", "value"),
)
def update_overview(selected_role):
    if df.empty:
        empty = empty_figure()
        return empty, empty, empty

    filtered = df if selected_role == "All" else df[df["role_category"] == selected_role]

    # --- City chart (horizontal bar, top 10) ---
    if "city_clean" in filtered.columns and not filtered.empty:
        city_counts = (
            filtered["city_clean"]
            .value_counts()
            .head(10)
            .reset_index()
            .rename(columns={"index": "city_clean", "city_clean": "count", "count": "count"})
        )
        # pandas ≥ 2.0: value_counts() already returns a Series with correct name
        city_counts.columns = ["City", "Count"]
        city_fig = px.bar(
            city_counts,
            x="Count", y="City",
            orientation="h",
            color="Count",
            color_continuous_scale="Blues",
            title="Top 10 Cities",
        )
        city_fig.update_layout(**CHART_LAYOUT, coloraxis_showscale=False)
        city_fig.update_yaxes(autorange="reversed")
    else:
        city_fig = empty_figure("No city data available")

    # --- Role pie ---
    if "role_category" in filtered.columns and not filtered.empty:
        role_counts = filtered["role_category"].value_counts().reset_index()
        role_counts.columns = ["Role", "Count"]
        role_fig = px.pie(
            role_counts,
            names="Role", values="Count",
            hole=0.4,
            title="Role Distribution",
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        role_fig.update_layout(**CHART_LAYOUT)
        role_fig.update_traces(textposition="inside", textinfo="percent+label")
    else:
        role_fig = empty_figure("No role data available")

    # --- Experience chart ---
    if "experience_level_clean" in filtered.columns and not filtered.empty:
        exp_counts = filtered["experience_level_clean"].value_counts().reset_index()
        exp_counts.columns = ["Experience Level", "Count"]
        exp_fig = px.bar(
            exp_counts,
            x="Experience Level", y="Count",
            color="Count",
            color_continuous_scale="Viridis",
            title="Jobs by Experience Level",
        )
        exp_fig.update_layout(**CHART_LAYOUT, coloraxis_showscale=False)
    else:
        exp_fig = empty_figure("No experience data available")

    return city_fig, role_fig, exp_fig


# ---------------------------------------------------------------------------
# 3. Skills: role filter → skills bar + heatmap
# ---------------------------------------------------------------------------

@app.callback(
    Output("skills-bar", "figure"),
    Output("skills-heatmap", "figure"),
    Input("skills-role-filter", "value"),
)
def update_skills(selected_role):
    if df.empty:
        empty = empty_figure()
        return empty, empty

    filtered = df if selected_role == "All" else df[df["role_category"] == selected_role]

    # Identify skill columns that actually exist in the dataframe
    present_skills = [s for s in SKILL_COLS if s in filtered.columns]
    if not present_skills:
        empty = empty_figure("Skill columns not found — run notebooks first")
        return empty, empty

    skill_demand = (
        filtered[present_skills]
        .apply(lambda col: col.fillna(0).astype(bool).mean() * 100)
        .sort_values(ascending=False)
        .head(20)
        .reset_index()
    )
    skill_demand.columns = ["Skill", "Demand (%)"]

    # --- Skills bar ---
    bar_fig = px.bar(
        skill_demand,
        x="Demand (%)", y="Skill",
        orientation="h",
        color="Demand (%)",
        color_continuous_scale="Teal",
        title="Skill Demand (% of postings requiring each skill)",
    )
    bar_fig.update_layout(**CHART_LAYOUT, coloraxis_showscale=False)
    bar_fig.update_yaxes(autorange="reversed")

    # --- Co-occurrence heatmap (top 10 skills) ---
    top10 = skill_demand["Skill"].head(10).tolist()
    top10_present = [s for s in top10 if s in filtered.columns]
    if len(top10_present) >= 2:
        skill_matrix = filtered[top10_present].fillna(0).astype(int)
        co_matrix = skill_matrix.T.dot(skill_matrix).values
        # Normalise by total jobs in filtered set
        n = len(filtered) if len(filtered) > 0 else 1
        co_norm = np.round(co_matrix / n * 100, 1)

        heat_fig = go.Figure(
            go.Heatmap(
                z=co_norm,
                x=top10_present,
                y=top10_present,
                colorscale="Plasma",
                text=co_norm,
                texttemplate="%{text:.0f}%",
                hovertemplate="<b>%{y}</b> + <b>%{x}</b>: %{z:.1f}% of jobs<extra></extra>",
                colorbar=dict(title="% of jobs"),
            )
        )
        heat_fig.update_layout(
            **CHART_LAYOUT,
            title="Skill Co-occurrence (% of postings containing both skills)",
        )
    else:
        heat_fig = empty_figure("Not enough skill data for heatmap")

    return bar_fig, heat_fig


# ---------------------------------------------------------------------------
# 4. Company: city filter → company bar, size bar, jobs table
# ---------------------------------------------------------------------------

@app.callback(
    Output("company-bar", "figure"),
    Output("company-size-bar", "figure"),
    Output("jobs-table", "data"),
    Input("company-city-filter", "value"),
)
def update_company(selected_city):
    if df.empty:
        empty = empty_figure()
        return empty, empty, []

    filtered = df if selected_city == "All" else df[df["city_clean"] == selected_city]

    # --- Top employers ---
    if "company_name" in filtered.columns and not filtered.empty:
        top_companies = (
            filtered["company_name"]
            .value_counts()
            .head(15)
            .reset_index()
        )
        top_companies.columns = ["Company", "Jobs"]
        comp_fig = px.bar(
            top_companies,
            x="Jobs", y="Company",
            orientation="h",
            color="Jobs",
            color_continuous_scale="Sunset",
            title="Top 15 Employers",
        )
        comp_fig.update_layout(**CHART_LAYOUT, coloraxis_showscale=False)
        comp_fig.update_yaxes(autorange="reversed")
    else:
        comp_fig = empty_figure("No company data available")

    # --- Company size distribution ---
    size_col = "company_size" if "company_size" in filtered.columns else None
    if size_col and not filtered.empty:
        size_counts = filtered[size_col].value_counts().reset_index()
        size_counts.columns = ["Company Size", "Count"]
        size_fig = px.bar(
            size_counts,
            x="Company Size", y="Count",
            color="Count",
            color_continuous_scale="Turbo",
            title="Company Size Distribution",
        )
        size_fig.update_layout(**CHART_LAYOUT, coloraxis_showscale=False)
    else:
        size_fig = empty_figure("No company size data available")

    # --- Jobs table ---
    table_cols = ["title", "company_name", "experience_level_clean", "salary_tier", "remote_allowed"]
    available_cols = [c for c in table_cols if c in filtered.columns]
    if available_cols and not filtered.empty:
        table_data = filtered[available_cols].head(10).fillna("—").to_dict("records")
    else:
        table_data = []

    return comp_fig, size_fig, table_data


# ---------------------------------------------------------------------------
# 5. Salary predictor
# ---------------------------------------------------------------------------

# Encode helpers — must match the exact encoding used in notebook 07
_EXP_MAP = {"Junior": 0, "Mid": 1, "Senior": 2}
_SIZE_MAP = {s: i for i, s in enumerate(COMPANY_SIZES)}


def _encode_inputs(role, exp, city, size, remote, skills):
    """Build a single-row feature vector matching the training schema."""
    features = {}

    # Numeric
    features["experience_encoded"] = _EXP_MAP.get(exp, 1)
    features["company_size_encoded"] = _SIZE_MAP.get(size, 2)
    features["remote_allowed"] = 1 if remote else 0

    # One-hot: role (present roles seen at training time)
    for r in ALL_ROLES:
        features[f"role_{r}"] = int(role == r)

    # One-hot: city
    for c in TOP_CITIES:
        features[f"city_{c}"] = int(city == c)

    # Skills (binary flags)
    for s in SKILL_COLS:
        features[s] = int(s in (skills or []))

    return pd.DataFrame([features])


_TIER_LABELS = {0: "Entry Level (<6 LPA)", 1: "Mid Level (6–15 LPA)", 2: "Senior Level (>15 LPA)"}
_TIER_COLORS = {0: "info", 1: "warning", 2: "success"}
_TIER_ICONS  = {0: "💼", 1: "📈", 2: "🚀"}


@app.callback(
    Output("prediction-output", "children"),
    Input("predict-btn", "n_clicks"),
    State("pred-role",   "value"),
    State("pred-exp",    "value"),
    State("pred-city",   "value"),
    State("pred-size",   "value"),
    State("pred-remote", "value"),
    State("pred-skills", "value"),
    prevent_initial_call=True,
)
def predict_salary(n_clicks, role, exp, city, size, remote, skills):
    if model is None:
        return dbc.Alert(
            "Please run notebook 07 first to train the salary prediction model.",
            color="warning",
            className="mt-3",
        )

    if not all([role, exp, city, size]):
        return dbc.Alert(
            "Please fill in all required fields before predicting.",
            color="danger",
            className="mt-3",
        )

    try:
        X = _encode_inputs(role, exp, city, size, remote, skills)

        # Align columns with model's expected feature set (if available)
        if hasattr(model, "feature_names_in_"):
            for col in model.feature_names_in_:
                if col not in X.columns:
                    X[col] = 0
            X = X[model.feature_names_in_]

        pred_class = int(model.predict(X)[0])
        tier_label = _TIER_LABELS.get(pred_class, "Unknown")
        color      = _TIER_COLORS.get(pred_class, "secondary")
        icon       = _TIER_ICONS.get(pred_class, "")

        # Probability / confidence
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            confidence = f"{probs[pred_class] * 100:.0f}%"
        else:
            confidence = "N/A"

        # Build a brief human-readable explanation
        skill_list = ", ".join(skills) if skills else "none selected"
        explanation = (
            f"Based on a **{role}** role at a **{size}** company in **{city}** "
            f"({'remote' if remote else 'on-site'}), "
            f"with **{exp}** experience and skills: {skill_list}."
        )

        return dbc.Alert(
            [
                html.H4(f"{icon} Predicted Salary Tier: {tier_label}", className="alert-heading"),
                html.P(f"Model confidence: {confidence}", className="mb-2"),
                html.Hr(),
                dcc.Markdown(explanation, className="mb-0 small"),
            ],
            color=color,
            className="mt-3",
        )

    except Exception as exc:
        return dbc.Alert(
            f"Prediction failed: {exc}. Check that notebook 07 was run with matching features.",
            color="danger",
            className="mt-3",
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run_server(debug=True, port=8050)
