import os
import json
import pickle
import hashlib
import hmac
import secrets
import shutil
import platform
import io
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# 1. APP CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="AutoValuate Pro | Used Car Analytics",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "extended_car_details_1995_2026.csv")
MODEL_PATH = os.path.join(BASE_DIR, "car_model.pkl")
AUTH_USERS_PATH = os.path.join(BASE_DIR, "admin_users.json")
ACTIVITY_PATH = os.path.join(BASE_DIR, "admin_activity.jsonl")
SETTINGS_PATH = os.path.join(BASE_DIR, "admin_settings.json")

CURRENT_YEAR = datetime.now().year
CUSTOM_OWNER_ORDER = [
    "First Owner", "Second Owner", "Third Owner",
    "Fourth & Above Owner", "Test Drive Car"
]

# =========================================================
# 2. PROFESSIONAL UI STYLING
# =========================================================
st.markdown("""
<style>
    .block-container {
        max-width: 1500px;
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    [data-testid="stSidebar"] {
        background: #f5f7fb;
        border-right: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] h1 {
        color: #172554;
        font-weight: 800;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 13px;
        padding: 17px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, .04);
    }
    [data-testid="stMetricLabel"] {
        color: #64748b;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #172554;
        font-weight: 800;
    }
    div.stButton > button, div.stDownloadButton > button {
        background: #2563eb;
        color: white;
        border: 0;
        border-radius: 9px;
        padding: 9px 16px;
        font-weight: 600;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        background: #1d4ed8;
        color: white;
    }
    div[data-testid="stForm"] {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        overflow: hidden;
    }
    h1, h2, h3 {
        color: #172554;
    }
    .dashboard-hero {
        background: linear-gradient(120deg, #172554, #2563eb);
        padding: 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 22px;
    }
    .dashboard-hero h2 {
        color: white;
        margin: 0 0 8px 0;
    }
    .dashboard-hero p {
        color: #dbeafe;
        margin: 0;
    }
    .section-heading {
        font-size: 21px;
        font-weight: 750;
        color: #172554;
        margin-top: 20px;
        margin-bottom: 12px;
    }
    .valuation-result {
        background: linear-gradient(120deg, #172554, #2563eb);
        padding: 28px;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin: 15px 0 22px 0;
    }
    .valuation-result p {
        color: #dbeafe;
        margin: 0;
    }
    .valuation-result h1 {
        color: white;
        font-size: 40px;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. AUTHENTICATION AND LOCAL ACCOUNT STORE
# =========================================================
def password_hash(password):
    """PBKDF2 password hash for newly created accounts."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", str(password).encode("utf-8"),
        salt.encode("utf-8"), 200_000
    ).hex()
    return f"pbkdf2${salt}${digest}"


def verify_password(password, stored_hash):
    """Supports new PBKDF2 hashes and legacy SHA-256 hashes."""
    if not stored_hash:
        return False
    if stored_hash.startswith("pbkdf2$"):
        try:
            _, salt, expected = stored_hash.split("$", 2)
            actual = hashlib.pbkdf2_hmac(
                "sha256", str(password).encode("utf-8"),
                salt.encode("utf-8"), 200_000
            ).hex()
            return hmac.compare_digest(actual, expected)
        except (ValueError, TypeError):
            return False
    legacy = hashlib.sha256(str(password).encode("utf-8")).hexdigest()
    return hmac.compare_digest(legacy, stored_hash)


def load_auth_users():
    if not os.path.exists(AUTH_USERS_PATH):
        initial_users = [
            {
                "username": "admin",
                "password_hash": hashlib.sha256(
                    "admin123".encode("utf-8")
                ).hexdigest(),
                "role": "Admin",
                "active": True
            },
            {
                "username": "user",
                "password_hash": hashlib.sha256(
                    "user123".encode("utf-8")
                ).hexdigest(),
                "role": "User",
                "active": True
            }
        ]
        save_auth_users(initial_users)
        return initial_users

    try:
        with open(AUTH_USERS_PATH, "r", encoding="utf-8") as file:
            users = json.load(file)
        return users if isinstance(users, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_auth_users(users):
    with open(AUTH_USERS_PATH, "w", encoding="utf-8") as file:
        json.dump(users, file, indent=2)


def authenticate_user(username, password, role):
    for account in load_auth_users():
        if (
            account.get("username", "").lower() == username.strip().lower()
            and account.get("role") == role
            and account.get("active", True)
            and verify_password(password, account.get("password_hash", ""))
        ):
            return True
    return False


def admin_log(action, details):
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "admin": st.session_state.get("username", "admin"),
        "action": str(action),
        "details": str(details)
    }
    with open(ACTIVITY_PATH, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_activity_logs():
    columns = ["timestamp", "admin", "action", "details"]
    if not os.path.exists(ACTIVITY_PATH):
        return pd.DataFrame(columns=columns)

    records = []
    with open(ACTIVITY_PATH, "r", encoding="utf-8") as file:
        for line in file:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(records, columns=columns)


# =========================================================
# 4. DATASET AND MODEL LOADING
# =========================================================
@st.cache_data
def load_data():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset file not found: {os.path.basename(DATASET_PATH)}"
        )

    data = pd.read_csv(DATASET_PATH)
    data.columns = data.columns.str.strip().str.lower()

    if "brand" not in data.columns:
        data["brand"] = np.nan
    if "model" not in data.columns:
        data["model"] = np.nan

    if "company" in data.columns:
        data["brand"] = data["brand"].fillna(data["company"])

    if "name" in data.columns:
        names = data["name"].fillna("").astype(str).str.strip()
        data["brand"] = data["brand"].fillna(names.str.split().str[0])
        data["model"] = data["model"].fillna(names)

    data["brand"] = data["brand"].fillna("Unknown").astype(str).str.strip()
    data["model"] = data["model"].fillna(data["brand"]).astype(str).str.strip()

    def clean_model_name(value):
        result = str(value)
        for suffix in [
            " Petrol", " Diesel", " CNG", " LPG",
            " petrol", " diesel", " cng", " lpg"
        ]:
            result = result.replace(suffix, "")
        return result.strip()

    data["clean_model"] = data["model"].apply(clean_model_name)

    invalid_values = ["unknown", "nan", "none", "", "null", "n/a"]
    data = data[
        ~data["brand"].str.lower().isin(invalid_values)
        & ~data["clean_model"].str.lower().isin(invalid_values)
    ].copy()

    for column in ["year", "km_driven", "mileage", "engine", "max_power",
                   "seats", "selling_price", "price"]:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column].astype(str).str.extract(
                    r"([-+]?\d*\.?\d+)"
                )[0],
                errors="coerce"
            )

    return data


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {os.path.basename(MODEL_PATH)}"
        )
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def numeric_column(frame, column):
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(
        frame[column].astype(str).str.extract(
            r"([-+]?\d*\.?\d+)"
        )[0],
        errors="coerce"
    )


def clean_model_names(models):
    invalid = {"unknown", "nan", "none", "", "null", "n/a"}
    cleaned = set()
    for item in models:
        name = str(item).strip()
        for suffix in [" Petrol", " Diesel", " CNG", " LPG"]:
            name = name.replace(suffix, "")
        if name.strip().lower() not in invalid:
            cleaned.add(name.strip())
    return sorted(cleaned)


def safe_median(series, default_value):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.median()) if not values.empty else float(default_value)


def prepare_input_for_model(
    car_name, year, km_driven, fuel, seller_type, transmission,
    owner, mileage, engine, max_power, seats, raw_df, ml_model
):
    required_columns = [
        "name", "year", "km_driven", "fuel", "seller_type",
        "transmission", "owner", "mileage", "engine", "max_power", "seats"
    ]

    missing = [column for column in required_columns if column not in raw_df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing model input columns: " + ", ".join(missing)
        )

    input_values = {
        "name": str(car_name),
        "year": int(year),
        "km_driven": int(km_driven),
        "fuel": str(fuel),
        "seller_type": str(seller_type),
        "transmission": str(transmission),
        "owner": str(owner),
        "mileage": float(mileage),
        "engine": float(engine),
        "max_power": float(max_power),
        "seats": float(seats)
    }

    base = raw_df[required_columns].copy()
    for column in ["year", "km_driven", "mileage", "engine", "max_power", "seats"]:
        base[column] = numeric_column(base, column)

    combined = pd.concat(
        [base, pd.DataFrame([input_values])],
        ignore_index=True
    )

    encoded = pd.get_dummies(combined, drop_first=True)
    user_row = encoded.iloc[[-1]].copy()

    if hasattr(ml_model, "feature_names_in_"):
        expected = list(ml_model.feature_names_in_)
        for column in expected:
            if column not in user_row.columns:
                user_row[column] = 0
        user_row = user_row[expected]

    return user_row


def get_prediction(input_row, ml_model, year, km_driven):
    raw_price = float(ml_model.predict(input_row)[0])

    # Fallback protects against an unusably low model output.
    if raw_price <= 20_000:
        car_age = max(0, CURRENT_YEAR - int(year))
        base_value = 650_000
        fallback_price = (
            base_value * ((1 - 0.08) ** car_age) - (int(km_driven) * 1.2)
        )
        return max(35_000.0, float(fallback_price))

    return max(0.0, raw_price)


def get_price_column(data):
    if "selling_price" in data.columns:
        return "selling_price"
    if "price" in data.columns:
        return "price"
    return None


# =========================================================
# 5. SESSION STATE
# =========================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "role" not in st.session_state:
    st.session_state.role = None
if "username" not in st.session_state:
    st.session_state.username = ""
if "valuation_history" not in st.session_state:
    st.session_state.valuation_history = []


# =========================================================
# 6. LOGIN SCREEN
# =========================================================
if not st.session_state.logged_in:
    st.markdown(
        "<h1 style='text-align:center;color:#172554;'>🚘 AutoValuate Pro</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align:center;color:#64748b;'>"
        "Machine Learning Powered Used Car Resale Valuation Platform"
        "</p>",
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 1.7, 1])
    with center:
        st.markdown("### Sign in to your account")
        user_tab, admin_tab = st.tabs(["👤 User Login", "🛠️ Admin Login"])

        with user_tab:
            username = st.text_input("Username", key="user_login_name")
            password = st.text_input(
                "Password", type="password", key="user_login_password"
            )
            if st.button("Login as User", use_container_width=True):
                if authenticate_user(username, password, "User"):
                    st.session_state.logged_in = True
                    st.session_state.role = "User"
                    st.session_state.username = username.strip()
                    st.rerun()
                else:
                    st.error("Invalid credentials or inactive user account.")

        with admin_tab:
            username = st.text_input("Admin username", key="admin_login_name")
            password = st.text_input(
                "Admin password", type="password", key="admin_login_password"
            )
            if st.button("Login as Admin", use_container_width=True):
                if authenticate_user(username, password, "Admin"):
                    st.session_state.logged_in = True
                    st.session_state.role = "Admin"
                    st.session_state.username = username.strip()
                    st.rerun()
                else:
                    st.error("Invalid credentials or inactive administrator account.")

        st.caption(
            "First-run demo credentials: User: user / user123 | "
            "Admin: admin / admin123. Change these credentials before deployment."
        )
    st.stop()


# =========================================================
# 7. LOAD APP DATA AFTER LOGIN
# =========================================================
try:
    df = load_data()
    model = load_model()
    DATA_ERROR = None
except Exception as error:
    df = pd.DataFrame()
    model = None
    DATA_ERROR = str(error)

target_p_col = get_price_column(df) if not df.empty else None

if DATA_ERROR:
    st.error(f"Application data could not be loaded: {DATA_ERROR}")
    st.info(
        "Keep the dataset CSV and car_model.pkl in the same folder as this "
        "Python file, then restart the application."
    )
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.role = None
        st.session_state.username = ""
        st.rerun()
    st.stop()

all_brands = sorted(
    brand for brand in df["brand"].dropna().astype(str).unique()
    if brand.strip().lower() not in {"unknown", "nan", "none", "", "null"}
)
if not all_brands:
    st.error("No valid vehicle brands were found in the dataset.")
    st.stop()

default_brand_index = next(
    (index for index, brand in enumerate(all_brands)
     if "maruti" in brand.lower()),
    0
)


# =========================================================
# 8. SIDEBAR AND ROLE-BASED NAVIGATION
# =========================================================
st.sidebar.title("🚘 AutoValuate Pro")
st.sidebar.caption("Used Car Resale Valuation Engine")
st.sidebar.markdown(f"**Signed in:** {st.session_state.username}")
st.sidebar.markdown(f"**Role:** {st.session_state.role}")

if st.sidebar.button("🚪 Logout", use_container_width=True):
    st.session_state.logged_in = False
    st.session_state.role = None
    st.session_state.username = ""
    st.session_state.valuation_history = []
    st.rerun()

st.sidebar.divider()

if st.session_state.role == "Admin":
    st.sidebar.subheader("Administrator")
    nav_choice = st.sidebar.radio(
        "Admin Navigation",
        [
            "📊 Dashboard Overview",
            "📁 Manage Dataset Records",
            "📈 Model Performance Metrics",
            "👥 User Management",
            "🕘 Activity Logs",
            "🧠 Model Training & Management",
            "📑 Reports & Analytics",
            "⚙️ System Status",
            "🔧 Settings"
        ]
    )
else:
    st.sidebar.subheader("User Portal")
    nav_choice = st.sidebar.radio(
        "Navigation Menu",
        [
            "📊 Market Dashboard",
            "🎯 Single Used Vehicle Valuation",
            "📈 Price Trend Analysis (1995-2026)",
            "🚗 Model Comparison"
        ]
    )

st.sidebar.divider()
st.sidebar.caption("© 2026 AutoValuate Pro | GTU Engineering Project")


# =========================================================
# 9. ADMIN PANEL
# =========================================================
if st.session_state.role == "Admin":

    # -----------------------------------------------------
    # ADMIN: DASHBOARD OVERVIEW
    # -----------------------------------------------------
    if nav_choice == "📊 Dashboard Overview":
        st.title("Admin Dashboard")
        st.markdown("""
        <div class="dashboard-hero">
            <h2>Welcome to AutoValuate Pro 👋</h2>
            <p>Monitor vehicle data, resale-market analytics, user accounts and
            machine-learning operations from one central dashboard.</p>
        </div>
        """, unsafe_allow_html=True)

        price_data = numeric_column(df, target_p_col).dropna()
        users = load_auth_users()
        active_users = sum(1 for account in users if account.get("active", True))
        active_admins = sum(
            1 for account in users
            if account.get("active", True) and account.get("role") == "Admin"
        )

        st.markdown('<div class="section-heading">Platform Overview</div>',
                    unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset Records", f"{len(df):,}")
        c2.metric("Available Brands", f"{df['brand'].nunique():,}")
        c3.metric(
            "Average Resale Price",
            f"₹{price_data.mean():,.0f}" if not price_data.empty else "N/A"
        )
        c4.metric("Active Accounts", f"{active_users:,}")

        st.divider()
        st.markdown('<div class="section-heading">Market Analytics</div>',
                    unsafe_allow_html=True)

        chart_left, chart_right = st.columns(2)

        with chart_left:
            brand_counts = (
                df["brand"].value_counts().head(10)
                .rename_axis("Brand").reset_index(name="Records")
            )
            figure = px.bar(
                brand_counts, x="Brand", y="Records",
                title="Top 10 Brands by Dataset Records",
                color="Records", color_continuous_scale="Blues",
                template="plotly_white"
            )
            figure.update_layout(showlegend=False, margin=dict(t=55, b=20))
            st.plotly_chart(figure, use_container_width=True)

        with chart_right:
            if "fuel" in df.columns:
                fuel_counts = (
                    df["fuel"].fillna("Unknown").value_counts()
                    .rename_axis("Fuel").reset_index(name="Records")
                )
                figure = px.pie(
                    fuel_counts, names="Fuel", values="Records",
                    hole=0.55, title="Fuel Type Distribution",
                    template="plotly_white"
                )
                st.plotly_chart(figure, use_container_width=True)

        chart_left, chart_right = st.columns(2)
        with chart_left:
            if target_p_col:
                chart_data = df[["brand"]].copy()
                chart_data["price"] = numeric_column(df, target_p_col)
                brand_prices = (
                    chart_data.groupby("brand")["price"].mean()
                    .dropna().sort_values(ascending=False).head(10)
                    .reset_index()
                )
                figure = px.bar(
                    brand_prices, x="brand", y="price",
                    title="Average Resale Price by Brand",
                    labels={"brand": "Brand", "price": "Average Price (₹)"},
                    template="plotly_white"
                )
                st.plotly_chart(figure, use_container_width=True)

        with chart_right:
            if "year" in df.columns:
                year_counts = (
                    numeric_column(df, "year").dropna().astype(int)
                    .value_counts().sort_index()
                    .rename_axis("Year").reset_index(name="Records")
                )
                figure = px.line(
                    year_counts, x="Year", y="Records", markers=True,
                    title="Vehicle Manufacturing Year Distribution",
                    template="plotly_white"
                )
                st.plotly_chart(figure, use_container_width=True)

        st.divider()
        st.markdown('<div class="section-heading">System Overview</div>',
                    unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        s1.metric("ML Model", type(model).__name__)
        s2.metric("Active Administrators", active_admins)
        s3.metric("Dataset Status", "Available" if not df.empty else "Empty")

        st.markdown('<div class="section-heading">Recent Admin Activities</div>',
                    unsafe_allow_html=True)
        logs = read_activity_logs()
        if not logs.empty:
            st.dataframe(
                logs.tail(5).iloc[::-1],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No admin activities recorded yet.")

    # -----------------------------------------------------
    # ADMIN: DATASET MANAGEMENT
    # -----------------------------------------------------
    elif nav_choice == "📁 Manage Dataset Records":
        st.title("📁 Manage Dataset Records")
        st.caption(
            "Browse, filter, add, edit, delete, import and export vehicle records."
        )

        tabs = st.tabs([
            "🔎 Browse & Filter", "➕ Add Record", "✏️ Edit Record",
            "🗑️ Delete Record", "⬆️ Import CSV", "⬇️ Export CSV"
        ])

        with tabs[0]:
            view = df.copy()
            search_term = st.text_input("Search vehicle records")
            col1, col2, col3 = st.columns(3)

            brand_filter = col1.multiselect(
                "Brand", sorted(view["brand"].dropna().astype(str).unique())
            )
            fuel_options = (
                sorted(view["fuel"].dropna().astype(str).unique())
                if "fuel" in view.columns else []
            )
            fuel_filter = col2.multiselect("Fuel type", fuel_options)

            transmission_options = (
                sorted(view["transmission"].dropna().astype(str).unique())
                if "transmission" in view.columns else []
            )
            transmission_filter = col3.multiselect(
                "Transmission", transmission_options
            )

            if search_term:
                mask = view.astype(str).apply(
                    lambda column: column.str.contains(
                        search_term, case=False, na=False
                    )
                ).any(axis=1)
                view = view[mask]

            if brand_filter:
                view = view[view["brand"].isin(brand_filter)]
            if fuel_filter:
                view = view[view["fuel"].isin(fuel_filter)]
            if transmission_filter:
                view = view[view["transmission"].isin(transmission_filter)]

            st.caption(f"Showing {len(view):,} of {len(df):,} records")
            st.dataframe(view, use_container_width=True, hide_index=True)

        with tabs[1]:
            st.subheader("Add a vehicle to the dataset")
            with st.form("admin_add_car_form"):
                col1, col2, col3 = st.columns(3)
                brand = col1.text_input("Brand", "Toyota")
                model_name = col1.text_input("Model", "Fortuner")
                year = col1.number_input(
                    "Manufacturing year", 1995, CURRENT_YEAR, min(CURRENT_YEAR, 2022)
                )
                price = col2.number_input(
                    "Selling price (₹)", min_value=0.0,
                    value=1_500_000.0, step=10_000.0
                )
                km = col2.number_input("KM driven", min_value=0, value=30_000)
                fuel = col2.selectbox(
                    "Fuel", ["Petrol", "Diesel", "CNG", "LPG", "Electric", "Hybrid"]
                )
                seller = col3.selectbox(
                    "Seller type", ["Individual", "Dealer", "Trustmark Dealer"]
                )
                transmission = col3.selectbox(
                    "Transmission", ["Manual", "Automatic"]
                )
                owner = col3.selectbox("Owner", CUSTOM_OWNER_ORDER)
                mileage = col1.number_input(
                    "Mileage (kmpl)", min_value=0.0, value=18.0
                )
                engine = col2.number_input(
                    "Engine (CC)", min_value=0.0, value=1497.0
                )
                power = col3.number_input(
                    "Max power (bhp)", min_value=0.0, value=113.0
                )
                seats = col3.number_input(
                    "Seats", min_value=1, max_value=15, value=5
                )

                if st.form_submit_button("Save new record"):
                    if not brand.strip() or not model_name.strip():
                        st.error("Brand and model are required.")
                    else:
                        raw = pd.read_csv(DATASET_PATH)
                        entry = {
                            "name": f"{brand.strip()} {model_name.strip()}",
                            "year": year,
                            "selling_price": price,
                            "km_driven": km,
                            "fuel": fuel,
                            "seller_type": seller,
                            "transmission": transmission,
                            "owner": owner,
                            "mileage": f"{mileage} kmpl",
                            "engine": f"{engine} CC",
                            "max_power": f"{power} bhp",
                            "seats": seats,
                            "brand": brand.strip(),
                            "model": model_name.strip()
                        }
                        raw = pd.concat(
                            [raw, pd.DataFrame([entry])], ignore_index=True
                        )
                        raw.to_csv(DATASET_PATH, index=False)
                        st.cache_data.clear()
                        admin_log("Dataset record added", entry["name"])
                        st.success("Record added successfully.")
                        st.rerun()

        with tabs[2]:
            if df.empty:
                st.warning("No records available to edit.")
            else:
                row_index = st.number_input(
                    "Dataset row index", 0, len(df) - 1, 0, key="edit_row_index"
                )
                selected_row = df.iloc[int(row_index)]
                st.write(f"Selected vehicle: **{selected_row.get('name', 'Unknown')}**")

                current_price = numeric_column(
                    pd.DataFrame([selected_row]), "selling_price"
                ).fillna(0).iloc[0]
                current_km = numeric_column(
                    pd.DataFrame([selected_row]), "km_driven"
                ).fillna(0).iloc[0]

                with st.form("admin_edit_car_form"):
                    new_price = st.number_input(
                        "Selling price (₹)", min_value=0.0,
                        value=float(current_price)
                    )
                    new_km = st.number_input(
                        "KM driven", min_value=0, value=int(current_km)
                    )
                    new_owner = st.text_input(
                        "Owner type", str(selected_row.get("owner", "First Owner"))
                    )

                    if st.form_submit_button("Save changes"):
                        raw = pd.read_csv(DATASET_PATH)
                        raw.at[int(row_index), "selling_price"] = new_price
                        raw.at[int(row_index), "km_driven"] = new_km
                        raw.at[int(row_index), "owner"] = new_owner
                        raw.to_csv(DATASET_PATH, index=False)
                        st.cache_data.clear()
                        admin_log(
                            "Dataset record updated",
                            f"Row {row_index}: {selected_row.get('name', '')}"
                        )
                        st.success("Record updated successfully.")
                        st.rerun()

        with tabs[3]:
            if df.empty:
                st.warning("No records available to delete.")
            else:
                row_index = st.number_input(
                    "Row index to delete", 0, len(df) - 1, 0,
                    key="delete_row_index"
                )
                selected_row = df.iloc[int(row_index)]
                st.warning(
                    f"You are about to delete row {row_index}: "
                    f"{selected_row.get('name', 'Unknown')}"
                )
                confirm = st.checkbox(
                    "I understand this permanently removes the selected CSV row."
                )
                if st.button("Confirm delete", disabled=not confirm):
                    raw = pd.read_csv(DATASET_PATH)
                    raw = raw.drop(index=int(row_index)).reset_index(drop=True)
                    raw.to_csv(DATASET_PATH, index=False)
                    st.cache_data.clear()
                    admin_log(
                        "Dataset record deleted",
                        f"Row {row_index}: {selected_row.get('name', '')}"
                    )
                    st.success("Record deleted.")
                    st.rerun()

        with tabs[4]:
            uploaded = st.file_uploader(
                "Upload CSV file", type=["csv"], key="dataset_csv_upload"
            )
            import_mode = st.radio(
                "Import option",
                ["Append rows to existing dataset", "Replace existing dataset"],
                horizontal=True
            )
            if uploaded is not None:
                try:
                    incoming = pd.read_csv(uploaded)
                    st.write(f"Preview: {len(incoming):,} rows")
                    st.dataframe(incoming.head(10), use_container_width=True)
                    if st.button("Import dataset", type="primary"):
                        incoming.columns = incoming.columns.str.strip()
                        if import_mode.startswith("Append"):
                            raw = pd.read_csv(DATASET_PATH)
                            raw = pd.concat([raw, incoming], ignore_index=True)
                        else:
                            raw = incoming
                        raw.to_csv(DATASET_PATH, index=False)
                        st.cache_data.clear()
                        admin_log(
                            "CSV imported",
                            f"{len(incoming)} rows; {import_mode}"
                        )
                        st.success(
                            "CSV imported. Verify the column names before "
                            "using valuation or retraining."
                        )
                        st.rerun()
                except Exception as error:
                    st.error(f"Could not read CSV: {error}")

        with tabs[5]:
            st.download_button(
                "⬇️ Download current dataset (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="autovaluate_dataset.csv",
                mime="text/csv"
            )

    # -----------------------------------------------------
    # ADMIN: MODEL PERFORMANCE
    # -----------------------------------------------------
    elif nav_choice == "📈 Model Performance Metrics":
        st.title("📈 Model Performance Metrics")
        st.caption(
            "Metrics below are calculated using a reproducible Linear Regression "
            "baseline and a held-out 20% test split."
        )

        required = [
            "name", "year", "km_driven", "fuel", "seller_type",
            "transmission", "owner", "mileage", "engine", "max_power", "seats"
        ]

        try:
            if not target_p_col or not all(column in df.columns for column in required):
                raise ValueError("Required training columns are missing.")

            work = df[required + [target_p_col]].copy()
            for column in [
                "year", "km_driven", "mileage", "engine", "max_power",
                "seats", target_p_col
            ]:
                work[column] = numeric_column(work, column)

            work = work.dropna(subset=required + [target_p_col])
            if len(work) < 20:
                raise ValueError("At least 20 complete records are required.")

            features = work[required].copy()
            for column in [
                "name", "fuel", "seller_type", "transmission", "owner"
            ]:
                features[column] = features[column].astype(str)

            features = pd.get_dummies(features, drop_first=True)
            target = work[target_p_col]

            x_train, x_test, y_train, y_test = train_test_split(
                features, target, test_size=0.2, random_state=42
            )
            evaluator = LinearRegression()
            evaluator.fit(x_train, y_train)
            predicted = evaluator.predict(x_test)

            r2 = r2_score(y_test, predicted)
            mae = mean_absolute_error(y_test, predicted)
            rmse = float(np.sqrt(mean_squared_error(y_test, predicted)))

            a, b, c = st.columns(3)
            a.metric("R² Score", f"{r2:.4f}")
            b.metric("Mean Absolute Error", f"₹{mae:,.0f}")
            c.metric("Root Mean Squared Error", f"₹{rmse:,.0f}")

            st.write(
                f"Training records: **{len(x_train):,}** | "
                f"Testing records: **{len(x_test):,}**"
            )

            comparison = pd.DataFrame({
                "Actual price (₹)": y_test.values,
                "Predicted price (₹)": predicted
            })
            figure = px.scatter(
                comparison, x="Actual price (₹)", y="Predicted price (₹)",
                title="Actual vs Predicted Resale Price", opacity=0.55,
                template="plotly_white"
            )
            st.plotly_chart(figure, use_container_width=True)

            errors = comparison["Actual price (₹)"] - comparison["Predicted price (₹)"]
            figure = px.histogram(
                x=errors, nbins=30,
                title="Prediction Error Distribution",
                labels={"x": "Actual minus predicted (₹)"},
                template="plotly_white"
            )
            st.plotly_chart(figure, use_container_width=True)

            st.info(
                "These are evaluation results for a freshly fitted baseline. "
                "They are not historical scores for the stored car_model.pkl."
            )
        except Exception as error:
            st.error(f"Model evaluation is unavailable: {error}")

    # -----------------------------------------------------
    # ADMIN: USER MANAGEMENT
    # -----------------------------------------------------
    elif nav_choice == "👥 User Management":
        st.title("👥 User Management")
        st.caption(
            "Create accounts and activate or deactivate user access. "
            "New passwords are stored using PBKDF2."
        )

        users = load_auth_users()
        display_users = [
            {
                "Username": account.get("username"),
                "Role": account.get("role"),
                "Status": "Active" if account.get("active", True) else "Inactive"
            }
            for account in users
        ]
        st.dataframe(
            pd.DataFrame(display_users),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Create account")
        with st.form("create_account_form"):
            new_username = st.text_input("Username")
            new_password = st.text_input("Temporary password", type="password")
            new_role = st.selectbox("Role", ["User", "Admin"])

            if st.form_submit_button("Create account"):
                if not new_username.strip() or not new_password:
                    st.error("Username and password are required.")
                elif len(new_password) < 8:
                    st.error("Use a password with at least 8 characters.")
                elif any(
                    account.get("username", "").lower()
                    == new_username.strip().lower()
                    for account in users
                ):
                    st.error("That username already exists.")
                else:
                    users.append({
                        "username": new_username.strip(),
                        "password_hash": password_hash(new_password),
                        "role": new_role,
                        "active": True
                    })
                    save_auth_users(users)
                    admin_log(
                        "User account created",
                        f"{new_username.strip()} ({new_role})"
                    )
                    st.success("Account created successfully.")
                    st.rerun()

        st.subheader("Activate / deactivate account")
        editable_accounts = [
            account for account in users
            if account.get("username") != "admin"
        ]

        if editable_accounts:
            selected_username = st.selectbox(
                "Select account",
                [account["username"] for account in editable_accounts]
            )
            selected_account = next(
                account for account in users
                if account["username"] == selected_username
            )
            new_status = st.toggle(
                "Account active",
                value=bool(selected_account.get("active", True)),
                key=f"active_{selected_username}"
            )
            if st.button("Save account status"):
                selected_account["active"] = new_status
                save_auth_users(users)
                admin_log(
                    "User status changed",
                    f"{selected_username}: active={new_status}"
                )
                st.success("Account status saved.")
                st.rerun()
        else:
            st.info("No additional accounts have been created.")

    # -----------------------------------------------------
    # ADMIN: ACTIVITY LOGS
    # -----------------------------------------------------
    elif nav_choice == "🕘 Activity Logs":
        st.title("🕘 Admin Activity Logs")
        logs = read_activity_logs()

        if logs.empty:
            st.info("No activity recorded yet.")
        else:
            actions = sorted(logs["action"].dropna().unique())
            selected_actions = st.multiselect("Filter actions", actions)
            shown = (
                logs[logs["action"].isin(selected_actions)]
                if selected_actions else logs
            )
            shown = shown.sort_values("timestamp", ascending=False)
            st.dataframe(shown, use_container_width=True, hide_index=True)
            st.download_button(
                "Download activity log CSV",
                shown.to_csv(index=False).encode("utf-8"),
                "autovaluate_activity_logs.csv",
                "text/csv"
            )

    # -----------------------------------------------------
    # ADMIN: MODEL TRAINING
    # -----------------------------------------------------
    elif nav_choice == "🧠 Model Training & Management":
        st.title("🧠 Model Training & Management")
        st.write(f"**Loaded model file:** `{os.path.basename(MODEL_PATH)}`")
        st.write(f"**Current model type:** `{type(model).__name__}`")

        st.warning(
            "Retraining replaces car_model.pkl. A backup is created first. "
            "The new model is trained using the current CSV dataset."
        )

        if st.button("🔄 Retrain Linear Regression Model", type="primary"):
            try:
                required = [
                    "name", "year", "km_driven", "fuel", "seller_type",
                    "transmission", "owner", "mileage", "engine", "max_power", "seats"
                ]
                if not target_p_col:
                    raise ValueError("No selling-price target column was found.")

                work = df[required + [target_p_col]].copy()
                for column in [
                    "year", "km_driven", "mileage", "engine",
                    "max_power", "seats", target_p_col
                ]:
                    work[column] = numeric_column(work, column)

                work = work.dropna(subset=required + [target_p_col])
                if len(work) < 20:
                    raise ValueError("At least 20 complete records are required.")

                features = work[required].copy()
                for column in [
                    "name", "fuel", "seller_type", "transmission", "owner"
                ]:
                    features[column] = features[column].astype(str)

                features = pd.get_dummies(features, drop_first=True)
                target = work[target_p_col]

                x_train, x_test, y_train, y_test = train_test_split(
                    features, target, test_size=0.2, random_state=42
                )
                trained_model = LinearRegression()
                trained_model.fit(x_train, y_train)
                predicted = trained_model.predict(x_test)

                if os.path.exists(MODEL_PATH):
                    shutil.copy2(MODEL_PATH, MODEL_PATH + ".backup")

                with open(MODEL_PATH, "wb") as file:
                    pickle.dump(trained_model, file)

                st.cache_resource.clear()
                admin_log(
                    "ML model retrained",
                    f"LinearRegression; R2={r2_score(y_test, predicted):.4f}; "
                    f"train={len(x_train)}; test={len(x_test)}"
                )
                st.success("Model retrained and saved successfully.")
                a, b = st.columns(2)
                a.metric("Test R²", f"{r2_score(y_test, predicted):.4f}")
                b.metric(
                    "Test MAE",
                    f"₹{mean_absolute_error(y_test, predicted):,.0f}"
                )
                st.rerun()

            except Exception as error:
                st.error(f"Training failed: {error}")

        backup_path = MODEL_PATH + ".backup"
        if os.path.exists(backup_path):
            with open(backup_path, "rb") as file:
                backup_bytes = file.read()
            st.download_button(
                "Download previous model backup",
                backup_bytes,
                "car_model_previous_backup.pkl",
                "application/octet-stream"
            )

    # -----------------------------------------------------
    # ADMIN: REPORTS AND ANALYTICS
    # -----------------------------------------------------
    elif nav_choice == "📑 Reports & Analytics":
        st.title("📑 Reports & Analytics")
        price = (
            numeric_column(df, target_p_col)
            if target_p_col else pd.Series(dtype=float)
        )

        summary = pd.DataFrame({
            "Metric": [
                "Dataset records", "Unique brands",
                "Average selling price (INR)", "Median selling price (INR)",
                "Minimum selling price (INR)", "Maximum selling price (INR)"
            ],
            "Value": [
                len(df), df["brand"].nunique(),
                price.mean(), price.median(), price.min(), price.max()
            ]
        })

        st.subheader("Dataset summary")
        st.dataframe(summary, use_container_width=True, hide_index=True)

        st.download_button(
            "Download analytics summary (CSV)",
            summary.to_csv(index=False).encode("utf-8"),
            "autovaluate_analytics_summary.csv",
            "text/csv"
        )
        st.download_button(
            "Download full dataset report (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            "autovaluate_full_dataset_report.csv",
            "text/csv"
        )

        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            )
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet

            buffer = io.BytesIO()
            document = SimpleDocTemplate(buffer, pagesize=A4)
            styles = getSampleStyleSheet()

            elements = [
                Paragraph(
                    "AutoValuate Pro - Dataset Analytics Report",
                    styles["Title"]
                ),
                Spacer(1, 16),
                Paragraph(
                    f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')}",
                    styles["Normal"]
                ),
                Spacer(1, 12)
            ]

            table_data = [summary.columns.tolist()]
            for metric, value in summary.values:
                if isinstance(value, (int, float, np.integer, np.floating)):
                    formatted_value = (
                        f"{value:,.2f}" if pd.notna(value) else "N/A"
                    )
                else:
                    formatted_value = str(value)
                table_data.append([str(metric), formatted_value])

            report_table = Table(table_data, colWidths=[260, 220])
            report_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 8)
            ]))
            elements.append(report_table)
            document.build(elements)

            st.download_button(
                "Download PDF analytics report",
                buffer.getvalue(),
                "autovaluate_analytics_report.pdf",
                "application/pdf"
            )
        except ImportError:
            st.info(
                "Install reportlab to enable PDF export. CSV reports are available."
            )

    # -----------------------------------------------------
    # ADMIN: SYSTEM STATUS
    # -----------------------------------------------------
    elif nav_choice == "⚙️ System Status":
        st.title("⚙️ System Status & Health")
        checks = []

        for label, path in [
            ("Dataset CSV", DATASET_PATH),
            ("Primary ML model", MODEL_PATH)
        ]:
            exists = os.path.exists(path)
            checks.append({
                "Component": label,
                "Status": "Online" if exists else "Missing",
                "Details": (
                    f"{os.path.getsize(path):,} bytes"
                    if exists else "File not found"
                )
            })

        checks.extend([
            {
                "Component": "Streamlit application",
                "Status": "Online",
                "Details": f"Python {platform.python_version()}"
            },
            {
                "Component": "Dataset loaded",
                "Status": "Online" if not df.empty else "Warning",
                "Details": f"{len(df):,} records loaded"
            },
            {
                "Component": "ML model loaded",
                "Status": "Online" if model is not None else "Warning",
                "Details": type(model).__name__ if model is not None else "Unavailable"
            }
        ])

        st.dataframe(
            pd.DataFrame(checks),
            use_container_width=True,
            hide_index=True
        )
        st.metric(
            "Last page check",
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )
        st.caption(
            "These checks inspect local application files and loaded objects."
        )

    # -----------------------------------------------------
    # ADMIN: SETTINGS
    # -----------------------------------------------------
    elif nav_choice == "🔧 Settings":
        st.title("🔧 Application Settings")

        default_settings = {
            "currency": "INR (₹)",
            "rows_per_page": 25,
            "show_welcome": True
        }

        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as file:
                settings = json.load(file)
        except (OSError, json.JSONDecodeError):
            settings = default_settings.copy()

        currencies = ["INR (₹)", "USD ($)", "EUR (€)"]
        row_options = [10, 25, 50, 100]

        with st.form("admin_settings_form"):
            currency = st.selectbox(
                "Display currency",
                currencies,
                index=(
                    currencies.index(settings.get("currency", "INR (₹)"))
                    if settings.get("currency", "INR (₹)") in currencies else 0
                )
            )
            rows = st.selectbox(
                "Preferred table rows",
                row_options,
                index=(
                    row_options.index(settings.get("rows_per_page", 25))
                    if settings.get("rows_per_page", 25) in row_options else 1
                )
            )
            welcome = st.checkbox(
                "Show admin welcome message",
                value=bool(settings.get("show_welcome", True))
            )

            if st.form_submit_button("Save settings"):
                new_settings = {
                    "currency": currency,
                    "rows_per_page": rows,
                    "show_welcome": welcome
                }
                with open(SETTINGS_PATH, "w", encoding="utf-8") as file:
                    json.dump(new_settings, file, indent=2)
                admin_log(
                    "Application settings updated",
                    f"currency={currency}; rows={rows}; welcome={welcome}"
                )
                st.success("Settings saved.")

        st.caption(
            "Settings are stored locally. Currency is currently a saved display "
            "preference; model predictions remain in INR."
        )


# =========================================================
# 10. USER PANEL
# =========================================================
else:

    # -----------------------------------------------------
    # USER: MARKET DASHBOARD
    # -----------------------------------------------------
    if nav_choice == "📊 Market Dashboard":
        st.title("🚘 Used Car Resale Valuation Platform")
        st.markdown(
            "##### Machine Learning Powered Vehicle Valuation & Market Intelligence"
        )

        price_values = (
            numeric_column(df, target_p_col).dropna()
            if target_p_col else pd.Series(dtype=float)
        )
        average_price = price_values.mean() if not price_values.empty else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Used Cars Dataset", f"{len(df):,} Units")
        c2.metric("Car Brands", f"{len(all_brands)} Brands")
        c3.metric(
            "Data Span",
            f"{int(numeric_column(df, 'year').min())} - "
            f"{int(numeric_column(df, 'year').max())}"
            if "year" in df.columns and numeric_column(df, "year").notna().any()
            else "N/A"
        )
        c4.metric("Average Resale Price", f"₹{average_price:,.0f}")

        st.divider()
        st.subheader("📊 Market Resale Valuation Analytics")

        if target_p_col:
            chart_left, chart_right = st.columns(2)

            with chart_left:
                chart_data = df[["brand"]].copy()
                chart_data["price"] = numeric_column(df, target_p_col)
                brand_average = (
                    chart_data.groupby("brand")["price"].mean()
                    .dropna().sort_values(ascending=False).head(10)
                    .reset_index()
                )
                figure = px.bar(
                    brand_average, x="brand", y="price",
                    title="Top 10 Brands by Average Resale Value",
                    labels={"brand": "Brand", "price": "Average Resale Price (₹)"},
                    color="price", color_continuous_scale="Blues",
                    template="plotly_white"
                )
                st.plotly_chart(figure, use_container_width=True)

            with chart_right:
                trend_data = df[["year"]].copy()
                trend_data["price"] = numeric_column(df, target_p_col)
                trend_data = (
                    trend_data.dropna()
                    .groupby("year")["price"].mean()
                    .reset_index()
                )
                figure = px.line(
                    trend_data, x="year", y="price", markers=True,
                    title="Used Car Market Resale Price Trend",
                    labels={"year": "Manufacturing Year", "price": "Average Price (₹)"},
                    template="plotly_white"
                )
                st.plotly_chart(figure, use_container_width=True)

        st.divider()
        st.subheader("📜 Recent Resale Valuation History")
        st.caption("Your recent valuations in this active session.")

        if not st.session_state.valuation_history:
            st.info(
                "No prediction history yet. Open Single Used Vehicle Valuation "
                "to calculate a resale price."
            )
        else:
            history_df = pd.DataFrame(st.session_state.valuation_history)
            st.dataframe(history_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download my valuation history",
                history_df.to_csv(index=False).encode("utf-8"),
                "my_valuation_history.csv",
                "text/csv"
            )
            if st.button("🗑️ Clear History"):
                st.session_state.valuation_history = []
                st.rerun()

    # -----------------------------------------------------
    # USER: SINGLE VEHICLE VALUATION
    # -----------------------------------------------------
    elif nav_choice == "🎯 Single Used Vehicle Valuation":
        st.title("🎯 Used Vehicle Resale Valuation")
        st.caption(
            "Enter the vehicle details to estimate its resale value using "
            "the machine-learning model."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            selected_brand = st.selectbox(
                "Select Brand", all_brands,
                index=default_brand_index, key="valuation_brand"
            )
            available_models = clean_model_names(
                df[df["brand"] == selected_brand]["clean_model"].unique()
            )
            if not available_models:
                st.warning("No models are available for this brand.")
                st.stop()

            selected_model = st.selectbox(
                "Select Model", available_models, key="valuation_model"
            )
            year = st.slider(
                "Manufacturing Year", 1995, CURRENT_YEAR,
                min(1995, CURRENT_YEAR), key="valuation_year"
            )
            kms_driven = st.slider(
                "Total Kilometers Driven", 0, 500_000, 0,
                step=1000, key="valuation_km"
            )

        with col2:
            fuel_values = (
                sorted(df["fuel"].dropna().astype(str).unique())
                if "fuel" in df.columns else ["Petrol", "Diesel", "CNG"]
            )
            seller_values = (
                sorted(df["seller_type"].dropna().astype(str).unique())
                if "seller_type" in df.columns else ["Individual", "Dealer"]
            )
            transmission_values = (
                sorted(df["transmission"].dropna().astype(str).unique())
                if "transmission" in df.columns else ["Manual", "Automatic"]
            )

            fuel_type = st.selectbox("Fuel Type", fuel_values)
            seller_type = st.selectbox("Seller Type", seller_values)
            transmission = st.selectbox("Transmission", transmission_values)
            owner = st.selectbox("Owner Type", CUSTOM_OWNER_ORDER)

        with col3:
            mileage = st.slider(
                "Mileage (kmpl)", 5, 50, 18, key="valuation_mileage"
            )
            engine = st.slider(
                "Engine Capacity (CC)", 600, 5000, 1200,
                step=50, key="valuation_engine"
            )
            max_power = st.slider(
                "Max Power (bhp)", 0, 300, 85,
                key="valuation_power"
            )
            seats = st.slider(
                "Seating Capacity", 4, 10, 5,
                key="valuation_seats"
            )

        if st.button("🔍 Get Market Valuation", use_container_width=True):
            try:
                input_row = prepare_input_for_model(
                    selected_model, year, kms_driven, fuel_type,
                    seller_type, transmission, owner, mileage,
                    engine, max_power, seats, df, model
                )
                predicted_price = get_prediction(
                    input_row, model, year, kms_driven
                )

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state.valuation_history.insert(0, {
                    "Timestamp": timestamp,
                    "Brand": selected_brand,
                    "Model": selected_model,
                    "Year": year,
                    "KMs Driven": f"{kms_driven:,} km",
                    "Fuel": fuel_type,
                    "Estimated Resale Value": f"₹ {predicted_price:,.0f}"
                })

                min_range = predicted_price * 0.95
                max_range = predicted_price * 1.05
                vehicle_age = max(0, CURRENT_YEAR - int(year))

                st.success("Vehicle valuation completed successfully!")
                st.markdown(f"""
                <div class="valuation-result">
                    <p>ESTIMATED RESALE MARKET VALUE</p>
                    <h1>₹ {predicted_price:,.0f}</h1>
                    <p>Machine Learning Based Price Prediction</p>
                </div>
                """, unsafe_allow_html=True)

                r1, r2, r3 = st.columns(3)
                r1.metric("Minimum Expected Price", f"₹ {min_range:,.0f}")
                r2.metric("Maximum Expected Price", f"₹ {max_range:,.0f}")
                r3.metric("Vehicle Age", f"{vehicle_age} Years")

                st.info(
                    "This is an estimated resale value. Actual selling prices "
                    "may vary based on vehicle condition, location, service "
                    "history and market demand."
                )

                valuation_report = pd.DataFrame([{
                    "Username": st.session_state.username,
                    "Brand": selected_brand,
                    "Model": selected_model,
                    "Manufacturing Year": year,
                    "Kilometers Driven": kms_driven,
                    "Fuel": fuel_type,
                    "Seller Type": seller_type,
                    "Transmission": transmission,
                    "Owner": owner,
                    "Estimated Price": round(predicted_price, 2),
                    "Minimum Price": round(min_range, 2),
                    "Maximum Price": round(max_range, 2),
                    "Generated At": timestamp
                }])

                st.download_button(
                    "⬇️ Download Valuation Report",
                    data=valuation_report.to_csv(index=False).encode("utf-8"),
                    file_name="vehicle_valuation_report.csv",
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Could not calculate valuation: {error}")

    # -----------------------------------------------------
    # USER: PRICE TREND ANALYSIS
    # -----------------------------------------------------
    elif nav_choice == "📈 Price Trend Analysis (1995-2026)":
        st.title("📈 Vehicle Model Resale Price Trend Analysis")

        if not target_p_col:
            st.warning("A selling-price column was not found in the dataset.")
            st.stop()

        trend_brand = st.selectbox(
            "Select Brand for Analysis",
            all_brands,
            index=default_brand_index,
            key="trend_brand"
        )

        brand_df = df[df["brand"] == trend_brand].copy()
        brand_models = clean_model_names(brand_df["clean_model"].unique())

        if not brand_models:
            st.warning(f"No models available for {trend_brand}.")
        else:
            selected_models = st.multiselect(
                "Select Models to Compare",
                brand_models,
                default=brand_models[:2],
                key="trend_models"
            )

            if selected_models:
                trend_rows = []

                for model_name in selected_models:
                    model_data = brand_df[
                        brand_df["clean_model"].str.lower().str.strip()
                        == model_name.lower().strip()
                    ].copy()

                    if model_data.empty:
                        continue

                    default_fuel = (
                        model_data["fuel"].mode().iloc[0]
                        if "fuel" in model_data.columns
                        and not model_data["fuel"].dropna().empty else "Petrol"
                    )
                    default_transmission = (
                        model_data["transmission"].mode().iloc[0]
                        if "transmission" in model_data.columns
                        and not model_data["transmission"].dropna().empty
                        else "Manual"
                    )
                    default_seller = (
                        model_data["seller_type"].mode().iloc[0]
                        if "seller_type" in model_data.columns
                        and not model_data["seller_type"].dropna().empty
                        else "Individual"
                    )
                    default_owner = (
                        model_data["owner"].mode().iloc[0]
                        if "owner" in model_data.columns
                        and not model_data["owner"].dropna().empty
                        else "First Owner"
                    )

                    default_mileage = safe_median(
                        model_data["mileage"], 18.0
                    ) if "mileage" in model_data.columns else 18.0
                    default_engine = safe_median(
                        model_data["engine"], 1200.0
                    ) if "engine" in model_data.columns else 1200.0
                    default_power = safe_median(
                        model_data["max_power"], 85.0
                    ) if "max_power" in model_data.columns else 85.0
                    default_seats = safe_median(
                        model_data["seats"], 5.0
                    ) if "seats" in model_data.columns else 5.0

                    previous_price = None

                    for selected_year in range(1995, CURRENT_YEAR + 1):
                        year_rows = model_data[
                            numeric_column(model_data, "year") == selected_year
                        ]
                        existing_price = (
                            numeric_column(year_rows, target_p_col).mean()
                            if not year_rows.empty else np.nan
                        )

                        if pd.notna(existing_price) and existing_price > 0:
                            value = float(existing_price)
                            source_label = "Dataset average"
                        else:
                            estimated_km = max(
                                5000, (CURRENT_YEAR - selected_year) * 8000
                            )
                            input_row = prepare_input_for_model(
                                model_name, selected_year, estimated_km,
                                default_fuel, default_seller,
                                default_transmission, default_owner,
                                default_mileage, default_engine,
                                default_power, default_seats, df, model
                            )
                            value = max(
                                15_000.0,
                                get_prediction(
                                    input_row, model, selected_year, estimated_km
                                )
                            )
                            source_label = "Model estimate"

                        if previous_price and previous_price > 0:
                            change_amount = value - previous_price
                            growth_percent = (
                                (change_amount / previous_price) * 100
                            )
                        else:
                            change_amount = 0.0
                            growth_percent = 0.0

                        previous_price = value
                        trend_rows.append({
                            "Model": model_name,
                            "Year": selected_year,
                            "Average Resale Price (₹)": round(value, 2),
                            "Price Change (₹)": round(change_amount, 2),
                            "Increment (%)": round(growth_percent, 2),
                            "Price Source": source_label
                        })

                if trend_rows:
                    trend_df = pd.DataFrame(trend_rows)

                    st.subheader("📈 Year-wise Price Trend")
                    figure = px.line(
                        trend_df,
                        x="Year",
                        y="Average Resale Price (₹)",
                        color="Model",
                        markers=True,
                        template="plotly_white"
                    )
                    figure.update_layout(
                        xaxis_dtick=2,
                        hovermode="x unified"
                    )
                    st.plotly_chart(figure, use_container_width=True)

                    st.subheader("📊 Year-wise Price Comparison")
                    figure = px.bar(
                        trend_df,
                        x="Year",
                        y="Average Resale Price (₹)",
                        color="Model",
                        barmode="group",
                        template="plotly_white"
                    )
                    figure.update_layout(xaxis_dtick=2, hovermode="x unified")
                    st.plotly_chart(figure, use_container_width=True)

                    st.subheader("📋 Year-wise Price & Growth Data")
                    display_df = trend_df.copy()
                    display_df["Price (₹)"] = display_df[
                        "Average Resale Price (₹)"
                    ].apply(lambda value: f"₹ {value:,.2f}")
                    display_df["Yearly Increase (₹)"] = display_df[
                        "Price Change (₹)"
                    ].apply(
                        lambda value: (
                            f"+₹ {value:,.2f}" if value > 0
                            else f"-₹ {abs(value):,.2f}" if value < 0
                            else "Base Year"
                        )
                    )
                    display_df["Yearly Growth (%)"] = display_df[
                        "Increment (%)"
                    ].apply(
                        lambda value: (
                            f"+{value:.2f}%" if value > 0
                            else f"{value:.2f}%" if value < 0
                            else "Base Year"
                        )
                    )

                    final_table = display_df[[
                        "Model", "Year", "Price (₹)",
                        "Yearly Increase (₹)", "Yearly Growth (%)",
                        "Price Source"
                    ]]
                    st.dataframe(
                        final_table, use_container_width=True, hide_index=True
                    )
                    st.download_button(
                        "Download price trend report",
                        trend_df.to_csv(index=False).encode("utf-8"),
                        "autovaluate_price_trends.csv",
                        "text/csv"
                    )
                else:
                    st.warning("No trend data available for selected models.")

    # -----------------------------------------------------
    # USER: MODEL COMPARISON
    # -----------------------------------------------------
    elif nav_choice == "🚗 Model Comparison":
        st.title("⚖️ Side-by-Side Resale Price Comparison")
        st.caption(
            "Compare two vehicles using the same ML model and common default "
            "vehicle specifications."
        )

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("🚗 Car 1")
            brand_1 = st.selectbox(
                "Brand 1", all_brands,
                index=default_brand_index, key="compare_brand_1"
            )
            models_1 = clean_model_names(
                df[df["brand"] == brand_1]["clean_model"].unique()
            )
            model_1 = st.selectbox("Model 1", models_1, key="compare_model_1")
            year_1 = st.slider(
                "Year 1", 1995, CURRENT_YEAR, 2018, key="compare_year_1"
            )
            km_1 = st.slider(
                "KMs Driven 1", 0, 300_000, 30_000,
                step=1000, key="compare_km_1"
            )

        with col_b:
            st.subheader("🚘 Car 2")
            brand_2 = st.selectbox(
                "Brand 2", all_brands,
                index=default_brand_index, key="compare_brand_2"
            )
            models_2 = clean_model_names(
                df[df["brand"] == brand_2]["clean_model"].unique()
            )
            model_2 = st.selectbox("Model 2", models_2, key="compare_model_2")
            year_2 = st.slider(
                "Year 2", 1995, CURRENT_YEAR, 2020, key="compare_year_2"
            )
            km_2 = st.slider(
                "KMs Driven 2", 0, 300_000, 20_000,
                step=1000, key="compare_km_2"
            )

        if st.button("📈 Compare Valuation", use_container_width=True):
            try:
                input_1 = prepare_input_for_model(
                    model_1, year_1, km_1, "Diesel", "Individual",
                    "Manual", "First Owner", 18.0, 1248, 83.0, 5, df, model
                )
                input_2 = prepare_input_for_model(
                    model_2, year_2, km_2, "Petrol", "Individual",
                    "Automatic", "First Owner", 19.0, 1498, 103.0, 5, df, model
                )

                price_1 = get_prediction(input_1, model, year_1, km_1)
                price_2 = get_prediction(input_2, model, year_2, km_2)
                difference = abs(price_1 - price_2)

                if price_1 > price_2:
                    delta_1 = f"+{((price_1-price_2)/price_2)*100:.1f}% Higher" if price_2 else "Higher"
                    delta_2 = f"-{((price_1-price_2)/price_1)*100:.1f}% Lower"
                    winner = f"Car 1 ({brand_1} {model_1})"
                elif price_2 > price_1:
                    delta_1 = f"-{((price_2-price_1)/price_2)*100:.1f}% Lower"
                    delta_2 = f"+{((price_2-price_1)/price_1)*100:.1f}% Higher" if price_1 else "Higher"
                    winner = f"Car 2 ({brand_2} {model_2})"
                else:
                    delta_1 = "Equal Value"
                    delta_2 = "Equal Value"
                    winner = "Both vehicles have equal estimated value"

                st.divider()
                result_1, result_2, result_3 = st.columns(3)
                result_1.metric(
                    f"{brand_1} {model_1} ({year_1})",
                    f"₹ {price_1:,.0f}",
                    delta=delta_1
                )
                result_2.metric(
                    f"{brand_2} {model_2} ({year_2})",
                    f"₹ {price_2:,.0f}",
                    delta=delta_2
                )
                result_3.metric("Price Difference", f"₹ {difference:,.0f}")

                st.success(f"🏆 Higher estimated resale valuation: **{winner}**")

                comparison_chart = pd.DataFrame({
                    "Vehicle": [
                        f"{brand_1} {model_1}",
                        f"{brand_2} {model_2}"
                    ],
                    "Estimated Price (₹)": [price_1, price_2]
                })
                figure = px.bar(
                    comparison_chart,
                    x="Vehicle",
                    y="Estimated Price (₹)",
                    title="Estimated Resale Price Comparison",
                    text_auto=",.0f",
                    template="plotly_white"
                )
                st.plotly_chart(figure, use_container_width=True)

            except Exception as error:
                st.error(f"Could not compare vehicles: {error}")
