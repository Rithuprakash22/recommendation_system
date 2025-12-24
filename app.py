import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import datetime

# ==========================================
# 1. APP CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="ShopSense AI | Retail Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. ADVANCED CSS STYLING
# ==========================================
st.markdown("""
<style>
    /* Global Font & Reset */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: #1e293b;
    }

    /* Gradient Header */
    .hero-header {
        background: linear-gradient(135deg, #6366f1 0%, #3b82f6 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(59, 130, 246, 0.4);
    }
    .hero-title {
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 10px;
        font-weight: 400;
    }

    /* Product Card Styling */
    .product-card {
        background: white;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        padding: 0;
        transition: all 0.3s ease;
        height: 100%;
        overflow: hidden;
        position: relative;
    }
    .product-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04);
        border-color: #cbd5e1;
    }
    .card-img-placeholder {
        background: #f8fafc;
        height: 140px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-bottom: 1px solid #f1f5f9;
        font-size: 3rem;
    }
    .card-content {
        padding: 1.25rem;
    }
    .product-id {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #94a3b8;
        font-weight: 600;
    }
    .product-desc {
        font-size: 0.95rem;
        color: #334155;
        margin: 8px 0;
        line-height: 1.5;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        height: 42px;
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-blue { background: #eff6ff; color: #3b82f6; }
    .badge-purple { background: #f5f3ff; color: #8b5cf6; }
    .badge-green { background: #ecfdf5; color: #10b981; }

    /* Button Override */
    div.stButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        border: none;
        background-color: #f1f5f9;
        color: #475569;
        transition: all 0.2s;
    }
    div.stButton > button:hover {
        background-color: #e2e8f0;
        color: #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. BACKEND LOGIC (Cached for Speed)
# ==========================================

@st.cache_data
def load_and_prep_data():
    try:
        # Load datasets WITH ZIP COMPRESSION (Crucial for GitHub)
        ratings = pd.read_csv('ratings_Beauty.csv.zip', compression='zip').dropna()
        products = pd.read_csv('product_descriptions.csv.zip', compression='zip').dropna()
        return ratings, products
    except FileNotFoundError:
        return None, None

@st.cache_resource
def get_popular_items(data, n=8):
    # Group by count
    popular = data.groupby('ProductId')['Rating'].count().reset_index()
    popular.columns = ['ProductId', 'ReviewCount']
    # Sort and take top N
    return popular.sort_values('ReviewCount', ascending=False).head(n)

@st.cache_resource
def train_collaborative_engine(data, limit=10000):
    subset = data.head(limit)
    # Pivot
    utility = subset.pivot_table(values='Rating', index='UserId', columns='ProductId', fill_value=0)
    X = utility.T
    # SVD
    SVD = TruncatedSVD(n_components=10, random_state=42)
    matrix = SVD.fit_transform(X)
    corr = np.corrcoef(matrix)
    return X, corr

@st.cache_resource
def train_content_engine(data, limit=500):
    subset = data.head(limit).copy()
    # TF-IDF
    tfidf = TfidfVectorizer(stop_words='english')
    matrix = tfidf.fit_transform(subset["product_description"])
    # K-Means
    kmeans = KMeans(n_clusters=10, init='k-means++', max_iter=100, n_init=1, random_state=42)
    kmeans.fit(matrix)
    subset['cluster'] = kmeans.labels_
    return kmeans, tfidf, subset

# ==========================================
# 4. COMPONENT RENDERING
# ==========================================

def render_analytics_sidebar(pid, ratings_df):
    """
    Shows real-time analytics for a clicked product in the sidebar.
    """
    with st.sidebar:
        st.markdown("---")
        st.markdown(f"### 📊 Analytics: {pid[:10]}...")
        
        # 1. Filter Data for this Product
        product_data = ratings_df[ratings_df['ProductId'] == pid]
        
        if product_data.empty:
            st.warning("No historical data found for this item.")
            return

        # 2. Key Metrics
        avg_rating = product_data['Rating'].mean()
        total_sales = len(product_data)
        
        col1, col2 = st.columns(2)
        col1.metric("Avg Rating", f"{avg_rating:.1f} ⭐")
        col2.metric("Total Orders", f"{total_sales:,}")

        # 3. Rating Distribution (Bar Chart)
        st.markdown("#### Rating Distribution")
        rating_counts = product_data['Rating'].value_counts().sort_index()
        st.bar_chart(rating_counts)

        # 4. Sales Trend (Time Series)
        st.markdown("#### Sales Velocity (Trend)")
        try:
            # Copy to avoid warnings
            trend_data = product_data.copy()
            # Handle timestamps (convert int to datetime)
            trend_data['Date'] = pd.to_datetime(trend_data['Timestamp'], unit='s')
            # Resample by month or week
            trend_chart = trend_data.set_index('Date').resample('M').size()
            
            st.area_chart(trend_chart)
            st.caption("Monthly sales volume based on transaction history.")
        except Exception as e:
            st.info("Trend data unavailable.")

def display_product_card(col, pid, badge_text, badge_class, full_data, desc="Exclusive beauty product recommended for you."):
    """
    Renders a sophisticated HTML card within a Streamlit column.
    """
    # FIX: Ensure pid is a string to prevent type errors
    pid = str(pid)
    
    # Create a deterministic color for the placeholder based on Product ID
    hue = hash(pid) % 360
    
    with col:
        st.markdown(f"""
        <div class="product-card">
            <div class="card-img-placeholder" style="background: hsl({hue}, 85%, 96%); color: hsl({hue}, 60%, 70%);">
                🛍️
            </div>
            <div class="card-content">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="product-id">ID: {pid[:10]}</span>
                    <span class="badge {badge_class}">{badge_text}</span>
                </div>
                <div class="product-desc" title="{desc}">
                    {desc}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # FUNCTIONAL ANALYTICS BUTTON
        if st.button("View Analytics", key=f"btn_{pid}", use_container_width=True):
            render_analytics_sidebar(pid, full_data)


# ==========================================
# 5. MAIN APP EXECUTION
# ==========================================

# --- Initial Data Load ---
ratings_df, descriptions_df = load_and_prep_data()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    
    if ratings_df is not None:
        st.success("● System Operational")
    else:
        st.error("● System Offline")
    
    st.markdown("---")
    st.markdown("**Select Persona**")
    
    mode = st.radio(
        "Choose an interaction mode:",
        ["🚀 Cold Start (New User)", "🔄 History Based (Returning)", "🧠 Semantic Search (New Biz)"],
        label_visibility="collapsed"
    )

# --- Main Content Area ---

if ratings_df is None:
    st.error("🚨 Critical Error: Data files missing. Please upload 'ratings_Beauty.csv.zip' and 'product_descriptions.csv.zip'.")
    st.stop()

# Hero Section
st.markdown("""
<div class="hero-header">
    <h1 class="hero-title">ShopSense AI</h1>
    <div class="hero-subtitle">Next-Generation E-Commerce Recommendation Engine</div>
</div>
""", unsafe_allow_html=True)

# ---------------- MODE 1: POPULARITY (COLD START) ----------------
if "Cold Start" in mode:
    st.subheader("🔥 Trending Products")
    st.markdown("Global best-sellers recommended for **New Visitors**.")
    
    # Logic
    top_items = get_popular_items(ratings_df, n=8)
    
    # Grid Layout
    cols = st.columns(4)
    for idx, (i, row) in enumerate(top_items.iterrows()):
        col_idx = idx % 4
        display_product_card(
            cols[col_idx], 
            pid=row['ProductId'], 
            badge_text=f"🔥 {row['ReviewCount']} Sales", 
            badge_class="badge-blue",
            full_data=ratings_df
        )
        # Spacer for grid
        if (idx + 1) % 4 == 0:
            st.write("")
            cols = st.columns(4)

# ---------------- MODE 2: COLLABORATIVE (HISTORY) ----------------
elif "History Based" in mode:
    st.subheader("🤝 Personalized For You")
    st.markdown("Recommendations based on **User Purchase Patterns (SVD)**.")
    
    X, corr = train_collaborative_engine(ratings_df)
    all_products = list(X.index)
    
    # Selection Area
    col_input, col_dummy = st.columns([1, 2])
    with col_input:
        selected_item = st.selectbox("Simulate Last Purchase:", all_products)
    
    # Logic
    idx = all_products.index(selected_item)
    corr_scores = corr[idx]
    similar_indices = np.where(corr_scores > 0.90)[0]
    recommendations = [all_products[i] for i in similar_indices if all_products[i] != selected_item]
    
    # Results
    if recommendations:
        st.success(f"Found {len(recommendations[:4])} items with >90% similarity to your selection.")
        cols = st.columns(4)
        for idx, item in enumerate(recommendations[:4]): # Show top 4 for cleaner UI
            display_product_card(
                cols[idx],
                pid=item,
                badge_text=f"Match: {int(corr[idx, similar_indices[idx]]*100) if idx < len(similar_indices) else 99}%",
                badge_class="badge-purple",
                desc="Users who bought your item also frequently purchased this.",
                full_data=ratings_df
            )
    else:
        st.warning("No strong patterns found for this specific item in the sample dataset. Try another product.")

# ---------------- MODE 3: CONTENT (SEARCH) ----------------
elif "Semantic Search" in mode:
    st.subheader("🔎 Semantic Product Search")
    st.markdown("AI-driven search for **New Businesses** (No ratings required).")
    
    kmeans, vec, content_data = train_content_engine(descriptions_df)
    
    # Search Bar
    query = st.text_input("", placeholder="Search products (e.g., 'paint', 'drill', 'facial cream')...")
    
    if query:
        # Prediction Logic
        pred_cluster = kmeans.predict(vec.transform([query]))[0]
        results = content_data[content_data['cluster'] == pred_cluster].head(4)
        
        st.markdown(f"#### Results for '{query}'")
        st.caption(f"categorized in Cluster #{pred_cluster}")
        
        cols = st.columns(4)
        for idx, (i, row) in enumerate(results.iterrows()):
            display_product_card(
                cols[idx],
                pid=row['product_uid'],
                badge_text="Text Match",
                badge_class="badge-green",
                desc=row['product_description'],
                full_data=ratings_df
            )

# Footer
st.markdown("---")
st.markdown("<div style='text-align:center; color:#94a3b8; font-size:0.9rem;'>Built with Streamlit • Scikit-Learn • Pandas</div>", unsafe_allow_html=True)