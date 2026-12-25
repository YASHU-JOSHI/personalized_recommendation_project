# ============================================================
# Personalized E-commerce Recommendation Engine - Dashboard
# Run with:  python -m streamlit run app.py
# ============================================================

import os
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="E-commerce Recommender", page_icon=":shopping_bags:",
                   layout="wide", initial_sidebar_state="expanded")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------
# Theme: Light / Dark switch with matching colours
# ------------------------------------------------------------
def apply_css():
    """Colours work on both Streamlit Light and Dark themes.
    Surfaces use semi-transparent tints, so they adapt to whichever mode is active."""
    st.markdown("""
<style>
  .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px; }
  h1, h2, h3, h4 { letter-spacing: -0.01em; }

  /* Full colour sidebar */
  section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #1E3A8A 0%, #1D4ED8 55%, #3B82F6 100%) !important;
  }
  section[data-testid="stSidebar"] * { color: #FFFFFF !important; }
  section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.28) !important; }
  section[data-testid="stSidebar"] div[data-baseweb="slider"] div { color: #FFFFFF !important; }

  /* Hero banner */
  .hero { background: linear-gradient(120deg, #1E3A8A 0%, #2563EB 60%, #38BDF8 100%);
          border-radius: 16px; padding: 30px 34px; margin-bottom: 1.6rem;
          box-shadow: 0 10px 30px rgba(37,99,235,0.25); }
  .hero h2 { color: #FFFFFF !important; margin: 0 0 6px 0; font-size: 1.7rem; }
  .hero p { color: #DBEAFE !important; margin: 0; font-size: 1rem; }

  /* Page header */
  .page-title { font-size: 1.9rem; font-weight: 700; margin: 0 0 4px 0; }
  .page-sub { opacity: 0.7; margin: 0 0 1.4rem 0; font-size: 1rem; }

  /* Cards: tinted surface, works on light and dark */
  .card { background: rgba(127,127,127,0.08); border: 1px solid rgba(127,127,127,0.22);
          border-radius: 14px; padding: 20px 22px; height: 100%; }
  .card h4 { margin: 0 0 8px 0; font-size: 1rem; color: #3B82F6; }
  .card p { margin: 0; opacity: 0.75; font-size: 0.92rem; line-height: 1.5; }
  .num { display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px;
         border-radius: 999px; background: linear-gradient(135deg, #2563EB, #38BDF8); color: #FFFFFF !important;
         font-weight: 700; font-size: 0.85rem; margin-right: 10px; }

  /* Metric cards */
  div[data-testid="stMetric"] { background: rgba(127,127,127,0.08); border: 1px solid rgba(127,127,127,0.22);
          border-left: 4px solid #2563EB; border-radius: 14px; padding: 16px 20px; }
  div[data-testid="stMetricLabel"] p { opacity: 0.75; font-weight: 600; }

  /* Section title with coloured bar */
  .section { display: flex; align-items: center; gap: 10px; margin: 2rem 0 0.9rem 0; }
  .section .bar { width: 4px; height: 22px; border-radius: 4px; background: linear-gradient(180deg, #2563EB, #38BDF8); }
  .section h3 { margin: 0 !important; font-size: 1.2rem; }

  /* Pill tag */
  .pill { display: inline-block; padding: 5px 12px; border-radius: 999px; font-size: 0.82rem;
          background: rgba(37,99,235,0.18); color: #3B82F6; font-weight: 600; }

  div[data-testid="stAlert"] { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>',
                unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section"><span class="bar"></span><h3>{title}</h3></div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------
# Required files
# ------------------------------------------------------------
REQUIRED = ["output/user_item_matrix.npz", "output/user_ids.npy",
            "output/item_ids.npy", "output/item_category.csv"]


@st.cache_resource(show_spinner="Loading data and training the model...")
def load_model():
    matrix = load_npz("output/user_item_matrix.npz").tocsr()
    user_ids = np.load("output/user_ids.npy")
    item_ids = np.load("output/item_ids.npy")
    categories = pd.read_csv("output/item_category.csv")
    item_matrix = matrix.T.tocsr()
    knn = NearestNeighbors(metric="cosine", algorithm="brute").fit(item_matrix)
    popularity = np.asarray(matrix.sum(axis=0)).ravel()
    return dict(
        matrix=matrix, user_ids=user_ids, item_ids=item_ids, item_matrix=item_matrix,
        knn=knn, popularity=popularity, popular_order=np.argsort(-popularity),
        category_of=dict(zip(categories["itemid"], categories["categoryid"])),
        user_pos={u: i for i, u in enumerate(user_ids)},
        item_pos={it: i for i, it in enumerate(item_ids)},
    )


@st.cache_data(show_spinner=False)
def load_events_summary():
    if not os.path.exists("output/clean_user_item.csv"):
        return None
    return pd.read_csv("output/clean_user_item.csv")


@st.cache_data(show_spinner=False)
def load_results():
    if not os.path.exists("output/evaluation_result.csv"):
        return None
    return pd.read_csv("output/evaluation_result.csv")


# ------------------------------------------------------------
# Sidebar: theme, navigation, settings
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## Recommender")
    st.caption("Item-based collaborative filtering")
    st.markdown("---")
    page = st.radio("Menu", ["Overview", "Data insights", "Existing customer",
                             "New customer", "Model results", "Methodology"],
                    label_visibility="collapsed")
    st.markdown("---")
    how_many = st.slider("Recommendations per customer", 5, 20, 10)

apply_css()

missing = [f for f in REQUIRED if not os.path.exists(f)]
if missing:
    page_header("E-commerce Recommender", "Setup is not complete.")
    st.error("Required files are missing: " + ", ".join(missing))
    st.info("Run the Preprocessing and Matrix notebooks first, then refresh this page.")
    st.stop()

M = load_model()
EVENTS = load_events_summary()
RESULTS = load_results()


# ------------------------------------------------------------
# Recommendation logic
# ------------------------------------------------------------
def popular_items(how_many, skip=()):
    out = []
    for pos in M["popular_order"]:
        if pos not in skip:
            out.append((pos, float(M["popularity"][pos])))
        if len(out) == how_many:
            break
    return out


def recommend_from_history(history, how_many):
    positions = list(history.keys())
    distances, neighbors = M["knn"].kneighbors(M["item_matrix"][positions], n_neighbors=21)
    scores = {}
    for i, pos in enumerate(positions):
        for dist, other in zip(distances[i][1:], neighbors[i][1:]):
            if other in history:
                continue
            scores[other] = scores.get(other, 0) + history[pos] * (1 - dist)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:how_many]


def recommend_for_customer(customer_id, how_many):
    if customer_id not in M["user_pos"]:
        return popular_items(how_many), "Popular products (new customer)"
    row = M["matrix"][M["user_pos"][customer_id]]
    history = dict(zip(row.indices, row.data))
    best = recommend_from_history(history, how_many)
    if len(best) < how_many:
        skip = set(history) | {p for p, _ in best}
        best = best + popular_items(how_many - len(best), skip)
    return best, "Item-based KNN (cosine similarity)"


def to_table(pairs):
    df = pd.DataFrame({
        "Rank": range(1, len(pairs) + 1),
        "Product ID": [int(M["item_ids"][p]) for p, _ in pairs],
        "Category ID": [M["category_of"].get(M["item_ids"][p], "Unknown") for p, _ in pairs],
        "Score": [round(float(s), 3) for _, s in pairs],
    })
    return df.set_index("Rank")


ACTION_NAME = {1: "Viewed", 3: "Added to cart", 5: "Purchased"}


# ------------------------------------------------------------
# Overview
# ------------------------------------------------------------
if page == "Overview":
    st.markdown(f"""<div class="hero"><h2>Personalized E-commerce Recommendation Engine</h2>
    <p>Suggests products to each customer based on what similar customers interacted with.</p></div>""",
                unsafe_allow_html=True)

    n_users, n_items = M["matrix"].shape
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{n_users:,}")
    c2.metric("Products", f"{n_items:,}")
    c3.metric("Customer-product pairs", f"{M['matrix'].nnz:,}")
    if RESULTS is not None:
        hit = RESULTS.loc[RESULTS["Model"].str.contains("ours"), "HitRate@10"].iloc[0]
        c4.metric("Hit Rate@10", f"{hit:.1%}")

    section("How it works")
    cols = st.columns(4, gap="medium")
    steps = [("1", "Collect", "Views, add-to-carts and purchases are recorded for each customer."),
             ("2", "Score", "View = 1, add to cart = 3, purchase = 5."),
             ("3", "Find similar", "Products that the same customers touched are considered similar."),
             ("4", "Recommend", "The top 10 products are ranked for each customer.")]
    for col, (n, title, text) in zip(cols, steps):
        col.markdown(f'<div class="card"><h4><span class="num">{n}</span>{title}</h4>'
                     f'<p>{text}</p></div>', unsafe_allow_html=True)

    st.markdown("")
    st.info("New customers with no history receive the most popular products until they interact.")


# ------------------------------------------------------------
# Data insights
# ------------------------------------------------------------
elif page == "Data insights":
    page_header("Data insights", "How customers interact with products, after cleaning.")
    if EVENTS is None:
        st.warning("output/clean_user_item.csv was not found. Run the Preprocessing notebook first.")
    else:
        names = EVENTS["score"].map({1: "Viewed", 3: "Added to cart", 5: "Purchased"})
        share = names.value_counts(normalize=True)
        per_customer = EVENTS.groupby("visitorid").size()

        c1, c2, c3 = st.columns(3)
        c1.metric("Viewed", f"{share.get('Viewed', 0):.1%}")
        c2.metric("Added to cart", f"{share.get('Added to cart', 0):.1%}")
        c3.metric("Purchased", f"{share.get('Purchased', 0):.1%}")

        section("Actions and customers")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Share of actions (%)**")
            st.bar_chart(share.mul(100).round(2).rename("Percent"))
        with right:
            st.markdown("**Customers by number of products**")
            dist = per_customer.clip(upper=10).value_counts().sort_index()
            dist.index = [str(i) if i < 10 else "10+" for i in dist.index]
            st.bar_chart(dist.rename("Customers"))

        section("Most popular products")
        top = EVENTS.groupby("itemid")["score"].sum().sort_values(ascending=False).head(10)
        st.dataframe(pd.DataFrame({"Product ID": top.index, "Total score": top.values})
                     .set_index("Product ID"), width="stretch")
        st.caption("Each customer-product pair counts once, using its highest score.")


# ------------------------------------------------------------
# Existing customer
# ------------------------------------------------------------
elif page == "Existing customer":
    page_header("Existing customer", "See a customer's history and their recommended products.")

    customer_id = int(st.number_input("Customer ID", value=int(M["user_ids"][100]), step=1))
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        section("Customer history")
        if customer_id in M["user_pos"]:
            row = M["matrix"][M["user_pos"][customer_id]]
            history = pd.DataFrame({
                "Product ID": [int(M["item_ids"][p]) for p in row.indices],
                "Action": [ACTION_NAME.get(int(s), "Other") for s in row.data],
            })
            st.dataframe(history, hide_index=True, width="stretch")
            st.caption(f"{len(history)} products in this customer's history.")
        else:
            st.info("This customer is not in the training data, so popular products are shown.")

    with right:
        section("Recommended products")
        recs, method = recommend_for_customer(customer_id, how_many)
        st.markdown(f'<span class="pill">{method}</span>', unsafe_allow_html=True)
        st.markdown("")
        st.dataframe(to_table(recs), width="stretch")


# ------------------------------------------------------------
# New customer
# ------------------------------------------------------------
elif page == "New customer":
    page_header("New customer (cold-start)",
                "A new customer has no history, so the system starts with popular products.")

    section("Step 1: Popular products")
    st.dataframe(to_table(popular_items(how_many)), width="stretch")

    section("Step 2: Select products the customer has viewed")
    options = [int(M["item_ids"][p]) for p, _ in popular_items(30)]
    picked = st.multiselect("Products viewed", options)

    if picked:
        section("Step 3: Personal recommendations")
        history = {M["item_pos"][i]: 1 for i in picked}
        st.dataframe(to_table(recommend_from_history(history, how_many)), width="stretch")


# ------------------------------------------------------------
# Model results
# ------------------------------------------------------------
elif page == "Model results":
    page_header("Model results", "Each test customer's last product was hidden during training. "
                                 "The model is scored on whether it appears in the top 10.")

    if RESULTS is None:
        st.warning("Run the evaluation step first. It creates output/evaluation_result.csv.")
    else:
        ours = RESULTS[RESULTS["Model"].str.contains("ours")].iloc[0]
        base = RESULTS[~RESULTS["Model"].str.contains("ours")].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hit Rate@10 (our model)", f"{ours['HitRate@10']:.1%}")
        c2.metric("Hit Rate@10 (baseline)", f"{base['HitRate@10']:.2%}")
        c3.metric("MRR (our model)", f"{ours['MRR']:.3f}")
        c4.metric("MRR (baseline)", f"{base['MRR']:.4f}")

        section("Comparison")
        chart = RESULTS.set_index("Model")[["HitRate@10"]].copy()
        chart["HitRate@10"] = chart["HitRate@10"] * 100
        st.bar_chart(chart.rename(columns={"HitRate@10": "Hit Rate@10 (%)"}))

        section("Results table")
        st.dataframe(RESULTS.set_index("Model").style.format({"HitRate@10": "{:.2%}", "MRR": "{:.4f}"}),
                     width="stretch")

        with st.expander("What these metrics mean"):
            st.markdown("""
- **Hit Rate@10:** share of customers whose hidden product appeared in the top 10.
- **MRR:** rewards placing the hidden product near the top (rank 1 = 1 point, rank 2 = 0.5, and so on).
- **Baseline:** the most popular products, recommended to everyone.
""")


# ------------------------------------------------------------
# Methodology
# ------------------------------------------------------------
elif page == "Methodology":
    page_header("Methodology", "The project from raw data to evaluation.")
    steps = [
        ("Data", "2.75 million actions from 1.4 million visitors and 235,061 products, May to September 2015."),
        ("Cleaning", "Remove 460 duplicate rows and 188 bot visitors (more than 200 actions)."),
        ("Filtering", "Keep products with at least 5 customers and customers with at least 2 products."),
        ("Scoring", "View = 1, add to cart = 3, purchase = 5. Keep the highest score per customer-product pair."),
        ("Similarity", "Item-based KNN with cosine similarity on the customer-product matrix."),
        ("Recommendation", "Points = customer score x similarity, summed per candidate. Owned products are removed."),
        ("Evaluation", "Hide each test customer's last product, train without it, check the top 10."),
    ]
    for i, (title, text) in enumerate(steps, 1):
        st.markdown(f'<div class="card" style="margin-bottom:12px"><h4><span class="num">{i}</span>{title}</h4>'
                    f'<p>{text}</p></div>', unsafe_allow_html=True)

    section("Limitations")
    st.markdown("""
- Bots are identified by activity, not by a confirmed label.
- Each test customer has one known correct answer.
- Purchases are rare (about 0.8% of actions).
- Product names are hidden in the dataset, so IDs are shown.
""")