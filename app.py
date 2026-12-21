# ============================================================
# Personalized E-commerce Recommendation Dashboard
# Run with:  streamlit run app.py
# ============================================================

import os
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz
from sklearn.neighbors import NearestNeighbors

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(page_title="E-commerce Recommender", layout="wide")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    h1, h2, h3 {color: #1F3A5F;}
    div[data-testid="stMetric"] {
        background-color: #F4F7FB; border-radius: 8px; padding: 12px 16px;
        border-left: 4px solid #1F3A5F;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Check required files
# ------------------------------------------------------------
REQUIRED = ["output/user_item_matrix.npz", "output/user_ids.npy",
            "output/item_ids.npy", "output/item_category.csv"]
missing = [f for f in REQUIRED if not os.path.exists(f)]
if missing:
    st.title("E-commerce Recommender")
    st.error("Required files are missing: " + ", ".join(missing))
    st.info("Run the Preprocessing and Matrix notebooks first, then refresh this page.")
    st.stop()


# ------------------------------------------------------------
# Load data and train the model once
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and training the model...")
def load_model():
    matrix = load_npz("output/user_item_matrix.npz")
    user_ids = np.load("output/user_ids.npy")
    item_ids = np.load("output/item_ids.npy")
    categories = pd.read_csv("output/item_category.csv")

    category_of = dict(zip(categories["itemid"], categories["categoryid"]))
    item_matrix = matrix.T.tocsr()                      # rows = products
    knn = NearestNeighbors(metric="cosine", algorithm="brute").fit(item_matrix)

    popularity = np.asarray(matrix.sum(axis=0)).ravel()
    popular_order = np.argsort(-popularity)

    return dict(matrix=matrix, user_ids=user_ids, item_ids=item_ids,
                category_of=category_of, item_matrix=item_matrix, knn=knn,
                popularity=popularity, popular_order=popular_order,
                user_pos={u: i for i, u in enumerate(user_ids)},
                item_pos={it: i for i, it in enumerate(item_ids)})


M = load_model()


# ------------------------------------------------------------
# Recommendation logic
# ------------------------------------------------------------
def popular_items(how_many, skip=()):
    """Most popular products, skipping any in 'skip'. Used for new customers."""
    result = []
    for pos in M["popular_order"]:
        if pos not in skip:
            result.append((pos, float(M["popularity"][pos])))
        if len(result) == how_many:
            break
    return result


def recommend_from_history(history, how_many):
    """history = {product position: score}. Returns (product position, score) pairs."""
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
    """Returns (recommendations, method name)."""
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
    """Turn (product position, score) pairs into a clean table."""
    df = pd.DataFrame({
        "Rank": range(1, len(pairs) + 1),
        "Product ID": [int(M["item_ids"][p]) for p, _ in pairs],
        "Category ID": [M["category_of"].get(M["item_ids"][p], "Unknown") for p, _ in pairs],
        "Score": [round(float(s), 3) for _, s in pairs],
    })
    return df.set_index("Rank")


ACTION_NAME = {1: "Viewed", 3: "Added to cart", 5: "Purchased"}


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
st.sidebar.title("Recommender")
page = st.sidebar.radio("Go to", ["Overview", "Existing Customer",
                                  "New Customer", "Model Results"])
st.sidebar.markdown("---")
how_many = st.sidebar.slider("Number of recommendations", 5, 20, 10)
st.sidebar.caption("Item-based collaborative filtering with KNN and cosine similarity.")


# ------------------------------------------------------------
# Page 1: Overview
# ------------------------------------------------------------
if page == "Overview":
    st.title("Personalized E-commerce Recommendation Engine")
    st.write("This dashboard recommends products to each customer based on what similar "
             "customers interacted with, using item-based collaborative filtering.")

    n_users, n_items = M["matrix"].shape
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{n_users:,}")
    c2.metric("Products", f"{n_items:,}")
    c3.metric("Customer-product pairs", f"{M['matrix'].nnz:,}")

    st.subheader("How it works")
    st.markdown("""
1. **Collect** customer actions: views, add-to-carts and purchases.
2. **Score** each action: view = 1, add to cart = 3, purchase = 5.
3. **Find similar products**: two products are similar when the same customers interacted with both.
4. **Recommend**: for a customer, rank the products similar to their history and show the top list.
5. **New customers** receive the most popular products until they have some history.
""")


# ------------------------------------------------------------
# Page 2: Existing customer
# ------------------------------------------------------------
elif page == "Existing Customer":
    st.title("Recommendations for an Existing Customer")

    customer_id = int(st.number_input("Customer ID", value=int(M["user_ids"][100]), step=1))

    left, right = st.columns([1, 1.3])

    with left:
        st.subheader("Customer history")
        if customer_id in M["user_pos"]:
            row = M["matrix"][M["user_pos"][customer_id]]
            history = pd.DataFrame({
                "Product ID": [int(M["item_ids"][p]) for p in row.indices],
                "Action": [ACTION_NAME.get(int(s), "Other") for s in row.data],
            })
            st.dataframe(history, hide_index=True)
            st.caption(f"{len(history)} products in this customer's history.")
        else:
            st.info("This customer is not in the training data. Recommendations use popular products.")

    with right:
        st.subheader("Recommended products")
        recs, method = recommend_for_customer(customer_id, how_many)
        st.caption(f"Method: {method}")
        st.dataframe(to_table(recs))


# ------------------------------------------------------------
# Page 3: New customer (cold-start)
# ------------------------------------------------------------
elif page == "New Customer":
    st.title("New Customer (Cold-Start)")
    st.write("A new customer has no history, so similarity cannot be used yet. "
             "The system shows popular products first. As the customer interacts, "
             "the recommendations become personal.")

    st.subheader("Step 1: Popular products")
    st.dataframe(to_table(popular_items(how_many)))

    st.subheader("Step 2: Select products the customer has viewed")
    options = [int(M["item_ids"][p]) for p, _ in popular_items(30)]
    picked = st.multiselect("Products viewed", options)

    if picked:
        st.subheader("Step 3: Personal recommendations")
        history = {M["item_pos"][i]: 1 for i in picked}
        st.dataframe(to_table(recommend_from_history(history, how_many)))


# ------------------------------------------------------------
# Page 4: Model results
# ------------------------------------------------------------
elif page == "Model Results":
    st.title("Model Evaluation")
    st.write("Each test customer's last product was hidden during training. "
             "The model is scored on whether it recommends that product in the top 10.")

    if not os.path.exists("output/evaluation_result.csv"):
        st.warning("Run the evaluation step first. It creates output/evaluation_result.csv.")
    else:
        result = pd.read_csv("output/evaluation_result.csv")
        ours = result[result["Model"].str.contains("ours")].iloc[0]

        c1, c2 = st.columns(2)
        c1.metric("Hit Rate@10 (our model)", f"{ours['HitRate@10']:.1%}")
        c2.metric("MRR (our model)", f"{ours['MRR']:.3f}")

        st.subheader("Comparison with the baseline")
        st.dataframe(result.set_index("Model").style.format({"HitRate@10": "{:.2%}", "MRR": "{:.4f}"}))
        st.bar_chart(result.set_index("Model")["HitRate@10"])

        with st.expander("What these metrics mean"):
            st.markdown("""
- **Hit Rate@10**: share of customers whose hidden product appeared in the top 10.
- **MRR**: higher when the hidden product is ranked nearer the top (rank 1 scores 1, rank 2 scores 0.5, and so on).
- **Baseline**: recommends the most popular products to everyone.
""")