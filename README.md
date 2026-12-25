# Personalized E-commerce Recommendation Engine

An item-based collaborative filtering recommender built on real e-commerce behaviour data. It learns which products are similar from what customers viewed, added to cart and bought, recommends 10 products per customer, and checks how often the right product is found.

## Features

- Cleans raw customer actions (removes duplicates and bot visitors)
- Scores each action: view = 1, add to cart = 3, purchase = 5
- Finds similar products with KNN and cosine similarity
- Recommends the top 10 products for each customer
- Handles new customers with popular products (cold-start)
- Tests the model with a fair hold-out evaluation
- Interactive Streamlit dashboard with six pages

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Data handling | pandas, NumPy |
| Sparse matrix | SciPy |
| Machine learning | scikit-learn (NearestNeighbors, cosine similarity) |
| Charts | matplotlib |
| Dashboard | Streamlit |
| Notebooks | Jupyter (VS Code) |

## Dataset

The project uses the **Retailrocket** e-commerce dataset.

| File | Contents |
|---|---|
| `events.csv` | Customer actions: view, add to cart, transaction |
| `item_properties_part1.csv`, `item_properties_part2.csv` | Product properties (used for category only) |
| `category_tree.csv` | Category and parent category |

Key facts: 2,756,101 actions, 1,407,580 visitors, 235,061 products, covering 3 May to 18 September 2015.

Download the dataset from Kaggle (search "Retailrocket ecommerce dataset") and place the four CSV files in a folder named `data/`.

## Project Structure

```
personalized_recommendation_project/
├── data/                              Retailrocket CSV files (not included)
├── output/                            Created by the notebooks
├── 1_EDA.ipynb                        Exploration of the data
├── 2_Preprocessing.ipynb              Cleaning, scoring and filtering
├── 3_Matrix_KNN_Evaluation.ipynb      Matrix, recommender and evaluation
├── app.py                             Streamlit dashboard
├── requirements.txt                   Python packages
└── README.md
```

## How It Works

1. **Explore (Notebook 1).** Count actions, customers and products. Views are 96.7% of actions, purchases 0.8%. Most customers have only one action.
2. **Clean (Notebook 2).** Remove 460 duplicate rows and 188 bot visitors with more than 200 actions. Keep products with at least 5 customers and customers with at least 2 products. Keep one score per customer-product pair. Add the product category.
3. **Build the matrix (Notebook 3).** Create a sparse matrix with 213,809 customers as rows and 39,622 products as columns.
4. **Find similar products.** Two products are similar when the same customers interacted with both. KNN with cosine similarity finds the nearest products.
5. **Recommend.** For a customer, take each product in their history, find similar products, and add points: customer score × similarity. Remove products the customer already has, then return the top 10. New customers receive popular products.
6. **Evaluate.** Hide each test customer's last product, train without it, and check whether it appears in the top 10.

## Results

| Model | Hit Rate@10 | MRR |
|---|---|---|
| Popular products (baseline) | 0.65% | 0.003 |
| Item-based KNN (this project) | **27.2%** | **0.124** |

- **Hit Rate@10:** share of customers whose hidden product was in the top 10.
- **MRR:** higher when the hidden product is ranked nearer the top.

## Limitations

- Bots are identified by activity (more than 200 actions), not by a confirmed label.
- Each test customer has one known correct answer, so the other 9 recommendations cannot be checked.
- Purchases are rare, so the model relies mostly on browsing.
- Product names are hidden in the dataset, so the dashboard shows IDs.
- New products are not handled yet. Category information could help in future work.

## How to Run

**1. Install the packages**

```
python -m pip install -r requirements.txt
```

**2. Run the notebooks in order**

1. `1_EDA.ipynb` (optional)
2. `2_Preprocessing.ipynb` (creates the clean files in `output/`)
3. `3_Matrix_KNN_Evaluation.ipynb` (creates the matrix and evaluation results)

**3. Start the dashboard**

```
python -m streamlit run app.py
```

## Author

**Yash**, Data Science Internship Project
