import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "watch_db.csv")


def extract_number(value):
    if pd.isna(value):
        return None

    value = str(value).strip()
    number = ""

    for ch in value:
        if ch.isdigit() or ch == ".":
            number += ch
        elif number:
            break

    try:
        return float(number)
    except:
        return None


def load_data():
    df = pd.read_csv(DATA_PATH, sep=";", encoding="latin1", on_bad_lines="skip")

    text_cols = [
        "Brand",
        "Family",
        "Name",
        "Reference",
        "Case Material",
        "Dial Color",
        "Glass",
        "Shape",
        "Description"
    ]

    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        else:
            df[col] = ""

    if "Diameter" in df.columns:
        df["Diameter_num"] = df["Diameter"].apply(extract_number)
    else:
        df["Diameter_num"] = np.nan

    if "Height" in df.columns:
        df["Height_num"] = df["Height"].apply(extract_number)
    else:
        df["Height_num"] = np.nan

    if "W/R" in df.columns:
        df["WR_num"] = df["W/R"].apply(extract_number)
    else:
        df["WR_num"] = np.nan

    for col in ["Diameter_num", "Height_num", "WR_num"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median_value = df[col].median()
        if pd.isna(median_value):
            median_value = 0
        df[col] = df[col].fillna(median_value)

    if "Reference" in df.columns:
        df = df.drop_duplicates(subset=["Reference"], keep="first")
    else:
        df = df.drop_duplicates(subset=["Brand", "Family", "Name"], keep="first")

    df = df.reset_index(drop=True)

    return df


def prepare_features(df):
    numeric_features = ["Diameter_num", "Height_num", "WR_num"]
    categorical_features = ["Case Material", "Dial Color", "Glass", "Shape", "Brand"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    X = preprocessor.fit_transform(df)
    return X, preprocessor


def safe_float(value, default_value):
    try:
        if value is None or value == "":
            return float(default_value)
        return float(value)
    except:
        return float(default_value)


def user_input_to_dataframe(user_input, df):
    row = {
        "Diameter_num": safe_float(user_input.get("diameter"), df["Diameter_num"].median()),
        "Height_num": safe_float(user_input.get("height"), df["Height_num"].median()),
        "WR_num": safe_float(user_input.get("wr"), df["WR_num"].median()),
        "Case Material": str(user_input.get("case_material", "")).strip(),
        "Dial Color": str(user_input.get("dial_color", "")).strip(),
        "Glass": str(user_input.get("glass", "")).strip(),
        "Shape": str(user_input.get("shape", "")).strip(),
        "Brand": str(user_input.get("brand", "")).strip()
    }

    return pd.DataFrame([row])


def format_recommendations(df_result):
    recommendations = []

    for _, row in df_result.iterrows():
        recommendations.append({
            "Brand": row.get("Brand", "N/A"),
            "Family": row.get("Family", "N/A"),
            "Name": row.get("Name", "N/A"),
            "Reference": row.get("Reference", "N/A"),
            "Case Material": row.get("Case Material", "N/A"),
            "Dial Color": row.get("Dial Color", "N/A"),
            "Diameter": row.get("Diameter", "N/A"),
            "Height": row.get("Height", "N/A"),
            "W/R": row.get("W/R", "N/A"),
            "Glass": row.get("Glass", "N/A"),
            "Shape": row.get("Shape", "N/A"),
            "Description": row.get("Description", "N/A"),
            "Cluster": int(row.get("cluster", -1)),
            "Score": round(float(row.get("cluster_score", 0)), 4)
        })

    return recommendations


def apply_pca(X, n_components=2):
    if hasattr(X, "toarray"):
        X_dense = X.toarray()
    else:
        X_dense = X

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_dense)

    return X_pca, pca


def recommend_watch(user_input, top_n=5, n_clusters=5):
    df = load_data()

    if len(df) == 0:
        return []

    if len(df) < n_clusters:
        n_clusters = max(1, len(df))

    X, preprocessor = prepare_features(df)
    X_pca, pca_model = apply_pca(X, n_components=2)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_pca)

    user_df = user_input_to_dataframe(user_input, df)
    user_X = preprocessor.transform(user_df)

    if hasattr(user_X, "toarray"):
        user_X = user_X.toarray()

    user_pca = pca_model.transform(user_X)
    user_cluster = kmeans.predict(user_pca)[0]

    cluster_df = df[df["cluster"] == user_cluster].copy()
    cluster_points = X_pca[df["cluster"] == user_cluster]

    if len(cluster_df) == 0:
        return []

    user_point = user_pca[0]
    distances = np.sqrt(((cluster_points - user_point) ** 2).sum(axis=1))
    cluster_df["cluster_score"] = 1 / (distances + 1e-6)

    cluster_df = cluster_df.sort_values(by="cluster_score", ascending=False)

    if "Reference" in cluster_df.columns:
        cluster_df = cluster_df.drop_duplicates(subset=["Reference"], keep="first")
    else:
        cluster_df = cluster_df.drop_duplicates(subset=["Brand", "Family", "Name"], keep="first")

    cluster_df = cluster_df.head(top_n).reset_index(drop=True)

    return format_recommendations(cluster_df)


def get_pca_plot_data(n_clusters=5):
    df = load_data()

    if len(df) == 0:
        return pd.DataFrame(columns=["Brand", "Name", "PC1", "PC2", "cluster"])

    if len(df) < n_clusters:
        n_clusters = max(1, len(df))

    X, _ = prepare_features(df)
    X_pca, _ = apply_pca(X, n_components=2)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_pca)

    plot_data = df.copy()
    plot_data["PC1"] = X_pca[:, 0]
    plot_data["PC2"] = X_pca[:, 1]

    return plot_data[["Brand", "Name", "PC1", "PC2", "cluster"]]