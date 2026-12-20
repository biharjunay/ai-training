import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# =====================================================
# 1. CONFIGURATION
# =====================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)

RANDOM_STATE = 42


# =====================================================
# 2. UTILITIES
# =====================================================

def parse_game_time(value: str) -> float:
    """Convert a time string like '0:16:16' (H:MM:SS) to minutes."""
    parts = str(value).strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid game time format: {value!r}")

    hours, minutes, seconds = (int(part) for part in parts)
    return hours * 60 + minutes + seconds / 60


def choose_k(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 8) -> tuple[int, pd.DataFrame]:
    """Pick k using silhouette score (higher is better)."""
    n_samples = len(X_scaled)
    max_k = min(k_max, n_samples - 1)

    if max_k < k_min:
        raise ValueError(
            f"Not enough samples ({n_samples}) to run clustering with k >= {k_min}."
        )

    rows = []
    for k in range(k_min, max_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20
        )
        labels = model.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)

        rows.append({
            "k": k,
            "silhouette": score,
            "inertia": model.inertia_
        })

    scores = pd.DataFrame(rows)
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])

    return best_k, scores


def run_kmeans(X_scaled: np.ndarray, n_clusters: int) -> KMeans:
    model = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=20
    )
    model.fit(X_scaled)
    return model


def print_cluster_sizes(labels: np.ndarray) -> None:
    sizes = (
        pd.Series(labels, name="cluster")
        .value_counts()
        .sort_index()
    )
    print("\nCluster sizes:")
    print(sizes.to_string())


def plot_silhouette_scores(scores: pd.DataFrame, title: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(scores["k"], scores["silhouette"], marker="o", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Jumlah cluster (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_xticks(scores["k"].astype(int).tolist())
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)


def plot_clusters_pca(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    names: list[str],
    title: str,
    filename: str,
    annotate_names: list[str] | None = None,
) -> None:
    """Plot clusters in 2D using PCA projection."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(9, 6))
    unique_labels = sorted(np.unique(labels))
    cmap = plt.get_cmap("tab10")

    for cluster_id in unique_labels:
        mask = labels == cluster_id
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            label=f"Cluster {cluster_id} (n={mask.sum()})",
            color=cmap(cluster_id % 10),
            s=60,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
        )

    if annotate_names is None:
        annotate_names = names

    annotate_set = set(annotate_names)
    for (x, y), name, label in zip(coords, names, labels):
        if name in annotate_set:
            ax.annotate(
                name,
                (x, y),
                fontsize=8,
                alpha=0.9,
                xytext=(4, 3),
                textcoords="offset points",
            )

    explained = pca.explained_variance_ratio_.sum() * 100
    ax.set_title(f"{title} (PCA 2D, variance explained={explained:.1f}%)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)


def plot_cluster_profile(profile: pd.DataFrame, title: str, filename: str) -> None:
    """Bar chart of mean feature values per cluster (z-score-like view via raw means is noisy,
    so we plot normalized-to-max per feature for readability)."""
    plot_df = profile.drop(columns=["count"], errors="ignore").copy()
    # normalize each column to [0,1] for comparable bar heights
    denom = plot_df.max().replace(0, 1)
    norm = plot_df / denom

    ax = norm.plot(kind="bar", figsize=(max(8, len(plot_df) * 1.5), 5), width=0.8)
    ax.set_title(title + " (normalized to max per feature)")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Normalized mean (0-1)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, axis="y", alpha=0.2)
    ax.figure.tight_layout()
    ax.figure.savefig(filename, dpi=150)


# =====================================================
# 3. HERO CLUSTERING
# =====================================================

def load_heroes(path: str = "Heroes.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["hero"] = df["hero"].astype("string").str.strip().str.lower()

    numeric_cols = [
        "total_pick",
        "total_pick_blue",
        "total_ban_blue",
        "total_pick_red",
        "total_ban_red",
        "total_ban",
        "total_pick_ban",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def build_hero_features(df: pd.DataFrame, min_pick_ban: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build numeric features for hero clustering.

    Heroes with total_pick_ban < min_pick_ban are excluded because they carry
    no draft-usage signal (ratios would be undefined / meaningless).
    """
    data = df[df["total_pick_ban"] >= min_pick_ban].copy()

    # Side preference ratios (0.5 = balanced when there is no data)
    data["pick_blue_ratio"] = np.where(
        data["total_pick"] > 0,
        data["total_pick_blue"] / data["total_pick"],
        0.5
    )
    data["ban_blue_ratio"] = np.where(
        data["total_ban"] > 0,
        data["total_ban_blue"] / data["total_ban"],
        0.5
    )

    # Whether the hero is more often picked or banned
    data["pick_ratio"] = data["total_pick"] / data["total_pick_ban"]

    feature_cols = [
        "total_pick",
        "total_ban",
        "pick_ratio",
        "pick_blue_ratio",
        "ban_blue_ratio",
    ]

    X = data[feature_cols].astype(float)
    return data, X, feature_cols


def cluster_heroes(path: str = "Heroes.csv") -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("HERO CLUSTERING")
    print("=" * 60)

    df = load_heroes(path)
    data, X, feature_cols = build_hero_features(df, min_pick_ban=1)

    print(f"Total heroes in file: {len(df)}")
    print(f"Heroes used for clustering (total_pick_ban > 0): {len(data)}")
    print(f"Features: {feature_cols}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k, scores = choose_k(X_scaled, k_min=2, k_max=8)

    print("\nSilhouette scores by k:")
    print(scores.to_string(index=False, formatters={"silhouette": "{:.4f}".format, "inertia": "{:.2f}".format}))
    print(f"\nSelected k: {best_k} (highest silhouette)")

    model = run_kmeans(X_scaled, best_k)
    data = data.copy()
    data["cluster"] = model.labels_

    print_cluster_sizes(model.labels_)

    # Cluster profile (mean of features + key raw columns)
    profile_cols = ["total_pick", "total_ban", "total_pick_ban", "pick_ratio", "pick_blue_ratio", "ban_blue_ratio"]
    profile = (
        data.groupby("cluster")[profile_cols]
        .mean()
        .round(3)
    )
    profile["count"] = data.groupby("cluster").size()
    profile = profile[["count"] + profile_cols]

    print("\nCluster profile (mean values):")
    print(profile.to_string())

    # Show representative heroes per cluster (top by total_pick_ban)
    annotate_names: list[str] = []
    print("\nTop heroes per cluster (by total_pick_ban):")
    for cluster_id in sorted(data["cluster"].unique()):
        cluster_df = (
            data[data["cluster"] == cluster_id]
            .sort_values(["total_pick_ban", "total_pick", "total_ban"], ascending=False)
        )
        top_names = cluster_df["hero"].head(10).tolist()
        annotate_names.extend(cluster_df["hero"].head(3).tolist())
        print(f"  Cluster {cluster_id} ({len(cluster_df)} heroes): {', '.join(top_names)}")

    # Plots
    plot_silhouette_scores(
        scores,
        title="Hero Clustering - Silhouette Score per k",
        filename="hero_silhouette.png",
    )
    plot_cluster_profile(
        profile,
        title="Hero Clustering - Cluster Profile",
        filename="hero_cluster_profile.png",
    )
    plot_clusters_pca(
        X_scaled,
        model.labels_,
        names=data["hero"].tolist(),
        title="Hero Clusters",
        filename="hero_clusters_pca.png",
        annotate_names=annotate_names,
    )

    return data[["hero", "cluster"] + profile_cols].sort_values(["cluster", "total_pick_ban"], ascending=[True, False])


# =====================================================
# 4. TEAM CLUSTERING
# =====================================================

def load_teams(path: str = "Team.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["team"] = df["team"].astype("string").str.strip()

    numeric_cols = ["win_rate", "avg_kda", "first_blood_rate", "hero_pool"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["avg_game_time_min"] = df["avg_game_time"].apply(parse_game_time)

    return df


def build_team_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feature_cols = [
        "win_rate",
        "avg_kda",
        "avg_game_time_min",
        "first_blood_rate",
        "hero_pool",
    ]

    missing = df[feature_cols].isna().sum()
    if missing.any():
        bad = missing[missing > 0]
        raise ValueError(f"Missing values in team features:\n{bad}")

    return df[feature_cols].astype(float), feature_cols


def cluster_teams(path: str = "Team.csv") -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("TEAM CLUSTERING")
    print("=" * 60)

    df = load_teams(path)
    X, feature_cols = build_team_features(df)

    print(f"Total teams: {len(df)}")
    print(f"Features: {feature_cols}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k, scores = choose_k(X_scaled, k_min=2, k_max=6)

    print("\nSilhouette scores by k:")
    print(scores.to_string(index=False, formatters={"silhouette": "{:.4f}".format, "inertia": "{:.2f}".format}))
    print(f"\nSelected k: {best_k} (highest silhouette)")

    model = run_kmeans(X_scaled, best_k)
    data = df.copy()
    data["cluster"] = model.labels_

    print_cluster_sizes(model.labels_)

    profile_cols = feature_cols
    profile = (
        data.groupby("cluster")[profile_cols]
        .mean()
        .round(3)
    )
    profile["count"] = data.groupby("cluster").size()
    profile = profile[["count"] + profile_cols]

    print("\nCluster profile (mean values):")
    print(profile.to_string())

    print("\nTeams per cluster:")
    for cluster_id in sorted(data["cluster"].unique()):
        cluster_df = data[data["cluster"] == cluster_id].sort_values("win_rate", ascending=False)
        members = ", ".join(
            f"{row.team} (WR={row.win_rate:.3f}, KDA={row.avg_kda:.2f})"
            for row in cluster_df.itertuples(index=False)
        )
        print(f"  Cluster {cluster_id}: {members}")

    # Plots
    plot_silhouette_scores(
        scores,
        title="Team Clustering - Silhouette Score per k",
        filename="team_silhouette.png",
    )
    plot_cluster_profile(
        profile,
        title="Team Clustering - Cluster Profile",
        filename="team_cluster_profile.png",
    )
    plot_clusters_pca(
        X_scaled,
        model.labels_,
        names=data["team"].tolist(),
        title="Team Clusters",
        filename="team_clusters_pca.png",
        annotate_names=data["team"].tolist(),  # label semua tim (jumlahnya kecil)
    )

    return data[["team", "cluster"] + profile_cols].sort_values(["cluster", "win_rate"], ascending=[True, False])


# =====================================================
# 5. MAIN
# =====================================================

def main() -> None:
    hero_clusters = cluster_heroes("Heroes.csv")
    team_clusters = cluster_teams("Team.csv")

    # Save assignments for later inspection/use
    hero_clusters.to_csv("hero_clusters.csv", index=False)
    team_clusters.to_csv("team_clusters.csv", index=False)

    print("\n" + "=" * 60)
    print("Saved cluster assignments:")
    print("  - hero_clusters.csv")
    print("  - team_clusters.csv")
    print("Saved plots:")
    print("  - hero_silhouette.png")
    print("  - hero_cluster_profile.png")
    print("  - hero_clusters_pca.png")
    print("  - team_silhouette.png")
    print("  - team_cluster_profile.png")
    print("  - team_clusters_pca.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
