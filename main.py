
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectPercentile,
    f_classif
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

pd.set_option("display.max_columns", None)

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

PICK_RED_COLS = [f"pick_red_{i}" for i in range(1, 6)]
PICK_BLUE_COLS = [f"pick_blue_{i}" for i in range(1, 6)]

BAN_RED_COLS = [f"ban_red_{i}" for i in range(1, 6)]
BAN_BLUE_COLS = [f"ban_blue_{i}" for i in range(1, 6)]

ALL_DRAFT_COLS = (
    PICK_RED_COLS
    + PICK_BLUE_COLS
    + BAN_RED_COLS
    + BAN_BLUE_COLS
)

HERO_ALIAS = {
    "hariht": "harith",
    "karr": "karrie",
    "khalid": "khaleed",
    "rubby": "ruby",
}


# =====================================================
# 2. TARGET
# =====================================================

def get_target(df: pd.DataFrame) -> pd.Series:

    blue = (
        df["blue"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    red = (
        df["red"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    winner = (
        df["win_team"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    blue_wins = (winner == blue) | (winner == "blue")
    red_wins = (winner == red) | (winner == "red")

    invalid = blue_wins == red_wins

    if invalid.any():
        raise ValueError(
            "Invalid or ambiguous winner records:\n"
            f"{df.loc[invalid, ['blue', 'red', 'win_team']]}"
        )

    return pd.Series(
        blue_wins.astype("int8"),
        index=df.index,
        name="blue_win"
    )


# =====================================================
# 3. NORMALIZE HERO NAMES
# =====================================================

def normalize_hero(value):

    if pd.isna(value):
        return None

    hero = str(value).strip().lower()

    return HERO_ALIAS.get(hero, hero)


# =====================================================
# 4. FEATURE ENGINEERING
# PICK DIFFERENCE AND BAN DIFFERENCE
# =====================================================

def get_draft_data(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # Normalize hero names
    for col in ALL_DRAFT_COLS:
        df[col] = df[col].apply(normalize_hero)

    # Find all unique heroes
    heroes = sorted({
        hero
        for col in ALL_DRAFT_COLS
        for hero in df[col].dropna()
    })

    data = {}

    for hero in heroes:

        blue_pick = (
            df[PICK_BLUE_COLS]
            .eq(hero)
            .sum(axis=1)
        )

        red_pick = (
            df[PICK_RED_COLS]
            .eq(hero)
            .sum(axis=1)
        )

        blue_ban = (
            df[BAN_BLUE_COLS]
            .eq(hero)
            .sum(axis=1)
        )

        red_ban = (
            df[BAN_RED_COLS]
            .eq(hero)
            .sum(axis=1)
        )

        # Difference between Blue and Red
        data[f"pick_diff_{hero}"] = blue_pick - red_pick
        data[f"ban_diff_{hero}"] = blue_ban - red_ban

    features = pd.DataFrame(data, index=df.index)

    # Team information
    features["team_blue"] = (
        df["blue"]
        .astype("string")
        .str.strip()
        .fillna("UNKNOWN")
    )

    features["team_red"] = (
        df["red"]
        .astype("string")
        .str.strip()
        .fillna("UNKNOWN")
    )

    return features


# =====================================================
# 5. CREATE PIPELINE
# =====================================================

def create_pipeline(
    X: pd.DataFrame,
    percentile: int = 50,
    C: float = 0.1,
    use_feature_selection: bool = True
):

    categorical_features = [
        col
        for col in ["team_blue", "team_red"]
        if col in X.columns
    ]

    numerical_features = [
        col
        for col in X.columns
        if col not in categorical_features
    ]

    transformers = []

    if categorical_features:
        transformers.append(
            (
                "team_encoder",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        )

    if numerical_features:
        transformers.append(
            ("numeric", "passthrough", numerical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    steps = [
        ("preprocessor", preprocessor),
        ("variance_filter", VarianceThreshold(threshold=0))
    ]

    if use_feature_selection:
        steps.append(
            (
                "feature_selection",
                SelectPercentile(
                    score_func=f_classif,
                    percentile=percentile
                )
            )
        )

    steps.append(
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                C=C,
                random_state=RANDOM_STATE
            )
        )
    )

    return Pipeline(steps=steps)


# =====================================================
# 6. COMPARE FEATURE GROUPS
# =====================================================

def compare_features_cv(df: pd.DataFrame):

    X = get_draft_data(df)
    y = get_target(df)

    team_features = [
        "team_blue",
        "team_red"
    ]

    draft_features = [
        col
        for col in X.columns
        if col not in team_features
    ]

    experiments = {
        "Team Only": team_features,
        "Draft Only": draft_features,
        "Team + Draft": list(X.columns)
    }

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    for experiment_name, selected_features in experiments.items():

        X_exp = X[selected_features]

        for use_fs, fs_label in [
            (False, "No"),
            (True, "Yes (50%)")
        ]:

            print(f"\n=== {experiment_name} | Feature Selection: {fs_label} ===")

            model = create_pipeline(
                X_exp,
                percentile=50,
                C=0.1,
                use_feature_selection=use_fs
            )

            scores = cross_validate(
                model,
                X_exp,
                y,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "roc_auc": "roc_auc"
                },
                return_train_score=True,
                n_jobs=-1
            )

            accuracy_mean = scores["test_accuracy"].mean()
            accuracy_std = scores["test_accuracy"].std()

            auc_mean = scores["test_roc_auc"].mean()
            auc_std = scores["test_roc_auc"].std()

            train_accuracy = scores["train_accuracy"].mean()

            print(f"Original Features: {len(selected_features)}")
            print(f"Mean Accuracy: {accuracy_mean:.4f}")
            print(f"Accuracy Std: {accuracy_std:.4f}")
            print(f"Mean ROC-AUC: {auc_mean:.4f}")
            print(f"ROC-AUC Std: {auc_std:.4f}")
            print(f"Training Accuracy: {train_accuracy:.4f}")

            results.append({
                "Experiment": experiment_name,
                "Feature Selection": fs_label,
                "Original Features": len(selected_features),
                "Mean Accuracy": accuracy_mean,
                "Accuracy Std": accuracy_std,
                "Mean ROC-AUC": auc_mean,
                "ROC-AUC Std": auc_std,
                "Training Accuracy": train_accuracy
            })

    results_df = pd.DataFrame(results)

    print("\n=== FEATURE GROUP COMPARISON ===")
    print(results_df.to_string(index=False))

    return results_df


# =====================================================
# 7. HYPERPARAMETER + FEATURE SELECTION TUNING
# =====================================================

def tune_model(model, X_train, y_train):

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    param_grid = {
        "feature_selection__percentile": [
            10,
            25,
            50,
            75,
            100
        ],

        "classifier__C": [
            0.001,
            0.01,
            0.1,
            1.0,
            10.0
        ]
    }

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "roc_auc": "roc_auc"
        },
        refit="roc_auc",
        n_jobs=-1,
        return_train_score=True,
        error_score="raise"
    )

    grid_search.fit(X_train, y_train)

    print("\n=== BEST PARAMETERS ===")
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

    results = pd.DataFrame(grid_search.cv_results_)

    print("\n=== ALL FEATURE SELECTION RESULTS ===")

    # Robustly determine result columns
    if "rank_test_roc_auc" in results.columns:
        rank_column = "rank_test_roc_auc"
    else:
        rank_column = "rank_test_score"

    display_columns = [
        "param_feature_selection__percentile",
        "param_classifier__C",
        "mean_train_accuracy",
        "mean_test_accuracy",
        "mean_train_roc_auc",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        rank_column
    ]

    available_columns = [
        col for col in display_columns
        if col in results.columns
    ]

    print(
        results[available_columns]
        .sort_values(rank_column)
        .to_string(index=False)
    )

    return grid_search.best_estimator_


# =====================================================
# 8. MODEL EVALUATION
# =====================================================

def train_logistic_regression(
    model,
    X_train,
    X_test,
    y_train,
    y_test
):

    # The best GridSearchCV estimator is already fitted.
    # Refit explicitly using the complete training data.
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Probability that Blue wins
    y_probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_probabilities)

    print("\n=== FINAL MODEL RESULTS ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    # Majority-class baseline
    majority_class = y_train.mode()[0]

    baseline_pred = [majority_class] * len(y_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_pred
    )

    print("\n=== MAJORITY CLASS BASELINE ===")
    print(f"Baseline Accuracy: {baseline_accuracy:.4f}")

    print("\n=== CONFUSION MATRIX ===")

    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )
    )

    print("\n=== CLASSIFICATION REPORT ===")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Red Wins", "Blue Wins"],
            zero_division=0
        )
    )

    # Get feature names after preprocessing
    preprocessor = model.named_steps["preprocessor"]

    transformed_feature_names = (
        preprocessor.get_feature_names_out()
    )

    # Apply variance filter mask
    variance_mask = (
        model.named_steps["variance_filter"]
        .get_support()
    )

    variance_feature_names = (
        transformed_feature_names[variance_mask]
    )

    # Apply feature selection mask
    selection_mask = (
        model.named_steps["feature_selection"]
        .get_support()
    )

    selected_feature_names = (
        variance_feature_names[selection_mask]
    )

    print("\n=== SELECTED FEATURES ===")
    print("Total transformed features:", len(transformed_feature_names))
    print("After variance filter:", len(variance_feature_names))
    print("Selected feature count:", len(selected_feature_names))

    for feature in selected_feature_names:
        print("-", feature)

    return model


# =====================================================
# 9. MAIN CLASSIFICATION
# =====================================================

def do_classification(df: pd.DataFrame):

    X = get_draft_data(df)
    y = get_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model = create_pipeline(
        X_train,
        percentile=50,
        C=0.1
    )

    print("\n=== DATASET INFORMATION ===")
    print("Total samples:", len(X))
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Original features:", X_train.shape[1])

    # Tune feature selection and regularization
    model = tune_model(
        model,
        X_train,
        y_train
    )

    # Evaluate on unseen test data
    model = train_logistic_regression(
        model,
        X_train,
        X_test,
        y_train,
        y_test
    )

    return model


# =====================================================
# 10. MAIN
# =====================================================

def main():

    df = pd.read_csv("Match.csv")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Compare feature groups
    compare_features_cv(df)

    # Train and evaluate model
    do_classification(df)


if __name__ == "__main__":
    main()
