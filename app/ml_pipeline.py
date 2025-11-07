import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
import joblib

# ---------------- Preprocessing + Training ----------------
def prepare_pipeline(df, target='churn'):
    df = df.copy()

    numeric_features = ['age', 'annual_income', 'spending_score']
    categorical_features = ['gender', 'region']

    # Convert numeric
    for col in numeric_features:
        df[col] = df[col].astype(float)

    # Pipelines
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline([
        ('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    # Full pipeline
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('feature_selection', SelectKBest(score_func=f_classif, k=5)),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    X = df[numeric_features + categorical_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = model_pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(model_pipeline, "model.pkl")
    return model_pipeline


# ---------------- Clustering ----------------
def cluster_customers(df):
    df = df.copy()
    numeric_features = ['age', 'annual_income', 'spending_score']
    categorical_features = ['gender', 'region']

    # Convert numeric
    for col in numeric_features:
        df[col] = df[col].astype(float)

    # Encode categorical
    df_encoded = pd.get_dummies(df[categorical_features], drop_first=True)

    # Scale numeric
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df[numeric_features]), columns=numeric_features)

    # Combine
    X_processed = pd.concat([df_scaled, df_encoded], axis=1)

    # PCA
    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X_processed)

    # KMeans
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X_reduced)

    # DBSCAN
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    db_labels = dbscan.fit_predict(X_reduced)

    return labels, db_labels
