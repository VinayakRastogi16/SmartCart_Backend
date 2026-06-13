import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

def load_and_preprocess():
    df = pd.read_csv('data/smartcart_customers.csv')

    # Fill missing
    df['Income'] = df['Income'].fillna(df['Income'].median())

    # Feature engineering
    df['Age'] = 2026 - df['Year_Birth']
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True)
    df['Tenure'] = (df['Dt_Customer'].max() - df['Dt_Customer']).dt.days
    df['Total_Spending'] = df[['MntWines','MntFruits','MntMeatProducts',
                                'MntFishProducts','MntSweetProducts','MntGoldProds']].sum(axis=1)
    df['Total_Children'] = df['Kidhome'] + df['Teenhome']
    df['Education'] = df['Education'].replace({
        'Basic':'Undergraduate','2n Cycle':'Undergraduate',
        'Graduation':'Graduate','Master':'Postgraduate','PhD':'Postgraduate'
    })
    df['Living_With'] = df['Marital_Status'].replace({
        'Married':'Partner','Together':'Partner',
        'Single':'Alone','Divorced':'Alone',
        'Widow':'Alone','Absurd':'Alone','YOLO':'Alone'
    })

    # Remove outliers
    df = df[(df['Age'] < 90) & (df['Income'] < 600_000)]

    # Drop raw cols
    drop_cols = ['ID','Year_Birth','Marital_Status','Kidhome','Teenhome',
                 'Dt_Customer','MntWines','MntFruits','MntMeatProducts',
                 'MntFishProducts','MntSweetProducts','MntGoldProds']
    df = df.drop(columns=drop_cols)

    # Encode categoricals
    ohe = OneHotEncoder(sparse_output=False)
    cat_encoded = ohe.fit_transform(df[['Education','Living_With']])
    cat_df = pd.DataFrame(cat_encoded,
                          columns=ohe.get_feature_names_out(['Education','Living_With']),
                          index=df.index)
    df = pd.concat([df.drop(columns=['Education','Living_With']), cat_df], axis=1)

    return df


def run_clustering(k=4, algorithm='kmeans'):
    df = load_and_preprocess()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    # 3 components for both clustering AND 3D viz
    pca3 = PCA(n_components=3, random_state=42)
    X_pca3 = pca3.fit_transform(X_scaled)

    if algorithm == 'kmeans':
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage='ward')

    labels = model.fit_predict(X_pca3)

    # ── points: now include pc3 ──
    points = []
    for i in range(len(X_pca3)):
        points.append({
            'pc1': round(float(X_pca3[i][0]), 4),
            'pc2': round(float(X_pca3[i][1]), 4),
            'pc3': round(float(X_pca3[i][2]), 4),  # ← NEW
            'cluster': int(labels[i])
        })

    # ── per-sample silhouette scores ──
    from sklearn.metrics import silhouette_samples, silhouette_score
    sil_score = round(silhouette_score(X_pca3, labels), 4) if k > 1 else 0
    sil_samples = silhouette_samples(X_pca3, labels).tolist() if k > 1 else []
    sil_samples = [round(s, 4) for s in sil_samples]

    # ── cluster summary ──
    df['cluster'] = labels
    summary = df.groupby('cluster')[['Income', 'Total_Spending', 'Age',
                                      'Total_Children', 'NumWebPurchases',
                                      'NumStorePurchases']].mean().round(1)

    km_inertia = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_pca3)

    return {
        'points': points,
        'summary': summary.to_dict(orient='index'),
        'inertia': round(km_inertia.inertia_, 2),
        'silhouette': sil_score,
        'sil_samples': sil_samples,   # ← NEW
        'labels': labels.tolist(),    # ← NEW
        'n_customers': len(df),
        'k': k,
        'algorithm': algorithm
    }

def get_elbow_data():
    df = load_and_preprocess()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    pca3 = PCA(n_components=3, random_state=42)
    X_pca3 = pca3.fit_transform(X_scaled)

    results = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_pca3)
        sil = silhouette_score(X_pca3, km.labels_)
        results.append({
            'k': k,
            'wcss': round(km.inertia_, 2),
            'silhouette': round(sil, 4)   # ← already there, confirm it's included
        })
    return results


def get_spending_breakdown():
    df = pd.read_csv('data/smartcart_customers.csv')
    cats = {
        'Wines': int(df['MntWines'].sum()),
        'Meat':  int(df['MntMeatProducts'].sum()),
        'Gold':  int(df['MntGoldProds'].sum()),
        'Fish':  int(df['MntFishProducts'].sum()),
        'Sweets':int(df['MntSweetProducts'].sum()),
        'Fruits':int(df['MntFruits'].sum()),
    }
    return cats