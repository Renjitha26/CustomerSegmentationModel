# Problem Statement : Customer Segmentation - Group similar customers based on spending behavior so business can target them differently.

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Step 2: Load Data
df = pd.read_csv("Mall_Customers.csv")
print(df.head())

# Step 3: Explore Data
print(df.info())
print(df.describe())
print(df.columns)
print(df.isnull().sum())

# Step 4: Select Features
X = df[[ 'Annual Income (k$)', 'Spending Score (1-100)']] # Double Brackets : Multiple columns

# Step 5: Feature Scaling 
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# STEP 6: Find Best K (Elbow Method)
wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# STEP 7: Plot Elbow Graph
print(wcss);
plt.plot(range(1,11), wcss, marker='o')
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# STEP 8: Train Final Model
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters

df.head(3)

# STEP 9: Evaluate with Silhouette Score
score = silhouette_score(X_scaled, clusters)
print("Silhouette Score:", score)

# STEP 10: Visualize Final Clusters
plt.figure(figsize=(10,6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    data=df,
    s=100
)

plt.title("Customer Segments")
plt.show()