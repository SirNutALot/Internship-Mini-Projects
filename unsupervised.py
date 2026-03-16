import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("customer_segmentation.csv")

#EDA
print(df.head())
print(df.shape)
print(df.columns)
print(df.isnull().sum())

#Remove unnecessary stuff
df = df.drop(['ID','Dt_Customer','Z_CostContact','Z_Revenue','Response'], axis=1)
le = LabelEncoder()
df['Education'] = le.fit_transform(df['Education'])
df['Marital_Status'] = le.fit_transform(df['Marital_Status'])
df['Income'] = df['Income'].fillna(df['Income'].mean())
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

#k-means clustering
wcss = []
for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
plt.plot(range(1,11), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("K-Means Clustering")
plt.show()
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df['Cluster'] = clusters

#evaluation metric
score = silhouette_score(X_scaled, clusters)
print("Silhouette Score:", score)
#cluster statistics
print("\nCluster Statistics:")
print(df.groupby('Cluster').mean())
#visualization
df_plot = df[df['Income'] < 200000]

plt.scatter(df_plot['Income'], df_plot['MntWines'], c=df_plot['Cluster'])
plt.xlabel("Income")
plt.ylabel("Wine Spending")
plt.title("Customer Segments")
plt.show()

# 4 clusters, silhouette score = 0.16 normal for this kind of customer segmentation model due to overlapping in data