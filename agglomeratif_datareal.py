import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.cluster import AgglomerativeClustering

# Baca data
komoditi="Beras Premium"                                    #nama komoditi
titiksurvey = pd.read_excel("Dataset Beras Premium.xlsx")   #nama file
data = titiksurvey[komoditi].to_numpy()              

# Scatter sebelum clustering
x = np.ones_like(data)

# --- Agglomerative Clustering (Ward linkage) ---
data_reshaped = data.reshape(-1, 1)
agg = AgglomerativeClustering(n_clusters=3, linkage="ward")  # bisa juga 'single', 'complete', 'average'
labels = agg.fit_predict(data_reshaped)

# Kelompokkan data sesuai cluster
clusters = [data[labels == i].ravel() for i in range(3)]

# --- Subplots: 2 baris × 2 kolom
fig, axes = plt.subplots(2, 2, figsize=(12,8))

# Scatter plot asli
axes[0,0].scatter(x, data, color="blue", alpha=0.7)
axes[0,0].set_title("Scatter Plot Harga (Asli)")
axes[0,0].set_xlim(0.5, 1.5)
axes[0,0].set_xticks([1])
axes[0,0].set_xticklabels(["Beras Premium"])
axes[0,0].set_ylabel("Harga")

# Scatter plot clustering Hierarchical
axes[0,1].scatter(x, data, c=labels, cmap="viridis", alpha=0.7)
axes[0,1].set_title("Scatter Plot Harga (Hierarchical)")
axes[0,1].set_xlim(0.5, 1.5)
axes[0,1].set_xticks([1])
axes[0,1].set_xticklabels(["Beras Premium"])
axes[0,1].set_ylabel("Harga")

# Boxplot hasil cluster
axes[1,0].boxplot(clusters, labels=[f"Cluster {i}" for i in range(1,4)])
axes[1,0].set_title("Boxplot Harga per Cluster (Hierarchical)")
axes[1,0].set_ylabel("Harga")
axes[1,0].grid(False)

# Bar chart frekuensi harga
freq = pd.Series(data).value_counts().sort_index()
axes[1,1].bar(range(len(freq)), freq.values, color="skyblue", edgecolor="black", alpha=0.7, width=0.6)
axes[1,1].set_xticks(range(len(freq)))
axes[1,1].set_xticklabels(freq.index, rotation=45)
axes[1,1].set_title("Bar Chart Frekuensi Harga")
axes[1,1].set_xlabel("Harga")
axes[1,1].set_ylabel("Frekuensi")

plt.suptitle("Analisis Harga Beras Premium (Hierarchical Clustering)", fontsize=14)
plt.tight_layout()
plt.show()

# Tambahkan hasil cluster ke dataframe
titiksurvey['Cluster'] = labels
titiksurvey.to_excel("Hasil Klaster Hierarchical.xlsx", index=False)

# Median tiap cluster (pakai nilai asli terdekat)
closest_median = []
for i in range(3):
    cluster_data = np.sort(data[labels == i].ravel())
    median_val = np.median(cluster_data)
    closest_median.append(cluster_data[np.argmin(np.abs(cluster_data - median_val))])
    print(f"Cluster {i+1}: titik tengah = {closest_median[i]}")

    # Tampilkan baris dataframe yang jadi median cluster
    indeks = titiksurvey.index[titiksurvey["Beras Premium"] == closest_median[i]].tolist()
    print(f"\nCENTER CLUSTER {i+1}")
    print(titiksurvey.iloc[indeks])

# Evaluasi dengan Silhouette Score 
from sklearn.metrics import silhouette_score   
sil_score = silhouette_score(data_reshaped, labels)
print(f"Silhouette Score: {sil_score:.4f}")

# Tambahkan hasil cluster ke dataframe
titiksurvey['Cluster'] = labels
datacenter = pd.DataFrame(closest_median, columns=["Titik center"])
evalscore = pd.DataFrame([sil_score], columns=["Silhouette Score"])
with pd.ExcelWriter("Hasil Klaster KMeans.xlsx", engine="openpyxl") as writer:
    titiksurvey.to_excel(writer, sheet_name="Hasil cluster", index=False)
    datacenter.to_excel(writer, sheet_name="Data center", index=False)
    evalscore.to_excel(writer, sheet_name="Silhouette Score", index=False)

