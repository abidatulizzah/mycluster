import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn_extra.cluster import KMedoids  # beda dari KMeans

# Baca data
komoditi="Beras Premium"                                    #nama komoditi
titiksurvey = pd.read_excel("Dataset Beras Premium.xlsx")   #nama file
data = titiksurvey[komoditi].to_numpy()              

# Scatter sebelum clustering
x = np.ones_like(data)

# --- KMedoids ---
data_reshaped = data.reshape(-1, 1)
kmedoids = KMedoids(n_clusters=3, random_state=0).fit(data_reshaped)
labels = kmedoids.labels_
medoids = kmedoids.cluster_centers_  # pusat cluster (medoid)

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

# Scatter plot clustering KMedoids
axes[0,1].scatter(x, data, c=labels, cmap="viridis", alpha=0.7)
#axes[0,1].scatter(np.ones_like(medoids), medoids, color="red", marker="X", s=100, label="Medoid")
axes[0,1].set_title("Scatter Plot Harga (K-Medoids)")
axes[0,1].set_xlim(0.5, 1.5)
axes[0,1].set_xticks([1])
axes[0,1].set_xticklabels(["Beras Premium"])
axes[0,1].set_ylabel("Harga")
axes[0,1].legend()

# Boxplot hasil cluster
axes[1,0].boxplot(clusters, labels=[f"Cluster {i}" for i in range(1,4)])
axes[1,0].set_title("Boxplot Harga per Cluster")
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

plt.suptitle("Analisis Harga Beras Premium (K-Medoids)", fontsize=14)
plt.tight_layout()
plt.show()

# Tambahkan hasil cluster ke dataframe
titiksurvey['Cluster'] = labels
titiksurvey.to_excel("Hasil Klaster KMedoids.xlsx", index=False)

# Cetak medoid per cluster
for i, closest_median in enumerate(medoids, 1):
    print(f"Cluster {i} → Medoid = {closest_median[0]}")


# # Evaluasi dengan Silhouette Score 
# from sklearn.metrics import silhouette_score   
# sil_score = silhouette_score(data_reshaped, labels)
# print(f"Silhouette Score: {sil_score:.4f}")

# Tambahkan hasil cluster ke dataframe
titiksurvey['Cluster'] = labels
datacenter = pd.DataFrame(closest_median, columns=["Titik center"])
# evalscore = pd.DataFrame([sil_score], columns=["Silhouette Score"])
with pd.ExcelWriter("Hasil Klaster KMeans.xlsx", engine="openpyxl") as writer:
    titiksurvey.to_excel(writer, sheet_name="Hasil cluster", index=False)
    datacenter.to_excel(writer, sheet_name="Data center", index=False)
    # evalscore.to_excel(writer, sheet_name="Silhouette Score", index=False)

