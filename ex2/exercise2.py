import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples

# TODO: Load the dataset
X = pd.read_csv('clustering.csv')

# TODO: Define the range of clusters to test
cluster_range = [i for i in range(2, 11)]

print(cluster_range)

# Create a single-row figure with multiple columns for side-by-side silhouette plots
fig, axes = plt.subplots(len(cluster_range), 2, figsize=(12, 6 * (len(cluster_range)//2))) 
axes = axes.flatten()  # Flatten the 2D array for easier indexing

for idx, n_clusters in enumerate(cluster_range):
    ax1 = axes[idx]  # Select the subplot for the current cluster count

    # Set silhouette plot limits
    ax1.set_xlim([-0.1, 1.1])
    ax1.set_ylim([0, len(X) + (n_clusters + 1) * 11])

    # TODO: Create and fit the Agglomerative Clustering model
    model = AgglomerativeClustering(n_clusters)
    labels = model.fit_predict(X)

    # TODO: Compute silhouette score
    silhouette_avg = silhouette_score(X, labels)
    print(f"For n_clusters = {n_clusters}, the average silhouette score is: {silhouette_avg:.4f}")

    # TODO: Compute silhouette scores for each sample
    sample_silhouette_values = silhouette_samples(X, labels)

    y_lower = 10
    for i in range(n_clusters):
        # Extract silhouette scores for the i-th cluster
        ith_cluster_silhouette_values = sample_silhouette_values[labels == i]
        ith_cluster_silhouette_values.sort()

        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i

        color = cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values,
                          facecolor=color, edgecolor=color, alpha=0.7)

        ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
        y_lower = y_upper + 10

    ax1.set_title(f"Silhouette Plot (k={n_clusters})")
    ax1.set_xlabel("Silhouette Coefficient")
    ax1.set_ylabel("Cluster Label" if idx % 2 == 0 else "")  # Only left plots have labels
    ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
    ax1.set_yticks([])  # Remove y-axis labels for clarity

# Hide any unused subplots (if the number of clusters is odd)
for i in range(len(cluster_range), len(axes)):
    fig.delaxes(axes[i])  # Remove empty subplots

# Improve layout & spacing
plt.tight_layout()
plt.subplots_adjust(hspace=0.5, wspace=0.2)  # Increase vertical spacing

plt.show()  # Show all plots together
