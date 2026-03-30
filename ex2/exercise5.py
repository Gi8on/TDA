import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples

X = pd.read_csv('clustering.csv')

cluster_range = [i for i in range(2, 11)]

fig, axes = plt.subplots(len(cluster_range), 2, figsize=(12, 6 * (len(cluster_range)//2)))
axes = axes.flatten()

fig2, axes2 = plt.subplots(len(cluster_range), 2, figsize=(13, 20)) 
axes2 = axes2.flatten()


for idx, n_clusters in enumerate(cluster_range):

    model = KMeans(n_clusters)
    labels = model.fit_predict(X)

    silhouette_avg = silhouette_score(X, labels)
    print(f"For n_clusters = {n_clusters}, the average silhouette score is: {silhouette_avg:.4f}")

    sample_silhouette_values = silhouette_samples(X, labels)

    ax1 = axes[idx]
    ax2 = axes2[idx]

    ax1.set_xlim([-0.1, 1.1])
    ax1.set_ylim([0, len(X) + (n_clusters + 1) * 11])

    ax2.set_xlim([-10, 10])
    ax2.set_ylim([-10, 10])
    ax2.set_aspect('equal')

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

        points = X[labels == i]
        x = points['Feature_1']
        y = points['Feature_2']

        ax2.scatter(x, y, color=color)

    ax1.set_title(f"Silhouette Plot (k={n_clusters})")
    ax1.set_xlabel("Silhouette Coefficient")
    ax1.set_ylabel("Cluster Label" if idx % 2 == 0 else "")  # Only left plots have labels
    ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
    ax1.set_yticks([])  # Remove y-axis labels for clarity

    ax2.set_title(f"Scatter Plot (k={n_clusters})")
    ax2.set_xlabel("Feature 1")
    ax2.set_ylabel("Feature 2" if idx % 2 == 0 else "")  # Only left plots have labels


# lets see what DBSCAN tells us
model = DBSCAN(eps=1) # value of eta chosen arbitrarily
labels = model.fit_predict(X)

N = len(labels)

# number of clusters:
print(f"clusters are: {np.unique(labels)}")

# ouliers
prop_of_outliers = (labels == -1).sum() / N
print(f"proportion of outliers: {prop_of_outliers:.4f}")

fig3 = plt.figure(figsize=(12, 12))
plt.title("DBSCAN")
plt.scatter(X['Feature_1'], X["Feature_2"], c=labels)

# k means with k=3 bcos it gave best scores
model = KMeans(3)
labels = model.fit_predict(X)

fig4 = plt.figure(figsize=(12, 12))
plt.title("kmeans with k = 3")
plt.scatter(X['Feature_1'], X["Feature_2"], c=labels)


# Hide any unused subplots (if the number of clusters is odd)
for i in range(len(cluster_range), len(axes)):
    fig.delaxes(axes[i])  # Remove empty subplots
    fig2.delaxes(axes2[i])  # Remove empty subplots

# Improve layout & spacing
fig.tight_layout()
fig.subplots_adjust(hspace=0.1, wspace=0.1)
# fig2.tight_layout()
# fig2.subplots_adjust(hspace=0.1, wspace=0.1)  # Increase vertical spacing


plt.show()  # Show all plots together