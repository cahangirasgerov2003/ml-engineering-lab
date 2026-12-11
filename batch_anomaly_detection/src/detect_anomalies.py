import datetime

import numpy as np
import pandas as pd

generator = np.random.default_rng(seed=42)

# Define simulate ride data function
def simulate_ride_distances():
    ride_distances = np.concatenate((
            generator.uniform(5, 15, 370),
            generator.uniform(20, 30, 10),
            generator.uniform(5, 15, 10),
            generator.uniform(5, 15, 10)
    ))

    distance_categories = np.concatenate((
        np.repeat("Normal", 370),
        np.repeat("Long", 10),
        np.repeat("Normal", 10),
        np.repeat("Normal", 10)
    ))

    return ride_distances, distance_categories


def simulate_ride_speeds():
    ride_speeds = np.concatenate((
        generator.normal(30, 5, 370),
        generator.normal(30, 5, 10),
        generator.normal(50, 10, 10),
        generator.normal(20, 5, 10)
    ))

    speed_categories = np.concatenate((
        np.repeat("Normal", 370),
        np.repeat("Normal", 10),
        np.repeat("High", 10),
        np.repeat("Low", 10)
    ))

    return ride_speeds, speed_categories


def simulate_ride_data():
    ride_distances, distance_categories = simulate_ride_distances()
    ride_speeds, speed_categories = simulate_ride_speeds()
    ride_times = ride_distances/ride_speeds

    df = pd.DataFrame({
        "distance": ride_distances,
        "speed": ride_speeds,
        "time": ride_times,
        "distance_category": distance_categories,
        "speed_category": speed_categories
    })

    ride_ids = datetime.datetime.now().strftime("%Y%m%d") + df.index.astype(str)  
    df["id"] = ride_ids

    return df

# Clustering with DBSCAN

from sklearn import metrics
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


def detect_ride_anomalies(data, show_plot = True):
    features = data[["distance", "time"]]
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(features)

    db = DBSCAN(eps=0.3, min_samples=10).fit(scaled_data)

    labels = db.labels_
    core_point_mask = np.zeros_like(a=labels, dtype=bool)
    core_point_mask[db.core_sample_indices_] = True

    clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noises = list(labels).count(-1)

    non_noises_mask = labels != -1
    filtered_labels = labels[non_noises_mask]
    filtered_scaled_data = scaled_data[non_noises_mask]

    if len(filtered_labels) > clusters >= 2:
        silhouette = metrics.silhouette_score(filtered_scaled_data, filtered_labels)
    else:
        silhouette = None
        print("Silhouette Score cannot be calculated.")


    distance_result = pd.crosstab(
        data["distance_category"],
        labels,
        rownames=["Distance type"],
        colnames=["DBSCAN labels"]
    )

    speed_result = pd.crosstab(
        data["speed_category"],
        labels,
        rownames=["Speed type"],
        colnames=["DBSCAN labels"]
    )

    print("Distance Category vs DBSCAN Labels:")
    print(distance_result)

    print("\nSpeed Category vs DBSCAN Labels:")
    print(speed_result)

    run_metadata = {
        "clusters" : clusters,
        "noises": noises,
        "labels": labels,
        "silhouetteCoefficient": silhouette
    }

    if show_plot:
        print("The plotting has begun ...") 
        plot_cluster_results(scaled_data, labels, core_point_mask, clusters)
    else :
        pass


    return run_metadata

import matplotlib.pyplot as plt


def plot_cluster_results(scaled_data, labels, core_point_mask, clusters):
    fig = plt.figure(figsize=(10, 10))  # noqa: F841
    unique_labels = np.unique(labels)

    # Generator expression
    colors = (plt.cm.cool(each) for each in np.linspace(0, 1, len(unique_labels)))

    for unique_label, color in zip(unique_labels, colors):
        if(unique_label == -1):
            color = [0, 0, 0, 1]

        current_cluster_mask = (labels == unique_label)

        current_cluster_core_points = scaled_data[current_cluster_mask & core_point_mask]

        plt.plot(current_cluster_core_points[:, 0], current_cluster_core_points[:, 1], marker = "o", markeredgecolor = "black", markerfacecolor = color, markersize = 15, markeredgewidth = 2)     

        current_cluster_border_points = scaled_data[current_cluster_mask & ~core_point_mask]

        plt.plot(current_cluster_border_points[:, 0], current_cluster_border_points[:, 1], marker = "^", markeredgecolor = "gray" if unique_label == -1 else "black", markerfacecolor = "black" if unique_label == -1 else "red", markersize = 12, markeredgewidth = 2)     


    plt.xlabel("Standart scaled ride distance")
    plt.ylabel("Standart scaled ride time")
    # f string
    plt.title(f"Number of clusters = {clusters}")
    plt.savefig("./src/images/anomaly-detection.png")
    plt.show()

    
import logging
import os

logging.basicConfig()
logging.getLogger().setLevel(level=logging.INFO)

if __name__ == "__main__":
    file_name = "ride_data"
    if os.path.exists(file_name):
       logging.info("Ride information was read from the CSV file...")  # noqa: LOG015
       df = pd.read_csv("./src/data/ride_data.csv")
    else:
        logging.info("Driving data was artificially generated...")  # noqa: LOG015
        df = simulate_ride_data()
        df.to_csv("./src/data/" + file_name + ".csv", index=False)

        logging.info("Detect ride anamalies...")  # noqa: LOG015
        run_metadata = detect_ride_anomalies(data=df, show_plot=True)

        df["label"] = run_metadata["labels"]
        logging.info("Anomaly detection results are recorded in JSON format...")  # noqa: LOG015
        df.to_json("./src/json/" + "ride_json" + ".json", index=False, orient="records")
