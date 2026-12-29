# DBSCAN Clustering for Car Segmentation

## 1. Project overview

This project applies **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** to a CarDekho used-car dataset. The goal is to group cars with similar numerical characteristics and identify observations that do not belong to dense groups.

Unlike algorithms such as K-Means, DBSCAN does not require the number of clusters to be specified in advance. It can discover clusters with irregular shapes and label isolated observations as noise.

**Important:** A DBSCAN noise point is not automatically a bad record or a confirmed anomaly. It is simply a point that does not meet the density requirements for the selected `eps` and `min_samples` values.

## 2. Dataset

Expected input file: `cardekho_imputated.csv`

The dataset used for this project contains CarDekho vehicle information, including fields such as:

- `car_name`
- `brand`
- `model`
- `vehicle_age`
- `km_driven`
- `seller_type`
- `fuel_type`
- `transmission_type`
- `mileage`
- `engine`
- `max_power`
- `seats`
- `selling_price`

The notebook checks which expected numerical features are available before modelling.

## 3. Features used for clustering

The default numerical feature set is:

| Feature | Description |
|---|---|
| `vehicle_age` | Age of the vehicle |
| `km_driven` | Distance driven |
| `mileage` | Vehicle mileage |
| `engine` | Engine capacity |
| `max_power` | Maximum engine power |
| `seats` | Number of seats |
| `selling_price` | Selling price |

Categorical fields such as brand, fuel type, and transmission type are used for post-clustering interpretation only; they are not included in the DBSCAN distance calculation.

## 4. Technologies and libraries

- Python 3
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Google Colab (recommended execution environment)

## 5. Project workflow

1. **Load data:** Upload the CSV in Google Colab or read it from the local project directory.
2. **Inspect data:** Review shape, columns, data types, descriptive statistics, missing values, and duplicates.
3. **Clean data:** Remove duplicate rows and an exported `Unnamed: 0` index column when present.
4. **Prepare features:** Convert selected columns to numeric values, handle missing values using medians, and remove rows with no usable selected features.
5. **Explore data:** Generate histograms, a correlation heatmap, and boxplots.
6. **Scale features:** Apply `StandardScaler` so that features measured in different units have comparable influence on distance.
7. **Choose `eps`:** Inspect the k-distance graph to identify a possible distance threshold.
8. **Cluster:** Fit DBSCAN using the selected `eps` and `min_samples`.
9. **Visualize:** Plot cluster counts and a two-dimensional PCA projection.
10. **Profile:** Compare average numerical characteristics and inspect categorical distributions by cluster.
11. **Inspect noise:** Review records labelled `-1`.
12. **Evaluate and tune:** Calculate a silhouette score when possible and compare several `eps` values.
13. **Export:** Save cluster labels, cluster profiles, and parameter comparison tables.

## 6. DBSCAN parameters

The notebook starts with:

```python
eps_value = 1.5
min_samples = 10
```

- **`eps`:** Maximum neighbourhood distance for points to be considered neighbours.
- **`min_samples`:** Minimum number of observations in a point's neighbourhood (including the point itself) for it to qualify as a core point.

These are initial values, not guaranteed optimal settings. The appropriate values depend on the dataset, scaling, and intended segmentation. Review the k-distance graph and the parameter comparison table. If almost all records are noise, consider testing a larger `eps`; if most records collapse into one cluster, test a smaller `eps`. Always validate the resulting groups for practical meaning.

## 7. How to run

### Option A: Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `DBSCAN_Car_Segmentation.ipynb`.
3. Run the notebook cells from top to bottom.
4. When prompted, upload `cardekho_imputated.csv`.
5. Review the charts, cluster summary, and generated output files.

### Option B: Local Jupyter Notebook

1. Install Python 3.
2. Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

3. Keep `DBSCAN_Car_Segmentation.ipynb` and `cardekho_imputated.csv` in the same directory.
4. Start Jupyter:

```bash
jupyter notebook
```

5. Open the notebook and run all cells. The notebook uses the local CSV fallback when Google Colab is not available.

## 8. Output files

After successful execution, the notebook generates:

| File | Description |
|---|---|
| `DBSCAN_Car_Segmentation_Results.csv` | Original rows with `Cluster`, `PCA1`, and `PCA2` columns |
| `DBSCAN_Cluster_Profile.csv` | Mean numerical feature values for each non-noise cluster |
| `DBSCAN_EPS_Comparison.csv` | Number of clusters and noise percentage for each tested `eps` value |

**Cluster label interpretation:**

- `0`, `1`, `2`, etc. — DBSCAN cluster identifiers.
- `-1` — Noise points not assigned to a dense cluster.

Cluster numbers are arbitrary identifiers; cluster `0` is not inherently better or more important than cluster `1`.

## 9. Evaluation

The notebook calculates the silhouette score only when at least two non-noise clusters are present. Noise points are excluded from that calculation.

The silhouette score should not be used alone. Also consider:

- Number and size of clusters
- Percentage of noise points
- Whether cluster profiles are meaningfully different
- Whether results remain reasonable under nearby parameter settings
- Whether the segments make sense for the intended business use

## 10. Possible applications

Potential applications of car segmentation include:

- Understanding groups of vehicles with similar age, mileage, power, and price characteristics
- Exploring differences between vehicle segments
- Supporting used-car inventory analysis
- Identifying unusual listings for manual review
- Providing exploratory insights for pricing and marketing teams

These are possible uses of the analysis, not claims that the model proves a vehicle is mispriced or defective.

## 11. Limitations

- DBSCAN is sensitive to `eps`, `min_samples`, and feature scaling.
- Euclidean distance may not represent every business notion of car similarity.
- Skewed variables and extreme values can affect neighbourhood distances.
- The current model uses numerical features only; categorical similarity is not directly represented in the clustering distance.
- PCA is used only to visualize the clusters in two dimensions and can hide information from the original feature space.
- Noise points require domain review before being treated as anomalies.

## 12. Project conclusion

This project demonstrates an end-to-end density-based clustering workflow on used-car data. It combines exploratory data analysis, feature scaling, DBSCAN clustering, PCA visualization, cluster profiling, noise inspection, parameter comparison, and CSV export.

The final number of clusters and noise observations should be reported from the actual notebook output after selecting and validating suitable DBSCAN parameters.
