\# FlowGuard — Intelligent Network Traffic Profiling \& Anomaly Detection



\## Project Overview



FlowGuard is a machine learning-based network traffic analytics project designed to analyze network traffic patterns, group similar traffic flows, and identify potentially unusual network activities.



The project uses the CICIDS-2017 dataset and applies unsupervised machine learning techniques for traffic profiling and anomaly detection.



\## Objectives



\- Analyze network traffic patterns.

\- Identify similarities between network traffic flows.

\- Group network traffic using clustering algorithms.

\- Detect potential anomalies using DBSCAN.

\- Visualize traffic patterns and model evaluation results.

\- Provide an interactive dashboard for traffic analysis.



\## Dataset



\*\*CICIDS-2017\*\*



The dataset contains network traffic records representing benign and various attack categories.



The raw dataset is not included in this repository. Users should obtain it from an authorized dataset source before reproducing the analysis.



\## Machine Learning Algorithms



\- K-Means Clustering

\- Hierarchical Clustering

\- DBSCAN Anomaly Detection

\- Principal Component Analysis (PCA)

\- t-SNE Visualization

\- Cosine Similarity Analysis



\## Technology Stack



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- SciPy

\- Matplotlib

\- Seaborn

\- Streamlit

\- Jupyter Notebook



\## Project Structure



```text

FlowGuard/

│

├── dashboard/

│   ├── app.py

│   ├── project\_stats.json

│   ├── traffic\_type.csv

│   ├── day\_traffic.csv

│   ├── cluster\_counts.csv

│   └── top\_labels.csv

│

├── data/

│   ├── raw/

│   └── processed/

│

├── models/

│   ├── kmeans\_pipeline.pkl

│   ├── dbscan\_model.pkl

│   ├── dbscan\_core\_assets.pkl

│   ├── dbscan\_scaler.pkl

│   └── other model files

│

├── notebooks/

├── reports/

├── src/

├── app/

├── .gitignore

├── requirements.txt

└── README.md

```



\## Dashboard Features



1\. Dashboard Overview

2\. Network Traffic Prediction using K-Means

3\. Potential Anomaly Detection using DBSCAN

4\. Model Evaluation

5\. About FlowGuard



\## Running the Dashboard



Clone the repository:



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

```



Navigate to the project directory:



```bash

cd FlowGuard

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate it on Windows:



```bash

.venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Run the dashboard:



```bash

python -m streamlit run dashboard/app.py

```



\## Important Note



DBSCAN does not provide native prediction for unseen records. FlowGuard uses a nearest-core-sample approximation for uploaded traffic data.



Anomaly results represent potentially unusual traffic patterns and should not be treated as confirmed cyberattacks.



\## Future Improvements



\- Improve anomaly detection and evaluation.

\- Add additional machine learning models.

\- Enhance interactive visualizations.

\- Improve model comparison and reporting.

\- Deploy the dashboard online.



\## Author



\*\*Zoya Khan\*\*



B.Tech — Computer Science and Engineering



Interested in Data Science, Machine Learning and Data Analytics.



