from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/run_dbscan', methods=['POST'])
def run_dbscan():
    try:
        file = request.files['file']
        eps = float(request.form.get('eps', 0.5))
        min_samples = int(request.form.get('min_samples', 5))

        df = pd.read_csv(file)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) < 2:
            return jsonify({'error': 'CSV needs at least 2 numeric columns'})

        X = df[numeric_cols[:2]].dropna()

        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X)

        # Find core, border, noise points
        core_indices = set(db.core_sample_indices_)
        point_types = []
        for i in range(len(X)):
            if labels[i] == -1:
                point_types.append('Noise')
            elif i in core_indices:
                point_types.append('Core')
            else:
                point_types.append('Border')

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        n_core = len(core_indices)
        n_border = len(X) - n_noise - n_core

        result = {
            'x': X.iloc[:, 0].tolist(),
            'y': X.iloc[:, 1].tolist(),
            'labels': labels.tolist(),
            'point_types': point_types,
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'n_core': n_core,
            'n_border': n_border,
            'col_x': numeric_cols[0],
            'col_y': numeric_cols[1]
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)