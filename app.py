from flask import Flask, jsonify, request
from flask_cors import CORS
from kmeans_service import run_clustering, get_elbow_data, get_spending_breakdown
import pandas as pd
import io

app = Flask(__name__)
CORS(app)  # allow React dev server to call Flask


@app.route('/api/cluster', methods=['POST'])
def cluster():
    body = request.get_json() or {}
    k = int(body.get('k', 4))
    algorithm = body.get('algorithm', 'kmeans')

    if k < 2 or k > 10:
        return jsonify({'error': 'k must be between 2 and 10'}), 400

    result = run_clustering(k=k, algorithm=algorithm)
    return jsonify(result)


@app.route('/api/elbow', methods=['GET'])
def elbow():
    data = get_elbow_data()
    return jsonify(data)


@app.route('/api/spending', methods=['GET'])
def spending():
    data = get_spending_breakdown()
    return jsonify(data)


@app.route('/api/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    try:
        df = pd.read_csv(io.StringIO(file.read().decode('utf-8')))
        return jsonify({
            'message': 'File received',
            'rows': len(df),
            'columns': list(df.columns)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    app.run(debug=True, port=5000)