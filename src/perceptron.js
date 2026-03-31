// perceptron.js — Perceptron and linear classifiers

export class Perceptron {
  constructor(nFeatures, learningRate = 0.01) {
    this.weights = new Float64Array(nFeatures);
    this.bias = 0;
    this.lr = learningRate;
  }

  predict(x) {
    let sum = this.bias;
    for (let i = 0; i < this.weights.length; i++) sum += this.weights[i] * x[i];
    return sum >= 0 ? 1 : 0;
  }

  predictRaw(x) {
    let sum = this.bias;
    for (let i = 0; i < this.weights.length; i++) sum += this.weights[i] * x[i];
    return sum;
  }

  fit(X, y, epochs = 100) {
    const errors = [];
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalError = 0;
      for (let i = 0; i < X.length; i++) {
        const prediction = this.predict(X[i]);
        const error = y[i] - prediction;
        totalError += Math.abs(error);
        // Update weights
        for (let j = 0; j < this.weights.length; j++) {
          this.weights[j] += this.lr * error * X[i][j];
        }
        this.bias += this.lr * error;
      }
      errors.push(totalError);
      if (totalError === 0) break; // Converged
    }
    return errors;
  }

  accuracy(X, y) {
    let correct = 0;
    for (let i = 0; i < X.length; i++) {
      if (this.predict(X[i]) === y[i]) correct++;
    }
    return correct / X.length;
  }
}

// Logistic regression (sigmoid output)
export class LogisticRegression {
  constructor(nFeatures, learningRate = 0.01) {
    this.weights = new Float64Array(nFeatures);
    this.bias = 0;
    this.lr = learningRate;
  }

  sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  predictProba(x) {
    let z = this.bias;
    for (let i = 0; i < this.weights.length; i++) z += this.weights[i] * x[i];
    return this.sigmoid(z);
  }

  predict(x, threshold = 0.5) {
    return this.predictProba(x) >= threshold ? 1 : 0;
  }

  fit(X, y, epochs = 100) {
    const losses = [];
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalLoss = 0;
      for (let i = 0; i < X.length; i++) {
        const p = this.predictProba(X[i]);
        const error = y[i] - p;
        totalLoss += -y[i] * Math.log(p + 1e-15) - (1 - y[i]) * Math.log(1 - p + 1e-15);
        for (let j = 0; j < this.weights.length; j++) {
          this.weights[j] += this.lr * error * X[i][j];
        }
        this.bias += this.lr * error;
      }
      losses.push(totalLoss / X.length);
    }
    return losses;
  }

  accuracy(X, y) {
    let correct = 0;
    for (let i = 0; i < X.length; i++) if (this.predict(X[i]) === y[i]) correct++;
    return correct / X.length;
  }
}

// KNN classifier
export class KNN {
  constructor(k = 3) { this.k = k; this._data = []; this._labels = []; }

  fit(X, y) { this._data = X; this._labels = y; }

  predict(x) {
    const distances = this._data.map((point, i) => ({
      dist: Math.sqrt(point.reduce((sum, v, j) => sum + (v - x[j]) ** 2, 0)),
      label: this._labels[i],
    }));
    distances.sort((a, b) => a.dist - b.dist);
    const kNearest = distances.slice(0, this.k);
    const votes = {};
    for (const { label } of kNearest) votes[label] = (votes[label] || 0) + 1;
    return Number(Object.entries(votes).sort((a, b) => b[1] - a[1])[0][0]);
  }

  accuracy(X, y) {
    let correct = 0;
    for (let i = 0; i < X.length; i++) if (this.predict(X[i]) === y[i]) correct++;
    return correct / X.length;
  }
}

// Feature scaling
export function normalize(X) {
  const nFeatures = X[0].length;
  const mins = new Array(nFeatures).fill(Infinity);
  const maxs = new Array(nFeatures).fill(-Infinity);
  for (const row of X) for (let j = 0; j < nFeatures; j++) { mins[j] = Math.min(mins[j], row[j]); maxs[j] = Math.max(maxs[j], row[j]); }
  return X.map(row => row.map((v, j) => maxs[j] === mins[j] ? 0 : (v - mins[j]) / (maxs[j] - mins[j])));
}

export function standardize(X) {
  const nFeatures = X[0].length;
  const means = new Array(nFeatures).fill(0);
  const stds = new Array(nFeatures).fill(0);
  for (const row of X) for (let j = 0; j < nFeatures; j++) means[j] += row[j];
  for (let j = 0; j < nFeatures; j++) means[j] /= X.length;
  for (const row of X) for (let j = 0; j < nFeatures; j++) stds[j] += (row[j] - means[j]) ** 2;
  for (let j = 0; j < nFeatures; j++) stds[j] = Math.sqrt(stds[j] / X.length);
  return X.map(row => row.map((v, j) => stds[j] === 0 ? 0 : (v - means[j]) / stds[j]));
}
