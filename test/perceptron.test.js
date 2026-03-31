import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { Perceptron, LogisticRegression, KNN, normalize, standardize } from '../src/index.js';

// AND gate data
const AND_X = [[0,0], [0,1], [1,0], [1,1]];
const AND_Y = [0, 0, 0, 1];

// OR gate data
const OR_X = [[0,0], [0,1], [1,0], [1,1]];
const OR_Y = [0, 1, 1, 1];

describe('Perceptron', () => {
  it('should learn AND gate', () => {
    const p = new Perceptron(2, 0.1);
    p.fit(AND_X, AND_Y, 100);
    assert.equal(p.predict([0, 0]), 0);
    assert.equal(p.predict([1, 1]), 1);
    assert.equal(p.accuracy(AND_X, AND_Y), 1.0);
  });
  it('should learn OR gate', () => {
    const p = new Perceptron(2, 0.1);
    p.fit(OR_X, OR_Y, 100);
    assert.equal(p.accuracy(OR_X, OR_Y), 1.0);
  });
  it('should converge (errors decrease)', () => {
    const p = new Perceptron(2, 0.1);
    const errors = p.fit(AND_X, AND_Y, 100);
    assert.ok(errors[errors.length - 1] <= errors[0]);
  });
});

describe('LogisticRegression', () => {
  it('should learn AND gate', () => {
    const lr = new LogisticRegression(2, 0.5);
    lr.fit(AND_X, AND_Y, 1000);
    assert.equal(lr.predict([0, 0]), 0);
    assert.equal(lr.predict([1, 1]), 1);
  });
  it('should output probabilities', () => {
    const lr = new LogisticRegression(2, 0.5);
    lr.fit(AND_X, AND_Y, 1000);
    const p = lr.predictProba([1, 1]);
    assert.ok(p > 0.5);
    assert.ok(p <= 1);
  });
  it('should compute accuracy', () => {
    const lr = new LogisticRegression(2, 0.5);
    lr.fit(OR_X, OR_Y, 1000);
    assert.ok(lr.accuracy(OR_X, OR_Y) >= 0.75);
  });
});

describe('KNN', () => {
  it('should classify nearest neighbors', () => {
    const knn = new KNN(3);
    knn.fit([[0,0],[0,1],[1,0],[1,1],[0,0.1],[0.1,0]], [0,1,1,1,0,0]);
    assert.equal(knn.predict([0, 0]), 0);
    assert.equal(knn.predict([1, 1]), 1);
  });
  it('should compute accuracy', () => {
    const knn = new KNN(1);
    knn.fit(AND_X, AND_Y);
    assert.equal(knn.accuracy(AND_X, AND_Y), 1.0);
  });
});

describe('normalize', () => {
  it('should scale to [0, 1]', () => {
    const result = normalize([[0, 10], [5, 20], [10, 30]]);
    assert.equal(result[0][0], 0);
    assert.equal(result[2][0], 1);
    assert.equal(result[0][1], 0);
    assert.equal(result[2][1], 1);
  });
});

describe('standardize', () => {
  it('should center around 0', () => {
    const result = standardize([[1], [2], [3]]);
    const mean = result.reduce((s, r) => s + r[0], 0) / result.length;
    assert.ok(Math.abs(mean) < 0.001);
  });
});
