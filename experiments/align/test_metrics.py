import numpy as np
from metrics import linear_cka, mutual_knn, anchor_curve

def test_sanity():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 32)) @ np.diag(np.linspace(3, .3, 32))
    Q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    Y = 2 * X @ Q + 0.01 * rng.standard_normal(X.shape)          # rotated + scaled copy
    Z = rng.standard_normal(X.shape)                              # unrelated
    assert linear_cka(X, Y) > 0.99 and linear_cka(X, Z) < 0.2
    assert mutual_knn(X, Y) > 0.9 and mutual_knn(X, Z) < 0.1
    c = anchor_curve(X, Y, anchors=(64,), seeds=1)
    assert c[("orthogonal", 64)] > 0.99
    assert anchor_curve(X, Z, anchors=(64,), seeds=1)[("orthogonal", 64)] < 0.1
    Y2 = np.hstack([Y, rng.standard_normal((600, 16)) * 0.01])     # wider target space
    assert anchor_curve(X, Y2, anchors=(64,), seeds=1)[("orthogonal", 64)] > 0.99
    print("ok")

if __name__ == "__main__":
    test_sanity()
