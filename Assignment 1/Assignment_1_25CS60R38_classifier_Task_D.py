import numpy as np

np.random.seed(39)
n = 10000
phi = np.pi/4
sigmas = [0.4, 0.7]
m_pos = np.array([1, -3])
c_pos = np.array([[3, 1], [1, 2]])
m_neg = np.array([-3, 2])
c_neg = np.array([[7, 1], [1, 10]])
y_true = np.random.choice([-1, 1], size=n)
X = np.zeros((n, 2))
for i in range(n):
    if y_true[i] == 1:
        X[i] = np.random.multivariate_normal(m_pos, c_pos)
    else:
        X[i] = np.random.multivariate_normal(m_neg, c_neg)
R = np.array([[np.cos(phi), -np.sin(phi)],
              [np.sin(phi),  np.cos(phi)]])
X_rot = X @ R.T

def multivar_pdf(x, mu, cov):
    d = len(mu)
    inv = np.linalg.inv(cov)
    det = np.linalg.det(cov)
    norm = 1 / ((2*np.pi)**(d/2) * np.sqrt(det))
    diff = x - mu
    expo = -0.5 * diff.T @ inv @ diff
    return norm * np.exp(expo)

log_odds = np.zeros(n)
for i in range(n):
    p1 = multivar_pdf(X[i], m_pos, c_pos)
    p2 = multivar_pdf(X[i], m_neg, c_neg)
    log_odds[i] = np.log(p1) - np.log(p2)
z = np.zeros(n)

for i in range(n):
    p1 = multivar_pdf(X_rot[i], m_pos, c_pos)
    p2 = multivar_pdf(X_rot[i], m_neg, c_neg)
    prob = p1 / (p1 + p2)
    z[i] = np.random.binomial(1, prob)

def add_bias(X):
    return np.hstack((np.ones((X.shape[0],1)), X))

def grad(X, y, th):
    n = X.shape[0]
    s = X @ th
    yz = y * s
    m = 1 / (1 + np.exp(np.clip(yz, -500, 500)))
    return (-X.T @ (y*m)) / n

def train_lr(X, y):
    th = np.zeros(X.shape[1])
    for _ in range(1000):
        th = th - 0.01 * grad(X, y, th)
    return th

def train_proj(X, y, z):
    n = X.shape[0]
    th = np.zeros(X.shape[1])
    v = (X.T @ (z - np.mean(z))) / n
    v2 = np.dot(v, v)
    for _ in range(1000):
        th = th - 0.01 * grad(X, y, th)
        val = np.dot(th, v)
        th = th - (val/v2) * v
    return th

def predict(X, th):
    return np.where(X @ th >= 0, 1, -1)

def acc(y, yhat):
    return np.mean(y == yhat)

def prule(yhat, z):
    p1 = np.mean(yhat[z == 1] == 1)
    p0 = np.mean(yhat[z == 0] == 1)
    if p1 == 0 or p0 == 0:
        return 0
    return min(p1/p0, p0/p1) * 100

for sigma in sigmas:
    print("Sigma =", sigma)
    print("==============================")
    noise = np.random.normal(0, sigma, size=n)
    E = log_odds + noise
    y_noisy = np.where(E >= 0, 1, -1)
    idx = np.random.permutation(n)
    split = int(0.8*n)
    tr = idx[:split]
    te = idx[split:]
    Xtr = add_bias(X[tr])
    Xte = add_bias(X[te])
    ytr = y_noisy[tr]
    yte = y_noisy[te]
    ztr = z[tr]
    zte = z[te]
    th_unc = train_lr(Xtr, ytr)
    th_proj = train_proj(Xtr, ytr, ztr)
    print("Unconstrained (gamma = 0):")
    print("acc =", acc(yte, predict(Xte, th_unc)))
    print("p%-rule =", prule(predict(Xte, th_unc), zte))
    print()
    print("Fairness Projection (c = 0):")
    print("acc =", acc(yte, predict(Xte, th_proj)))
    print("p%-rule =", prule(predict(Xte, th_proj), zte))