import numpy as np
import os
n = 10000
np.random.seed(39)
y = np.random.choice([-1, 1], size = n)
m_pos = np.array([1, -3])
c_pos = np.array([[3, 1],
                    [1, 2]])

m_neg = np.array([-3, 2])
c_neg = np.array([[7, 1],
                    [1, 10]])

phis = [np.pi, np.pi/2, np.pi/4, np.pi/6, np.pi/8]

x = np.zeros((n, 2))
for i in range(n):
    if y[i]==1:
        x[i] = np.random.multivariate_normal(m_pos, c_pos)
    else:
        x[i] = np.random.multivariate_normal(m_neg, c_neg)

def rotate(x, phi):
    r = np.array([[np.cos(phi), -np.sin(phi)],
                  [np.sin(phi),  np.cos(phi)]])
    return x @ r.T

def multivar_gaussian_pdf(x, mu, cov):
    d = len(mu)
    inv_cov = np.linalg.inv(cov)
    det_cov = np.linalg.det(cov)
    norm_const = 1.0 / (np.power((2*np.pi), d/2) * np.sqrt(det_cov))
    diff = x - mu
    exponent = -0.5 * diff.T @ inv_cov @ diff  
    return norm_const * np.exp(exponent)

def generate_sensitive_attribute(X_rot):
    z = np.zeros(len(X_rot))
    for i in range(len(X_rot)):
        p1 = multivar_gaussian_pdf(X_rot[i], m_pos, c_pos)
        p2 = multivar_gaussian_pdf(X_rot[i], m_neg, c_neg)
        prob = p1 / (p1 + p2)
        z[i] = np.random.binomial(1, prob)
    return z

def train_test_split(X, z, y, test_ratio=0.2):
    N = len(y)
    indices = np.random.permutation(N)
    split = int(N * (1 - test_ratio))
    tr_idx = indices[:split]
    t_idx = indices[split:]
    return (X[tr_idx], z[tr_idx], y[tr_idx],
            X[t_idx], z[t_idx], y[t_idx])

for phi in phis:
    x_rot = rotate(x, phi)
    z = generate_sensitive_attribute(x_rot)
    # Train-test split
    x_tr, z_tr, y_tr, x_te, z_te, y_te = train_test_split(x_rot, z, y)
    # Create folder if not exists
    folder_name = f"synth_phi_{round(phi,3)}"
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    np.save(os.path.join(folder_name, "X_train.npy"), x_tr)
    np.save(os.path.join(folder_name, "z_train.npy"), z_tr)
    np.save(os.path.join(folder_name, "y_train.npy"), y_tr)
    
    np.save(os.path.join(folder_name, "X_test.npy"), x_te)
    np.save(os.path.join(folder_name, "z_test.npy"), z_te)
    np.save(os.path.join(folder_name, "y_test.npy"), y_te)

    print("Phi:", phi)
    print("Train size:", x_tr.shape)
    print("Test size:", x_te.shape)
    print("Mean y:", np.mean(y_tr))
    print("Mean z:", np.mean(z_tr))
    print("Correlation(z,y):", np.corrcoef(z_tr, y_tr)[0,1])