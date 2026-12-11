"""Estimators not available in scikit-learn, with the usual fit(X, y) / predict(X) interface.

Neural networks use PyTorch, imported only when needed.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor


class Climatology:
    """Mean of log SSC for the same month (X = month number)."""

    def fit(self, X, y):
        month = X[:, 0].astype(int)
        self.means = {m: y[month == m].mean() for m in np.unique(month)}
        self.overall = float(y.mean())
        return self

    def predict(self, X):
        return np.array([self.means.get(int(m), self.overall) for m in X[:, 0]])


class GRNN:
    """General regression neural network (Specht, 1991): Gaussian-kernel weighted mean of the outputs."""

    def __init__(self, sigma=0.5):
        self.sigma = sigma

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for i in range(0, len(X), 2000):
            d2 = ((X[i:i + 2000, None, :] - self.X[None]) ** 2).sum(-1)
            logw = -d2 / (2 * self.sigma ** 2)
            w = np.exp(logw - logw.max(1, keepdims=True))
            out[i:i + 2000] = (w * self.y).sum(1) / w.sum(1)
        return out


class RBFNetwork:
    """Radial basis function network: k-means centres, Gaussian layer, ridge output."""

    def __init__(self, centers=30, gamma=0.1, alpha=1e-2, seed=0):
        self.centers, self.gamma, self.alpha, self.seed = centers, gamma, alpha, seed

    def _phi(self, X):
        d2 = ((X[:, None, :] - self.C[None]) ** 2).sum(-1)
        return np.exp(-self.gamma * d2)

    def fit(self, X, y):
        k = min(self.centers, len(X))
        self.C = KMeans(k, n_init=3, random_state=self.seed).fit(X).cluster_centers_
        self.out = Ridge(alpha=self.alpha).fit(self._phi(X), y)
        return self

    def predict(self, X):
        return self.out.predict(self._phi(X))


class ELM:
    """Extreme learning machine (Huang et al., 2006): random frozen hidden layer, only the output is fitted.
    Averages n networks to reduce the effect of the random draw."""

    def __init__(self, neurons=100, alpha=1.0, n=10, seed=0):
        self.neurons, self.alpha, self.n, self.seed = neurons, alpha, n, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.members = []
        for _ in range(self.n):
            W = rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], self.neurons))
            b = rng.normal(0, 1, self.neurons)
            self.members.append((W, b, Ridge(alpha=self.alpha).fit(np.tanh(X @ W + b), y)))
        return self

    def predict(self, X):
        return np.mean([r.predict(np.tanh(X @ W + b)) for W, b, r in self.members], axis=0)


class ModelTree:
    """M5-like model tree (Quinlan, 1992): a regression tree with a ridge regression in each leaf."""

    def __init__(self, depth=4, min_leaf=40, alpha=1.0, seed=0):
        self.depth, self.min_leaf, self.alpha, self.seed = depth, min_leaf, alpha, seed

    def fit(self, X, y):
        self.tree = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=self.min_leaf,
                                          random_state=self.seed).fit(X, y)
        leaves = self.tree.apply(X)
        self.leaf_models = {leaf: Ridge(alpha=self.alpha).fit(X[leaves == leaf], y[leaves == leaf])
                            for leaf in np.unique(leaves)}
        return self

    def predict(self, X):
        leaves = self.tree.apply(X)
        out = np.empty(len(X))
        for leaf in np.unique(leaves):
            out[leaves == leaf] = self.leaf_models[leaf].predict(X[leaves == leaf])
        return out


# --------------------------------------------------------------------------- PyTorch models
def torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_network(net, X, y, epochs, patience, batch, lr, weight_decay, seed):
    """Shared training loop: Adam, MSE, early stopping on the most recent 15 % of the data."""
    import torch
    from torch import nn
    device = torch_device()
    net.to(device)
    X, y = X.to(device), y.to(device)
    split = max(int(0.85 * len(X)), 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(split, generator=generator).split(batch):
            idx = idx.to(device)
            optimizer.zero_grad()
            loss(net(X[idx]), y[idx]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val = loss(net(X[split:]), y[split:]).item() if split < len(X) else 0.0
        if val < best - 1e-4:
            best, best_state, wait = val, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net


class ANFIS:
    """Adaptive neuro-fuzzy inference system (Jang, 1993), first-order Takagi-Sugeno.

    Each rule has a Gaussian membership function per input (centres initialised by k-means) and a linear
    conclusion. Output = conclusions weighted by the normalised firing strengths. All parameters are learnt
    by gradient descent.
    """

    def __init__(self, rules=8, epochs=400, patience=40, lr=1e-2, seed=0):
        self.rules, self.epochs, self.patience, self.lr, self.seed = rules, epochs, patience, lr, seed

    def fit(self, X, y):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        k = X.shape[1]
        R = min(self.rules, len(X))
        centers = KMeans(R, n_init=3, random_state=self.seed).fit(X).cluster_centers_
        self.y_mean, self.y_std = y.mean(), y.std() + 1e-9

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Parameter(torch.tensor(centers, dtype=torch.float32))
                self.log_s = nn.Parameter(torch.zeros(R, k))
                self.W = nn.Parameter(torch.zeros(R, k))
                self.b = nn.Parameter(torch.zeros(R))

            def forward(self, x):
                z = (x[:, None, :] - self.c[None]) / torch.exp(self.log_s)[None]
                firing = torch.softmax(-0.5 * (z ** 2).sum(-1), dim=1)
                conclusion = (x[:, None, :] * self.W[None]).sum(-1) + self.b[None]
                return (firing * conclusion).sum(1)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)
        self.net = train_network(Network(), X_t, y_t, self.epochs, self.patience, 128, self.lr, 1e-4, self.seed)
        return self

    def predict(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            p = self.net(torch.tensor(X, dtype=torch.float32).to(torch_device())).cpu().numpy()
        return p * self.y_std + self.y_mean


class SequenceNetwork:
    """Deep network reading the last L time steps: X has shape (n, L, k).

    arch: 'lstm' (Hochreiter & Schmidhuber, 1997), 'gru' (Cho et al., 2014), 'cnn' (1D convolution)
    or 'cnn_lstm'. Averages n networks trained with different seeds.
    """

    def __init__(self, arch="lstm", hidden=32, dropout=0.2, n=3, epochs=200, patience=20, batch=64,
                 lr=3e-3, seed=0):
        self.arch, self.hidden, self.dropout, self.n = arch, hidden, dropout, n
        self.epochs, self.patience, self.batch, self.lr, self.seed = epochs, patience, batch, lr, seed

    def _network(self, k):
        import torch
        from torch import nn
        h, dropout, arch = self.hidden, self.dropout, self.arch

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                if arch in ("cnn", "cnn_lstm"):
                    self.conv = nn.Sequential(nn.Conv1d(k, h, 3, padding=1), nn.ReLU(),
                                              nn.Conv1d(h, h, 3, padding=1), nn.ReLU())
                if arch in ("lstm", "cnn_lstm"):
                    self.rnn = nn.LSTM(h if arch == "cnn_lstm" else k, h, batch_first=True)
                if arch == "gru":
                    self.rnn = nn.GRU(k, h, batch_first=True)
                size = 2 * h if arch == "cnn" else h
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(size, 1))

            def forward(self, x):
                if arch == "cnn":
                    z = self.conv(x.transpose(1, 2))
                    z = torch.cat([z.mean(-1), z[:, :, -1]], dim=1)     # window mean + last step
                elif arch == "cnn_lstm":
                    z = self.rnn(self.conv(x.transpose(1, 2)).transpose(1, 2))[0][:, -1]
                else:
                    z = self.rnn(x)[0][:, -1]
                return self.head(z).squeeze(-1)

        return Network()

    def fit(self, X, y):
        import torch
        self.y_mean, self.y_std = y.mean(), y.std() + 1e-9
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)
        self.nets = []
        for i in range(self.n):
            torch.manual_seed(self.seed + i)
            self.nets.append(train_network(self._network(X.shape[2]), X_t, y_t, self.epochs, self.patience,
                                           self.batch, self.lr, 1e-4, self.seed + i))
        return self

    def predict(self, X):
        import torch
        device = torch_device()
        X_t = torch.tensor(X, dtype=torch.float32)
        out = []
        for net in self.nets:
            net.eval()
            with torch.no_grad():
                out.append(np.concatenate([net(X_t[i:i + 4096].to(device)).cpu().numpy()
                                           for i in range(0, len(X_t), 4096)]))
        return np.mean(out, axis=0) * self.y_std + self.y_mean
