"""
Analysis Workbench — lightweight ML primitives in pure numpy (no sklearn in the image).

k-means (++ init), silhouette score, and TF-IDF keyword extraction. Bounded for the Workbench's
selection-sized inputs (tens–low-thousands of nodes). Used by analysis/dataset.py.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np


def kmeans(X: np.ndarray, k: int, iters: int = 60, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """k-means with k-means++ init. Returns (labels[n], centers[k,d]). Empty clusters are re-seeded
    to the farthest point so k stays meaningful."""
    n = X.shape[0]
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)
    # k-means++ seeding: first centre random, each next farther-weighted
    centers = X[[int(rng.integers(0, n))]].copy()
    for _ in range(k - 1):
        d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1).min(axis=1)
        tot = float(d.sum())
        idx = int(rng.choice(n, p=(d / tot))) if tot > 0 else int(rng.integers(0, n))
        centers = np.vstack([centers, X[idx]])
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new = dist.argmin(1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(len(centers)):
            m = labels == j
            if m.any():
                centers[j] = X[m].mean(0)
            else:                                   # re-seed an empty cluster at the worst-fit point
                far = ((X - centers[labels]) ** 2).sum(-1).argmax()
                centers[j] = X[int(far)]
    return labels, centers


def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-instance silhouette coefficients (euclidean), each in [-1, 1]. A high value means the node
    sits comfortably inside its cluster; a negative value means it's closer to a different cluster (an
    outlier / mis-grouped). O(n^2) — caller bounds n. Returns zeros for degenerate cases."""
    n = len(labels)
    uniq = np.unique(labels)
    if n < 3 or len(uniq) < 2:
        return np.zeros(n)
    D = np.sqrt(np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))
    sil = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = np.inf
        for c in uniq:
            if c == labels[i]:
                continue
            mask = labels == c
            if mask.any():
                b = min(b, D[i, mask].mean())
        sil[i] = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
    return np.clip(sil, -1.0, 1.0)


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient (euclidean). Returns 0 for degenerate cases. O(n^2) — caller bounds n."""
    s = silhouette_samples(X, labels)
    return float(s.mean()) if len(s) else 0.0


def auto_k(n: int) -> int:
    """A sensible default cluster count for n items (√(n/2), clamped 2..8)."""
    return int(max(2, min(8, round((n / 2) ** 0.5))))


_URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:com|org|net|gov|edu|io|co|uk)\b", re.I)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_STOP = set((
    "the a an and or but for nor of to in on at by with from into over under as is are was were be been "
    "being it its this that these those there here their they them his her our your you we he she him "
    "not no yes can will would should could may might must do does did done have has had not also more most "
    "such than then them about above below between out off up down only own same other some any each few "
    "all both how why what when where which who whom whose if because while during before after again "
    "very just too s t re ve ll d m don isn aren wasn weren haven hasn hadn won wouldn shouldn couldn "
    # web / boilerplate noise so keywords surface real topical terms, not chrome
    "https http www com org net gov edu html htm php aspx html5 amp nbsp utf href url link links page pages "
    "home menu nav click read view see show hide search login log signin signup sign register subscribe "
    "newsletter share email cookie cookies privacy policy terms copyright reserved rights contact about faq "
    "back next prev close open new get got make made use used using one two three first second new like"
).split())


def tokenize(text: str) -> list[str]:
    text = _URL.sub(" ", text or "")
    out = []
    for w in _TOKEN.findall(text):
        lw = w.lower()
        if lw in _STOP or len(lw) > 22 or lw.count("-") >= 3:   # drop stopwords + URL slugs / junk tokens
            continue
        out.append(lw)
    return out


def tfidf_keywords(docs: list[str], top: int = 30) -> list[dict]:
    """Top terms across a document set by summed TF-IDF (idf = log(N/df)). Distinctive, salient terms
    rank above ubiquitous ones. Returns [{term, score, count}]."""
    toks = [tokenize(d) for d in docs]
    N = len(toks) or 1
    df: Counter = Counter()
    for t in toks:
        for w in set(t):
            df[w] += 1
    tf_total: Counter = Counter()
    score: dict[str, float] = {}
    for t in toks:
        tf = Counter(t)
        for w, c in tf.items():
            idf = np.log((N + 1) / (df[w] + 1)) + 1.0
            score[w] = score.get(w, 0.0) + c * idf
            tf_total[w] += c
    ranked = sorted(score.items(), key=lambda kv: kv[1], reverse=True)[:top]
    return [{"term": w, "score": round(float(s), 3), "count": int(tf_total[w])} for w, s in ranked]


def build_tfidf_matrix(docs: list[str], max_terms: int = 300) -> tuple[np.ndarray, list[str]]:
    """Doc×term TF-IDF matrix over the top-`max_terms` vocabulary (by document frequency)."""
    toks = [tokenize(d) for d in docs]
    df: Counter = Counter()
    for t in toks:
        for w in set(t):
            df[w] += 1
    vocab = [w for w, _ in df.most_common(max_terms)]
    vidx = {w: i for i, w in enumerate(vocab)}
    n, m = len(toks), len(vocab)
    V = np.zeros((n, m), dtype=float)
    for i, t in enumerate(toks):
        for w, c in Counter(t).items():
            j = vidx.get(w)
            if j is not None:
                V[i, j] = c * (np.log((n + 1) / (df[w] + 1)) + 1.0)
    return V, vocab


def nmf(V: np.ndarray, k: int, iters: int = 160, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Non-negative matrix factorisation (multiplicative updates). V≈W·H, W≥0, H≥0."""
    rng = np.random.default_rng(seed)
    n, m = V.shape
    k = max(1, min(int(k), n, m))
    W = np.abs(rng.standard_normal((n, k))) + 0.01
    H = np.abs(rng.standard_normal((k, m))) + 0.01
    for _ in range(iters):
        H *= (W.T @ V) / (W.T @ W @ H + 1e-9)
        W *= (V @ H.T) / (W @ H @ H.T + 1e-9)
    return W, H


def topics(docs: list[str], k: int | None = None, top_words: int = 8) -> tuple[list[dict], list[int]]:
    """Topic model (NMF over TF-IDF). Returns ([{topic,label,terms,count}], per-doc topic assignment)."""
    V, vocab = build_tfidf_matrix(docs)
    n = V.shape[0]
    if n < 4 or not vocab:
        return [], [0] * n
    k = k or max(2, min(6, n // 4 or 2))
    W, H = nmf(V, k)
    assign = [int(a) for a in W.argmax(1)]
    sizes = Counter(assign)
    out = []
    for j in range(k):
        terms = [vocab[i] for i in np.argsort(H[j])[::-1][:top_words]]
        out.append({"topic": j, "label": ", ".join(terms[:3]), "terms": terms, "count": int(sizes.get(j, 0))})
    return out, assign


def label_propagation(nodes: list[str], edges: list[tuple], iters: int = 25, seed: int = 0) -> dict[str, int]:
    """Weighted label propagation → graph communities (robust pure-python community detection; a close
    cousin of Louvain, no external deps). Returns {node_id: community_index}."""
    from collections import defaultdict
    adj: dict[str, dict[str, float]] = defaultdict(dict)
    for u, v, w in edges:
        if u == v:
            continue
        adj[u][v] = adj[u].get(v, 0.0) + w
        adj[v][u] = adj[v].get(u, 0.0) + w
    label = {nid: i for i, nid in enumerate(nodes)}
    rng = np.random.default_rng(seed)
    order = list(nodes)
    for _ in range(iters):
        rng.shuffle(order)
        changed = False
        for nid in order:
            if not adj.get(nid):
                continue
            cnt: dict[int, float] = defaultdict(float)
            for v, w in adj[nid].items():
                cnt[label[v]] += w
            best = max(cnt.items(), key=lambda kv: kv[1])[0]
            if label[nid] != best:
                label[nid] = best
                changed = True
        if not changed:
            break
    remap: dict[int, int] = {}
    for nid in nodes:
        remap.setdefault(label[nid], len(remap))
        label[nid] = remap[label[nid]]
    return label


def _cmds_from_D2(D2: np.ndarray, dims: int = 2) -> np.ndarray:
    """Classical (metric) MDS from a SQUARED distance matrix via double-centring + eigendecomposition."""
    n = D2.shape[0]
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:dims]
    L = np.sqrt(np.maximum(w[idx], 0.0))
    return V[:, idx] * L


def mds(X: np.ndarray, dims: int = 2) -> np.ndarray:
    """Classical (metric) MDS via double-centring + eigendecomposition of the distance matrix."""
    D2 = np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return _cmds_from_D2(D2, dims)


def _knn_graph(X: np.ndarray, k: int) -> np.ndarray:
    """Symmetric k-NN euclidean-distance graph (n×n; 0 on the diagonal, np.inf for non-edges)."""
    n = X.shape[0]
    k = max(1, min(int(k), n - 1))
    D = np.sqrt(np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))
    G = np.full((n, n), np.inf)
    for i in range(n):
        idx = np.argsort(D[i])[1:k + 1]
        G[i, idx] = D[i, idx]
        G[idx, i] = D[idx, i]      # symmetrise
    np.fill_diagonal(G, 0.0)
    return G


def isomap(X: np.ndarray, dims: int = 2, k: int = 10) -> np.ndarray:
    """Isomap: geodesic distances over a k-NN graph (vectorised Floyd-Warshall) → classical MDS.
    Disconnected pairs are filled with 1.5× the largest finite geodesic so the embedding stays defined."""
    n = X.shape[0]
    G = _knn_graph(X, k)
    D = G.copy()
    for m in range(n):                                  # O(n^3) but vectorised inner step
        D = np.minimum(D, D[:, m][:, None] + D[m, :][None, :])
    finite = D[np.isfinite(D)]
    fill = (float(finite.max()) * 1.5) if finite.size else 1.0
    D[~np.isfinite(D)] = fill
    return _cmds_from_D2(D ** 2, dims)


def lle(X: np.ndarray, dims: int = 2, k: int = 10, reg: float = 1e-3) -> np.ndarray:
    """Locally Linear Embedding: reconstruct each point from its k neighbours, then embed preserving
    those weights (bottom non-trivial eigenvectors of (I−W)ᵀ(I−W))."""
    n = X.shape[0]
    k = max(1, min(int(k), n - 1))
    D = np.sqrt(np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))
    W = np.zeros((n, n))
    for i in range(n):
        nb = np.argsort(D[i])[1:k + 1]
        Z = X[nb] - X[i]                                # k×d local deviations
        C = Z @ Z.T
        C += np.eye(len(nb)) * reg * (np.trace(C) or 1.0)
        try:
            w = np.linalg.solve(C, np.ones(len(nb)))
        except np.linalg.LinAlgError:
            w = np.ones(len(nb))
        w = w / (w.sum() or 1.0)
        W[i, nb] = w
    M = np.eye(n) - W
    M = M.T @ M
    vals, vecs = np.linalg.eigh(M)
    return vecs[:, 1:dims + 1]                          # skip the ~0 eigenvector


def spectral_embed(X: np.ndarray, dims: int = 2, k: int = 10) -> np.ndarray:
    """Laplacian eigenmaps: Gaussian-weighted k-NN affinity → bottom eigenvectors of the normalised
    graph Laplacian (a spectral / manifold embedding)."""
    n = X.shape[0]
    G = _knn_graph(X, k)
    finite = G[np.isfinite(G) & (G > 0)]
    sigma = float(np.median(finite)) if finite.size else 1.0
    sigma = sigma or 1.0
    W = np.where(np.isfinite(G) & (G > 0), np.exp(-(np.where(np.isfinite(G), G, 0.0) ** 2) / (2 * sigma * sigma)), 0.0)
    W = np.maximum(W, W.T)
    d = W.sum(1)
    dinv = 1.0 / np.sqrt(d + 1e-9)
    L = np.eye(n) - (dinv[:, None] * W * dinv[None, :])
    vals, vecs = np.linalg.eigh(L)
    return vecs[:, 1:dims + 1]                          # skip the trivial constant eigenvector


def gmm(X: np.ndarray, k: int, iters: int = 60, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian Mixture (diagonal covariance) via EM on PCA-reduced features (stable in high dims).
    Returns (hard labels[n], responsibilities[n,k]). Soft-clustering counterpart to k-means."""
    n = X.shape[0]
    k = max(1, min(int(k), n))
    # reduce to ≤10 dims so diagonal covariances are well-conditioned with selection-sized n
    Xc = X - X.mean(0)
    try:
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        Z = (U[:, :min(10, Xc.shape[1])] * S[:min(10, Xc.shape[1])])
    except np.linalg.LinAlgError:
        Z = Xc[:, :10]
    d = Z.shape[1]
    labels0, centers = kmeans(Z, k)
    means = centers.copy()
    var = np.full((k, d), Z.var(0) + 1e-6)
    weights = np.full(k, 1.0 / k)
    resp = np.zeros((n, k))
    for _ in range(iters):
        for j in range(k):                              # log N(x|mean_j, diag var_j)
            diff = Z - means[j]
            logp = -0.5 * (np.log(2 * np.pi * var[j]).sum() + (diff * diff / var[j]).sum(1))
            resp[:, j] = np.log(weights[j] + 1e-12) + logp
        resp -= resp.max(1, keepdims=True)
        np.exp(resp, out=resp)
        resp /= resp.sum(1, keepdims=True) + 1e-12
        Nk = resp.sum(0) + 1e-9
        weights = Nk / n
        means = (resp.T @ Z) / Nk[:, None]
        for j in range(k):
            diff = Z - means[j]
            var[j] = np.maximum((resp[:, j][:, None] * diff * diff).sum(0) / Nk[j], 1e-6)
    return resp.argmax(1).astype(int), resp


def som(X: np.ndarray, g: int = 8, iters: int = 80, seed: int = 1) -> tuple[np.ndarray, int]:
    """Batch Self-Organising Map on a g×g grid. Returns (bmu_cell_per_node[n], g). Vectorised batch
    update (gaussian neighbourhood shrinking over iters) — Orange's SOM widget, no external deps."""
    n, d = X.shape
    g = max(2, int(g))
    C = g * g
    rng = np.random.default_rng(seed)
    W = X[rng.integers(0, n, C)].astype(float).copy()
    gx, gy = np.divmod(np.arange(C), g)
    grid = np.stack([gx, gy], 1).astype(float)
    gd2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1)     # C×C grid distances²
    bmu = np.zeros(n, dtype=int)
    for it in range(iters):
        rad = max(0.7, (g / 2.0) * (1.0 - it / iters))
        Dxw = (X * X).sum(1)[:, None] + (W * W).sum(1)[None, :] - 2.0 * X @ W.T
        bmu = Dxw.argmin(1)
        H = np.exp(-gd2 / (2.0 * rad * rad))            # C×C neighbourhood influence
        A = np.zeros((n, C)); A[np.arange(n), bmu] = 1.0
        infl = A @ H                                     # n×C
        num = infl.T @ X
        den = infl.sum(0)[:, None] + 1e-9
        W = num / den
    Dxw = (X * X).sum(1)[:, None] + (W * W).sum(1)[None, :] - 2.0 * X @ W.T
    return Dxw.argmin(1).astype(int), g


def feature_rank(M: np.ndarray, labels: list, fnames: list[str]) -> list[dict]:
    """Rank numeric features by how strongly they separate the groups (one-way ANOVA F-statistic =
    between-group variance / within-group variance). Higher F = more discriminative."""
    M = np.asarray(M, dtype=float)
    labels = list(labels)
    groups = sorted(set(labels))
    n = len(labels)
    out = []
    if len(groups) >= 2 and n > len(groups):
        gmask = {gp: np.array([l == gp for l in labels]) for gp in groups}
        for fi, fn in enumerate(fnames):
            x = M[:, fi]
            grand = x.mean()
            ssb = sum(int(gmask[gp].sum()) * (x[gmask[gp]].mean() - grand) ** 2 for gp in groups if gmask[gp].any())
            ssw = sum(((x[gmask[gp]] - x[gmask[gp]].mean()) ** 2).sum() for gp in groups if gmask[gp].any())
            dfb, dfw = len(groups) - 1, n - len(groups)
            F = (ssb / dfb) / ((ssw / dfw) + 1e-12) if dfw > 0 else 0.0
            out.append({"feature": fn, "f": round(float(F), 3)})
    else:
        for fi, fn in enumerate(fnames):
            out.append({"feature": fn, "f": round(float(np.var(M[:, fi])), 3)})
    return sorted(out, key=lambda d: d["f"], reverse=True)


def correspondence(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correspondence Analysis of a contingency table C (r×c counts). Returns (row_coords[r,2],
    col_coords[c,2]) — a biplot where rows/cols near each other co-occur more than chance."""
    C = np.asarray(C, dtype=float)
    N = C.sum() or 1.0
    P = C / N
    r = P.sum(1)
    c = P.sum(0)
    E = np.outer(r, c)
    S = np.divide(P - E, np.sqrt(E), out=np.zeros_like(P), where=E > 0)
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    dims = min(2, len(s))
    rc = (U[:, :dims] * s[:dims]) / (np.sqrt(r)[:, None] + 1e-9)
    cc = (Vt.T[:, :dims] * s[:dims]) / (np.sqrt(c)[:, None] + 1e-9)
    if rc.shape[1] < 2:
        rc = np.pad(rc, ((0, 0), (0, 2 - rc.shape[1])))
        cc = np.pad(cc, ((0, 0), (0, 2 - cc.shape[1])))
    return rc, cc


def kde_curve(vals: list[float], grid: np.ndarray) -> np.ndarray:
    """Gaussian-kernel density estimate of `vals` evaluated on `grid` (Silverman bandwidth). For violins."""
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return np.zeros(len(grid))
    sd = float(v.std()) or (float(np.ptp(v)) / 6.0) or 1.0
    h = 1.06 * sd * (v.size ** -0.2) or 1e-3
    u = (grid[:, None] - v[None, :]) / h
    K = np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)
    return K.sum(1) / (v.size * h)


def _p_joint(D2: np.ndarray, perplexity: float) -> np.ndarray:
    """Symmetric joint affinities P for t-SNE via per-point precision (beta) binary search."""
    n = D2.shape[0]
    P = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        Di = D2[i].copy()
        Di[i] = 1e12
        beta, lo, hi = 1.0, -np.inf, np.inf
        Pi = np.exp(-Di)
        for _ in range(50):
            Pi = np.exp(-Di * beta)
            Pi[i] = 0.0
            s = Pi.sum() + 1e-12
            H = np.log(s) + beta * (Di * Pi).sum() / s
            Pi = Pi / s
            diff = H - target
            if abs(diff) < 1e-4:
                break
            if diff > 0:
                lo = beta
                beta = beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi = beta
                beta = beta / 2 if lo == -np.inf else (beta + lo) / 2
        P[i] = Pi
    P = (P + P.T) / (2 * n)
    return np.maximum(P, 1e-12)


def tsne(X: np.ndarray, dims: int = 2, perplexity: float = 30.0, iters: int = 300, seed: int = 0) -> np.ndarray:
    """Barnes-Hut-free t-SNE (vectorised gradient). Caller bounds n (O(n²) per iter)."""
    n = X.shape[0]
    perplexity = float(min(perplexity, max(5.0, (n - 1) / 3.0)))
    D2 = np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    P = _p_joint(D2, perplexity) * 4.0                  # early exaggeration
    rng = np.random.default_rng(seed)
    Y = 1e-4 * rng.standard_normal((n, dims))
    Yinc = np.zeros_like(Y)
    for it in range(iters):
        num = 1.0 / (1.0 + np.maximum(0.0, ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1)))
        np.fill_diagonal(num, 0.0)
        Q = np.maximum(num / num.sum(), 1e-12)
        PQ = (P - Q) * num                              # (n,n)
        grad = 4.0 * ((PQ[:, :, None] * (Y[:, None, :] - Y[None, :, :])).sum(1))
        if it == 100:
            P = P / 4.0                                 # stop exaggeration
        mom = 0.5 if it < 250 else 0.8
        Yinc = mom * Yinc - 200.0 * grad
        Y = Y + Yinc
        Y = Y - Y.mean(0)
    return Y


def dbscan(X: np.ndarray, eps: float | None = None, min_pts: int = 4) -> tuple[np.ndarray, float]:
    """DBSCAN density clustering. eps auto-picked from the k-distance heuristic when not given.
    Labels: 0..K-1 for clusters, -1 = noise. Returns (labels, eps)."""
    n = X.shape[0]
    D = np.sqrt(np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))
    if eps is None:
        kth = np.sort(D, axis=1)[:, min(min_pts, n - 1)]
        eps = float(np.median(kth)) * 1.3 or 1.0
    neigh = [np.where(D[i] <= eps)[0] for i in range(n)]
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cid = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        if len(neigh[i]) < min_pts:
            continue
        labels[i] = cid
        seeds = list(neigh[i])
        inseed = set(seeds)
        k = 0
        while k < len(seeds):
            j = int(seeds[k])
            k += 1
            if not visited[j]:
                visited[j] = True
                if len(neigh[j]) >= min_pts:
                    for x in neigh[j]:
                        if x not in inseed:
                            inseed.add(int(x))
                            seeds.append(int(x))
            if labels[j] == -1:
                labels[j] = cid
        cid += 1
    return labels, float(eps)


_POS_WORDS = set((
    "good great excellent positive benefit benefits improve improved improving improvement advantage "
    "advantages effective efficient efficiency success successful gain gains strong stronger support "
    "supports helpful better best recommend recommended recommends secure safe safer reliable robust "
    "clear clearer easy easier approve approved compliant compliance accurate valuable value opportunity "
    "opportunities grow growth growing protect protection protects boost enhance enhanced flexible "
    "favorable favourable trusted trust confidence confident win wins solved solution solutions"
).split())
_NEG_WORDS = set((
    "bad poor negative risk risks risky problem problems issue issues fail failure failures failed "
    "difficult hard harder weak weaker loss losses lose declining decline error errors violation "
    "violations penalty penalties fine fines breach breaches threat threats concern concerns concerning "
    "lack lacking missing unclear confusing fraud fraudulent illegal noncompliant inaccurate damage "
    "damages harm harmful worse worst reject rejected denied denial deny unsafe vulnerable vulnerability "
    "expensive costly delay delays delayed barrier barriers limitation limitations uncertain uncertainty"
).split())


def sentiment_score(text: str) -> float:
    """Lexicon-based polarity in [-1,1] (Orange-style sentiment without an LLM). 0 = neutral/no signal."""
    toks = tokenize(text)
    if not toks:
        return 0.0
    p = sum(1 for w in toks if w in _POS_WORDS)
    n = sum(1 for w in toks if w in _NEG_WORDS)
    return 0.0 if (p + n) == 0 else round((p - n) / (p + n), 3)


def radviz(M: np.ndarray, fnames: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Radviz multivariate projection: anchors (features) evenly on the unit circle; each point is the
    normalised-feature-weighted average of the anchors. M is column-normalised to [0,1] first.
    Returns (points[n,2], anchors[f,2])."""
    M = np.asarray(M, dtype=float)
    mn = M.min(0)
    rng = (M.max(0) - mn)
    rng[rng == 0] = 1.0
    Mn = (M - mn) / rng
    f = Mn.shape[1]
    ang = np.linspace(0, 2 * np.pi, f, endpoint=False)
    anchors = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    s = Mn.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return (Mn @ anchors) / s, anchors


def knn_classify(label_vecs: list, label_names: list[str], query_vecs: list, k: int = 5) -> list[tuple]:
    """Weighted k-NN over (already-fetched) embedding vectors. Returns [(label, confidence)] per query."""
    L = np.asarray(label_vecs, dtype=float)
    Ln = L / (np.linalg.norm(L, axis=1, keepdims=True) + 1e-9)
    out = []
    for qv in query_vecs:
        v = np.asarray(qv, dtype=float)
        v = v / (np.linalg.norm(v) + 1e-9)
        sims = Ln @ v
        order = np.argsort(sims)[::-1][:k]
        score: dict = {}
        for j in order:
            score[label_names[int(j)]] = score.get(label_names[int(j)], 0.0) + float(sims[int(j)])
        tot = sum(score.values()) or 1.0
        best = max(score.items(), key=lambda kv: kv[1])
        out.append((best[0], round(best[1] / tot, 3)))
    return out


def dendrogram(X: np.ndarray, names: list[str], max_leaves: int = 110) -> dict | None:
    """Average-linkage agglomerative clustering → a nested tree for an ECharts 'tree' dendrogram.
    Capped at max_leaves (O(n^3))."""
    n = X.shape[0]
    if n < 3 or n > max_leaves:
        return None
    D = np.sqrt(np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))
    size = {i: 1 for i in range(n)}
    node = {i: {"name": names[i][:24]} for i in range(n)}
    dist: dict[tuple, float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            dist[(i, j)] = float(D[i, j])
    active = set(range(n))
    nxt = n

    def key(a, b):
        return (a, b) if a < b else (b, a)

    while len(active) > 1:
        al = sorted(active)
        best, bd = None, 1e18
        for ii in range(len(al)):
            for jj in range(ii + 1, len(al)):
                d = dist.get(key(al[ii], al[jj]), 1e18)
                if d < bd:
                    bd, best = d, (al[ii], al[jj])
        a, b = best
        c = nxt
        nxt += 1
        sa, sb = size[a], size[b]
        node[c] = {"name": "", "children": [node[a], node[b]]}
        active.discard(a)
        active.discard(b)
        for o in active:
            da, db = dist.get(key(a, o), 0.0), dist.get(key(b, o), 0.0)
            dist[key(c, o)] = (sa * da + sb * db) / (sa + sb)
        size[c] = sa + sb
        active.add(c)
        del node[a], node[b]
    return node[next(iter(active))]

