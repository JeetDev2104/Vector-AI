import math
import random
import time
import heapq
import threading
from typing import List, Dict, Tuple, Any, Callable
from collections import defaultdict

import requests
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

DIMS = 16

# =====================================================================
#  DATA TYPES
# =====================================================================

class VectorItem:
    def __init__(self, id: int, metadata: str, category: str, emb: List[float]):
        self.id = id
        self.metadata = metadata
        self.category = category
        self.emb = emb

# =====================================================================
#  DISTANCE METRICS
# =====================================================================

def euclidean(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def cosine(a: List[float], b: List[float]) -> float:
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - (dot / (math.sqrt(na) * math.sqrt(nb)))

def manhattan(a: List[float], b: List[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))

def get_dist_fn(m: str) -> Callable[[List[float], List[float]], float]:
    if m == "cosine": return cosine
    if m == "manhattan": return manhattan
    return euclidean

# =====================================================================
#  BRUTE FORCE
# =====================================================================

class BruteForce:
    def __init__(self):
        self.items: List[VectorItem] = []

    def insert(self, v: VectorItem):
        self.items.append(v)

    def knn(self, q: List[float], k: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        res = []
        for v in self.items:
            res.append((dist_fn(q, v.emb), v.id))
        res.sort(key=lambda x: x[0])
        return res[:k]

    def remove(self, id: int):
        self.items = [v for v in self.items if v.id != id]

# =====================================================================
#  KD-TREE
# =====================================================================

class KDNode:
    def __init__(self, item: VectorItem):
        self.item = item
        self.left: 'KDNode' = None
        self.right: 'KDNode' = None

class KDTree:
    def __init__(self, dims: int):
        self.root: KDNode = None
        self.dims = dims

    def _insert(self, node: KDNode, v: VectorItem, d: int) -> KDNode:
        if node is None:
            return KDNode(v)
        ax = d % self.dims
        if v.emb[ax] < node.item.emb[ax]:
            node.left = self._insert(node.left, v, d + 1)
        else:
            node.right = self._insert(node.right, v, d + 1)
        return node

    def insert(self, v: VectorItem):
        self.root = self._insert(self.root, v, 0)

    def _knn(self, node: KDNode, q: List[float], k: int, d: int, dist_fn: Callable, heap: List[Tuple[float, int]]):
        if node is None:
            return
        dn = dist_fn(q, node.item.emb)
        # Note: heapq in python is a min-heap but we want a max-heap of size k to drop largest distances.
        # So we store (-distance, id)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, node.item.id))
            if len(heap) > k:
                heapq.heappop(heap)
        
        ax = d % self.dims
        diff = q[ax] - node.item.emb[ax]
        closer = node.left if diff < 0 else node.right
        farther = node.right if diff < 0 else node.left

        self._knn(closer, q, k, d + 1, dist_fn, heap)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, d + 1, dist_fn, heap)

    def knn(self, q: List[float], k: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        heap = []
        self._knn(self.root, q, k, 0, dist_fn, heap)
        # Extract from max-heap and sort properly
        res = [(-d, i) for d, i in heap]
        res.sort(key=lambda x: x[0])
        return res

    def rebuild(self, items: List[VectorItem]):
        self.root = None
        for v in items:
            self.insert(v)

# =====================================================================
#  HNSW
# =====================================================================

class HNSWNode:
    def __init__(self, item: VectorItem, max_lyr: int):
        self.item = item
        self.max_lyr = max_lyr
        self.nbrs: List[List[int]] = [[] for _ in range(max_lyr + 1)]

class HNSW:
    def __init__(self, m=16, ef_build=200):
        self.G: Dict[int, HNSWNode] = {}
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(m)
        self.top_layer = -1
        self.entry_pt = -1

    def _rand_level(self) -> int:
        return int(-math.log(random.random()) * self.mL)

    def _search_layer(self, q: List[float], ep: int, ef: int, lyr: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        vis = {ep}
        # cands is a min-heap for exploratory search
        d0 = dist_fn(q, self.G[ep].item.emb)
        cands = [(d0, ep)]
        # found is a max-heap equivalent (min-heap with negative distance) to keep top ef results
        found = [(-d0, ep)]

        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            
            node = self.G[cid]
            if lyr >= len(node.nbrs):
                continue
            
            for nid in node.nbrs[lyr]:
                if nid in vis or nid not in self.G:
                    continue
                vis.add(nid)
                nd = dist_fn(q, self.G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)
        
        res = [(-d, i) for d, i in found]
        res.sort(key=lambda x: x[0])
        return res

    def _select_nbrs(self, cands: List[Tuple[float, int]], max_m: int) -> List[int]:
        return [i for d, i in cands[:max_m]]

    def insert(self, item: VectorItem, dist_fn: Callable):
        id = item.id
        lvl = self._rand_level()
        self.G[id] = HNSWNode(item, lvl)

        if self.entry_pt == -1:
            self.entry_pt = id
            self.top_layer = lvl
            return

        ep = self.entry_pt
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.G[ep].nbrs):
                W = self._search_layer(item.emb, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            W = self._search_layer(item.emb, ep, self.ef_build, lc, dist_fn)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_nbrs(W, max_m)
            self.G[id].nbrs[lc] = sel

            for nid in sel:
                if nid not in self.G:
                    continue
                conn = self.G[nid].nbrs[lc]
                conn.append(id)
                if len(conn) > max_m:
                    ds = []
                    for c_id in conn:
                        if c_id in self.G:
                            ds.append((dist_fn(self.G[nid].item.emb, self.G[c_id].item.emb), c_id))
                    ds.sort(key=lambda x: x[0])
                    self.G[nid].nbrs[lc] = [c for d, c in ds[:max_m]]
            
            if W:
                ep = W[0][1]
        
        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = id

    def knn(self, q: List[float], k: int, ef: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        if self.entry_pt == -1:
            return []
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.G[ep].nbrs):
                W = self._search_layer(q, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]
        
        W = self._search_layer(q, ep, max(ef, k), 0, dist_fn)
        return W[:k]

    def remove(self, id: int):
        if id not in self.G:
            return
        for nid, node in self.G.items():
            for layer in node.nbrs:
                if id in layer:
                    layer.remove(id)
        if self.entry_pt == id:
            self.entry_pt = -1
            for nid in self.G:
                if nid != id:
                    self.entry_pt = nid
                    break
        del self.G[id]

    def get_info(self) -> Dict:
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes = []
        edges = []

        for id, nd in self.G.items():
            nodes.append({
                "id": id,
                "metadata": nd.item.metadata,
                "category": nd.item.category,
                "maxLyr": nd.max_lyr
            })
            for lc in range(min(nd.max_lyr + 1, max_l)):
                nodes_per_layer[lc] += 1
                if lc < len(nd.nbrs):
                    for nid in nd.nbrs[lc]:
                        if id < nid:  # Only count each undirected edge once
                            edges_per_layer[lc] += 1
                            edges.append({"src": id, "dst": nid, "lyr": lc})

        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.G),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges
        }

    def __len__(self):
        return len(self.G)

# =====================================================================
#  VECTOR DATABASE
# =====================================================================

class VectorDBHit:
    def __init__(self, id, meta, cat, emb, dist):
        self.id = id
        self.metadata = meta
        self.category = cat
        self.embedding = emb
        self.distance = dist

class VectorDB:
    def __init__(self, dims: int):
        self.dims = dims
        self.store: Dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self.mu = threading.Lock()
        self.next_id = 1

    def insert(self, meta: str, cat: str, emb: List[float], dist_fn: Callable) -> int:
        with self.mu:
            v = VectorItem(self.next_id, meta, cat, emb)
            self.next_id += 1
            self.store[v.id] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.hnsw.insert(v, dist_fn)
            return v.id

    def remove(self, id: int) -> bool:
        with self.mu:
            if id not in self.store: return False
            del self.store[id]
            self.bf.remove(id)
            self.hnsw.remove(id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, q: List[float], k: int, metric: str, algo: str) -> Dict:
        with self.mu:
            dfn = get_dist_fn(metric)
            t0 = time.perf_counter()

            if algo == "bruteforce": raw = self.bf.knn(q, k, dfn)
            elif algo == "kdtree": raw = self.kdt.knn(q, k, dfn)
            else: raw = self.hnsw.knn(q, k, 50, dfn)

            us = int((time.perf_counter() - t0) * 1e6)
            hits = []
            for d, id in raw:
                if id in self.store:
                    hits.append(VectorDBHit(id, self.store[id].metadata, self.store[id].category, self.store[id].emb, d).__dict__)
            
            return {
                "hits": hits,
                "us": us,
                "algo": algo,
                "metric": metric
            }

    def benchmark(self, q: List[float], k: int, metric: str) -> Dict:
        with self.mu:
            dfn = get_dist_fn(metric)
            
            def time_fn(fn):
                t = time.perf_counter()
                fn()
                return int((time.perf_counter() - t) * 1e6)

            return {
                "bruteforceUs": time_fn(lambda: self.bf.knn(q, k, dfn)),
                "kdtreeUs": time_fn(lambda: self.kdt.knn(q, k, dfn)),
                "hnswUs": time_fn(lambda: self.hnsw.knn(q, k, 50, dfn)),
                "itemCount": len(self.store)
            }

    def all(self) -> List[Dict]:
        with self.mu:
            return [{"id": v.id, "metadata": v.metadata, "category": v.category, "embedding": v.emb} 
                    for v in self.store.values()]

    def __len__(self):
        with self.mu: return len(self.store)


# Data types and chunking

class DocItem:
    def __init__(self, id, title, text, emb):
        self.id = id
        self.title = title
        self.text = text
        self.emb = emb

class DocumentDB:
    def __init__(self):
        self.store: Dict[int, DocItem] = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self.mu = threading.Lock()
        self.next_id = 1
        self.dims = 0

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        with self.mu:
            if self.dims == 0: self.dims = len(emb)
            item = DocItem(self.next_id, title, text, emb)
            self.next_id += 1
            self.store[item.id] = item
            vi = VectorItem(item.id, title, "doc", emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item.id

    def search(self, q: List[float], k: int, max_dist=0.7) -> List[Tuple[float, DocItem]]:
        with self.mu:
            if not self.store: return []
            raw = self.bf.knn(q, k, cosine) if len(self.store) < 10 else self.hnsw.knn(q, k, 50, cosine)
            out = []
            for d, id in raw:
                if id in self.store and d <= max_dist:
                    out.append((d, self.store[id]))
            return out

    def remove(self, id: int) -> bool:
        with self.mu:
            if id not in self.store: return False
            del self.store[id]
            self.hnsw.remove(id)
            self.bf.remove(id)
            return True

    def all(self) -> List[DocItem]:
        with self.mu:
            return list(self.store.values())

    def __len__(self):
        with self.mu: return len(self.store)

def chunk_text(text: str, chunk_words=250, overlap_words=30) -> List[str]:
    words = text.split()
    if not words: return []
    if len(words) <= chunk_words: return [text]
    
    chunks = []
    step = chunk_words - overlap_words
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_words])
        chunks.append(chunk)
        if i + chunk_words >= len(words):
            break
    return chunks


# Ollama Client

class OllamaClient:
    def __init__(self, host="http://127.0.0.1", port=11434):
        self.base_url = f"{host}:{port}"
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def is_available(self) -> bool:
        try:
            res = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return res.status_code == 200
        except:
            return False

    def embed(self, text: str) -> List[float]:
        try:
            res = requests.post(f"{self.base_url}/api/embeddings", json={
                "model": self.embed_model,
                "prompt": text
            }, timeout=30)
            if res.status_code == 200:
                return res.json().get("embedding", [])
        except:
            pass
        return []

    def generate(self, prompt: str) -> str:
        try:
            res = requests.post(f"{self.base_url}/api/generate", json={
                "model": self.gen_model,
                "prompt": prompt,
                "stream": False
            }, timeout=180)
            if res.status_code == 200:
                return res.json().get("response", "")
        except:
            pass
        return "ERROR: Ollama unavailable. Run: ollama serve"


# HTTP Server setup (FastAPI)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()

def load_demo(db: VectorDB):
    dist = get_dist_fn("cosine")
    demos = [
        ("Linked List: nodes connected by pointers", "cs", [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]),
        ("Binary Search Tree: O(log n) search and insert", "cs", [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]),
        ("Dynamic Programming: memoization overlapping subproblems", "cs", [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]),
        ("Graph BFS and DFS: breadth and depth first traversal", "cs", [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]),
        ("Hash Table: O(1) lookup with collision chaining", "cs", [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]),
        ("Calculus: derivatives integrals and limits", "math", [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]),
        ("Linear Algebra: matrices eigenvalues eigenvectors", "math", [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]),
        ("Probability: distributions random variables Bayes theorem", "math", [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]),
        ("Number Theory: primes modular arithmetic RSA cryptography", "math", [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]),
        ("Combinatorics: permutations combinations generating functions", "math", [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]),
        ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]),
        ("Sushi: vinegared rice raw fish and nori rolls", "food", [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]),
        ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food", [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]),
        ("Tacos: corn tortillas with carnitas salsa and cilantro", "food", [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]),
        ("Croissant: laminated pastry with buttery flaky layers", "food", [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]),
        ("Basketball: fast-paced shooting dribbling slam dunks", "sports", [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]),
        ("Football: tackles touchdowns field goals and strategy", "sports", [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]),
        ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]),
        ("Chess: openings endgames tactics strategic board game", "sports", [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]),
        ("Swimming: butterfly freestyle backstroke Olympic competition", "sports", [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80])
    ]
    for meta, cat, emb in demos:
        db.insert(meta, cat, emb, dist)

@app.on_event("startup")
def startup_event():
    load_demo(db)
    print("=== VectorDB Engine (Python) ===")
    print(f"http://localhost:8080")
    print(f"{len(db)} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    up = ollama.is_available()
    print(f"Ollama: {'ONLINE' if up else 'OFFLINE (install from ollama.com)'}")
    if up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")


@app.get("/search")
def search(v: str, k: int = 5, metric: str = "cosine", algo: str = "hnsw"):
    try:
        q = [float(x) for x in v.split(',')]
    except:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)
    
    if len(q) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)
    
    out = db.search(q, k, metric, algo)
    return {
        "results": out["hits"],
        "latencyUs": out["us"],
        "algo": out["algo"],
        "metric": out["metric"]
    }

@app.post("/insert")
async def insert(req: Request):
    try:
        body = await req.json()
    except:
        return JSONResponse({"error": "invalid body"}, status_code=400)
    meta = body.get("metadata", "")
    cat = body.get("category", "")
    emb = body.get("embedding", [])
    
    if not meta or len(emb) != DIMS:
        return JSONResponse({"error": "invalid body"}, status_code=400)
    
    id = db.insert(meta, cat, emb, get_dist_fn("cosine"))
    return {"id": id}

@app.delete("/delete/{id}")
def delete_vector(id: int):
    ok = db.remove(id)
    return {"ok": ok}

@app.get("/items")
def items():
    return db.all()

@app.get("/benchmark")
def benchmark(v: str, k: int = 5, metric: str = "cosine"):
    try:
        q = [float(x) for x in v.split(',')]
    except:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)
    if len(q) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)
    
    return db.benchmark(q, k, metric)

@app.get("/hnsw-info")
def hnsw_info():
    return db.hnsw.get_info()

@app.post("/doc/insert")
async def doc_insert(req: Request):
    try:
        body = await req.json()
    except:
        return JSONResponse({"error": "invalid body"}, status_code=400)
    title = body.get("title", "")
    text = body.get("text", "")
    if not title or not text:
        return JSONResponse({"error": "need title and text"}, status_code=400)
    
    chunks = chunk_text(text, 250, 30)
    ids = []
    for i, c in enumerate(chunks):
        emb = ollama.embed(c)
        if not emb:
            return JSONResponse({"error": "Ollama unavailable"}, status_code=500)
        chunk_title = f"{title} [{i+1}/{len(chunks)}]" if len(chunks) > 1 else title
        ids.append(doc_db.insert(chunk_title, c, emb))
    
    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.dims}

@app.delete("/doc/delete/{id}")
def doc_delete(id: int):
    ok = doc_db.remove(id)
    return {"ok": ok}

@app.get("/doc/list")
def doc_list():
    docs = doc_db.all()
    res = []
    for d in docs:
        preview = d.text[:120] + ("…" if len(d.text) > 120 else "")
        words = len(d.text.split())
        res.append({"id": d.id, "title": d.title, "preview": preview, "words": words})
    return res

@app.post("/doc/search")
async def doc_search(req: Request):
    try:
        body = await req.json()
    except:
        return JSONResponse({"error": "invalid body"}, status_code=400)
    question = body.get("question", "")
    k = int(body.get("k", 3))
    if not question:
        return JSONResponse({"error": "need question"}, status_code=400)
    
    q_emb = ollama.embed(question)
    if not q_emb:
        return JSONResponse({"error": "Ollama unavailable"}, status_code=500)
    
    hits = doc_db.search(q_emb, k)
    return {"contexts": [{"id": d.id, "title": d.title, "distance": dist} for dist, d in hits]}

@app.post("/doc/ask")
async def doc_ask(req: Request):
    try:
        body = await req.json()
    except:
        return JSONResponse({"error": "invalid body"}, status_code=400)
    question = body.get("question", "")
    k = int(body.get("k", 3))
    if not question:
        return JSONResponse({"error": "need question"}, status_code=400)
    
    q_emb = ollama.embed(question)
    if not q_emb:
        return JSONResponse({"error": "Ollama unavailable"}, status_code=500)
    
    hits = doc_db.search(q_emb, k)
    
    ctx = ""
    for i, (dist, d) in enumerate(hits):
        ctx += f"[{i+1}] {d.title}:\n{d.text}\n\n"
    
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
        "Just answer the question naturally.\n\n"
        f"Context:\n{ctx}Question: {question}\n\nAnswer:"
    )
    
    answer = ollama.generate(prompt)
    
    return {
        "answer": answer,
        "model": ollama.gen_model,
        "contexts": [{"id": d.id, "title": d.title, "text": d.text, "distance": dist} for dist, d in hits],
        "docCount": len(doc_db)
    }

@app.get("/status")
def status():
    return {
        "ollamaAvailable": ollama.is_available(),
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docCount": len(doc_db),
        "docDims": doc_db.dims,
        "demoDims": DIMS,
        "demoCount": len(db)
    }

@app.get("/stats")
def stats():
    return {
        "count": len(db),
        "dims": DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"]
    }

@app.get("/")
def serve_index():
    import os
    if not os.path.exists("index.html"):
        return JSONResponse({"error": "index.html not found"}, status_code=404)
    return FileResponse("index.html")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080)
