#!/usr/bin/env python3
"""DBSCAN clustering from scratch."""
import sys, json, math

def dist(a, b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))

def region_query(points, idx, eps):
    return [i for i,p in enumerate(points) if dist(points[idx], p) <= eps]

def dbscan(points, eps, min_pts):
    n = len(points); labels = [-1]*n; cluster = -1
    visited = [False]*n
    for i in range(n):
        if visited[i]: continue
        visited[i] = True
        neighbors = region_query(points, i, eps)
        if len(neighbors) < min_pts:
            labels[i] = -1  # noise
        else:
            cluster += 1; labels[i] = cluster
            seed = list(neighbors)
            j = 0
            while j < len(seed):
                q = seed[j]; j += 1
                if not visited[q]:
                    visited[q] = True
                    qn = region_query(points, q, eps)
                    if len(qn) >= min_pts:
                        seed.extend(qn)
                if labels[q] == -1:
                    labels[q] = cluster
    return labels

def main():
    if "--demo" in sys.argv:
        import random; random.seed(42)
        points = ([[random.gauss(0,1), random.gauss(0,1)] for _ in range(15)] +
                  [[random.gauss(8,1), random.gauss(8,1)] for _ in range(15)] +
                  [[random.uniform(-5,15), random.uniform(-5,15)] for _ in range(5)])
        eps, min_pts = 2.5, 3
    else:
        data = json.loads(sys.stdin.read())
        points = data["points"]; eps = data.get("eps", 1.0); min_pts = data.get("min_pts", 3)
    labels = dbscan(points, eps, min_pts)
    clusters = {}
    for i, l in enumerate(labels):
        clusters.setdefault(l, []).append(i)
    noise = clusters.pop(-1, [])
    print(f"Clusters: {len(clusters)}, Noise points: {len(noise)}")
    for cid, members in sorted(clusters.items()):
        print(f"  Cluster {cid}: {len(members)} points")

if __name__ == "__main__":
    main()
