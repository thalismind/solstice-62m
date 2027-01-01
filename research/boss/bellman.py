"""Frozen grid only. Nguyen et al., arXiv:2312.16414v3, Eqs. 5–8."""
import numpy as np


def edge_costs(times, initial, endpoints, final):
    """Input endpoints are stored x_t - t*v_t. Integrate in descending noise time."""
    t = np.asarray(times, dtype=np.float64)
    x = np.asarray(initial, dtype=np.float64)
    n = len(t)-1
    if (n < 1 or t[0]!=1 or t[-1]!=0 or not np.all(np.diff(t)<0) or
            endpoints.shape != (n,*x.shape) or final.shape != x.shape):
        raise ValueError('expected descending Euler trace from 1 to 0')
    path = [x]
    velocity = []
    for j, endpoint in enumerate(endpoints):
        v = (x-endpoint)/t[j]
        velocity.append(v)
        x = x + (t[j+1]-t[j])*v
        path.append(x)
    if not np.isfinite(path).all() or not np.allclose(path[-1],final,rtol=0,atol=1e-7):
        raise ValueError('invalid trace endpoint')
    edges = np.full((n+1,n+1),np.inf)
    for j in range(n):
        for k in range(j+1,n+1):
            error = path[k]-path[j]-(t[k]-t[j])*velocity[j]
            edges[j,k] = np.square(error).sum()/len(initial)
    return edges


def shortest_path(edges, budget):
    """Exactly budget edges. Select the earliest next index on an exact tie."""
    n = len(edges)-1
    if edges.shape!=(n+1,n+1) or not 1<=budget<=n:
        raise ValueError('invalid path shape or budget')
    cost = np.full((budget+1,n+1),np.inf)
    successor = np.full(cost.shape,-1,dtype=int)
    cost[0,n] = 0.
    for b in range(1,budget+1):
        for j in range(n-b+1):
            candidates = edges[j,j+1:] + cost[b-1,j+1:]
            successor[b,j] = j+1+candidates.argmin()
            cost[b,j] = candidates.min()
    if not np.isfinite(cost[budget,0]):
        raise ValueError('no finite path')
    path = [0]
    for b in range(budget,0,-1):
        path.append(int(successor[b,path[-1]]))
    return path, float(cost[budget,0])
