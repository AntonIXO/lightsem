"""A categorical distribution over motion patterns, conditioned on observed history and music."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SphericalVocabulary:
    def __init__(self,centroids,initial):
        self.centroids=np.asarray(centroids,dtype=np.float32)
        self.initial=np.asarray(initial,dtype=np.float32)

    @classmethod
    def fit(cls,x,weights,k=16):
        x=np.asarray(x,dtype=np.float64); weights=np.asarray(weights,dtype=np.float64)
        if x.ndim!=2 or x.shape[0]<k or weights.shape!=(len(x),) or not np.isfinite(x).all() or not (weights>0).all():
            raise ValueError("Invalid TRAIN motif geometry")
        if not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4):raise ValueError('Expected energy-normalized unit vectors')
        weights=weights/weights.sum();rng=np.random.default_rng(0)
        idx=[int(rng.choice(len(x),p=weights))];dist=np.maximum(0,2-2*x@x[idx[0]])
        while len(idx)<k:
            probs=weights*dist
            if probs.sum()<=0:raise ValueError('Insufficient independent motion patterns')
            idx.append(int(rng.choice(len(x),p=probs/probs.sum())));dist=np.minimum(dist,np.maximum(0,2-2*x@x[idx[-1]]))
        centers=x[idx].copy();initial=centers.copy()
        for _ in range(80):
            sim=x@centers.T;classes=sim.argmax(1)
            c=np.zeros_like(centers)
            for j in range(k):
                take=classes==j
                c[j]=np.einsum('i,id->d',weights[take],x[take]) if take.any() else x[np.argmax(weights*(1-sim.max(1)))]
            c/=np.linalg.norm(c,axis=1,keepdims=True).clip(1e-12)
            change=np.max(abs(c-centers));centers=c
            if change<1e-6:break
        return cls(centers,initial)

    def assign(self,x,initial=False):
        sim=np.asarray(x,dtype=np.float32)@(self.initial if initial else self.centroids).T
        return sim.argmax(1),np.maximum(0,2-2*sim.max(1))


class ConditionalMotif(nn.Module):
    def __init__(self,history_dim,nuisance_dim,k=16):
        super().__init__()
        self.history=nn.Sequential(nn.Linear(history_dim+5*nuisance_dim,96),nn.LayerNorm(96),
                                   nn.SiLU(),nn.Dropout(.12),nn.Linear(96,64),nn.SiLU())
        self.acoustic=nn.Sequential(nn.Linear(144,32),nn.LayerNorm(32),nn.SiLU())
        self.phrase=nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Dropout(.12))
        self.output=nn.Sequential(nn.Linear(3*64,64),nn.SiLU(),nn.Linear(64,k))

    def forward(self,h,n,a):
        i=self.history(torch.cat((h,n.flatten(1)),1))
        j=self.phrase(self.acoustic(a).flatten(1))
        return self.output(torch.cat((i,j,i*j),1))
