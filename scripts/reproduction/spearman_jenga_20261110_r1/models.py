"""Matched-initialization exact GPs using the fixed EpiK site kernels."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def kernel_for(arm, device):
    from epik.kernel import ConnectednessKernel, JengaKernel
    q = 10**(-1/12)
    log_rho = math.log((1-q)/(1+3*q))
    if arm == 'K_SITE':
        cls, theta = ConnectednessKernel, torch.full((12,), log_rho, dtype=torch.float64)
    else:
        assert arm == 'K_JENGA'
        cls, theta = JengaKernel, torch.zeros((12,5), dtype=torch.float64)
        theta[:,0] = log_rho
    return cls(4,12,theta0=theta,log_var0=torch.zeros(1,dtype=torch.float64),
               use_keops=False).to(device=device,dtype=torch.float64)


def site_factors(kernel):
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return kernel.get_site_kernels()
    finally:
        torch.set_default_dtype(dtype)


def covariance(kernel, left, right):
    gram = kernel.log_var.exp()
    for i, factor in enumerate(site_factors(kernel)):
        part = slice(4*i,4*i+4)
        gram = gram * (left[:,part] @ factor @ right[:,part].T)
    return gram


class SequenceGP:
    def __init__(self, codes, y, arm, steps, ledger):
        self.arm = arm
        self.kernel = kernel_for(arm,'cuda')
        self.codes = np.asarray(codes).copy()
        self.y = np.asarray(y,dtype=np.float64).copy()
        self.train = self.encode(codes)
        self.mean, self.scale = float(y.mean()), float(y.std())
        assert self.scale > 0
        targets = torch.as_tensor((y-self.mean)/self.scale,device='cuda').reshape(-1,1)
        noise = nn.Parameter(torch.tensor(math.log(.1),dtype=torch.float64,device='cuda'))
        optimizer = torch.optim.Adam([*self.kernel.parameters(),noise],lr=.05)
        eye = torch.eye(len(y),dtype=torch.float64,device='cuda')
        self.loss = []
        for _ in range(steps):
            ledger.add(kernel_step=1)
            optimizer.zero_grad(set_to_none=True)
            cov = covariance(self.kernel,self.train,self.train)+(noise.exp()+1e-6)*eye
            lower = torch.linalg.cholesky(cov)
            alpha = torch.cholesky_solve(targets,lower)
            nll = (.5*(targets*alpha).sum()+lower.diagonal().log().sum())/len(y)
            assert bool(torch.isfinite(nll)), 'Nonfinite GP objective'
            nll.backward()
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                       for p in [*self.kernel.parameters(),noise]), 'Nonfinite GP gradient'
            optimizer.step()
            self.loss.append(float(nll.detach()))
        with torch.no_grad():
            self.noise = float(noise.exp())
            cov = covariance(self.kernel,self.train,self.train)+(self.noise+1e-6)*eye
            self.alpha = torch.cholesky_solve(targets,torch.linalg.cholesky(cov))

    @staticmethod
    def encode(codes):
        return F.one_hot(torch.as_tensor(codes,dtype=torch.long,device='cuda'),4).flatten(1).double()

    @torch.no_grad()
    def predict(self, codes):
        cross = covariance(self.kernel,self.encode(codes),self.train)
        return (cross@self.alpha).flatten().cpu().numpy()*self.scale+self.mean

    def snapshot(self):
        return dict(train_codes=self.codes.copy(),train_y=self.y.copy(),
            train_onehot=self.train.detach().cpu().numpy().copy(),
            target_mean=np.asarray(self.mean),target_scale=np.asarray(self.scale),
            alpha=self.alpha.detach().cpu().numpy().copy(),
            theta=self.kernel.theta.detach().cpu().numpy().copy(),
            site_factors=site_factors(self.kernel).detach().cpu().numpy().copy(),
            variance=np.asarray(float(self.kernel.log_var.detach().exp())),noise=np.asarray(self.noise))

    def record(self):
        theta = self.kernel.theta.detach().cpu().numpy()
        result = dict(arm=self.arm,theta=theta.tolist(),variance=float(self.kernel.log_var.detach().exp()),
                      noise=self.noise,target_mean=self.mean,target_scale=self.scale,step_nll=self.loss,
                      parameter_count=sum(p.numel() for p in self.kernel.parameters())+1,
                      dtype='float64',alphabet='ACGU',jitter=1e-6)
        if self.arm == 'K_JENGA':
            logits = theta[:,1:]-theta[:,1:].max(1,keepdims=True)
            probabilities = np.exp(logits)/np.exp(logits).sum(1,keepdims=True)
            result.update(rho=np.exp(theta[:,0]).tolist(),allele_probabilities=probabilities.tolist())
        else:
            rho = np.exp(theta)
            result.update(rho=rho.tolist(),q=((1-rho)/(1+3*rho)).tolist())
        return result
