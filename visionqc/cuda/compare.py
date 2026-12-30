import numpy as np
import qc
import sys

def load(name, *shape):
    return np.fromfile(name + '.bin', dtype='f').reshape(shape)

x = load('features', 128, 100, 1024)
mu = load('mean', 1024, 100)
w = load('weights', 1024, 100, 100)
ref = load('expected', 128, 1024)
for b in (1, 8, 32, 128):
    def numpy_score():
        return np.linalg.norm(w.transpose(0,2,1) @ (x[:b].transpose(2,1,0)-mu[...,None]), axis=1).T
    qc.compare(numpy_score(), ref[:b])
    qc.measure('numpy_cached', b, numpy_score, None)

if '--cpu' in sys.argv:
    sys.exit()

import torch
from visionqc.models.padim import PaDiM
torch.set_grad_enabled(False)
torch.manual_seed(17)
torch.backends.cuda.matmul.allow_tf32 = False
X, M, L, W = [torch.from_numpy(a).cuda() for a in (x,mu,load('chol',1024,100,100),w)]

def solve(a, mean, lower):
    y = torch.linalg.solve_triangular(lower, a.permute(2,1,0)-mean[...,None], upper=False)
    return y.square().sum(1).sqrt().T

def bench(label, b, fn, expected):
    qc.compare(fn().cpu().numpy(), expected)
    qc.measure(label, b, fn, torch.cuda.synchronize)

for b in (1, 8, 32, 128):
    a = X[:b]
    bench('torch_solve', b, lambda: solve(a,M,L), ref[:b])
    bench('torch_cached', b, lambda: torch.linalg.vector_norm(
        W.transpose(1,2) @ (a.permute(2,1,0)-M[...,None]), dim=1).T, ref[:b])
    bench('cuda_pybind', b, lambda: qc.score(a,M,W), ref[:b])

from integration import bind_map

model = PaDiM(pretrained=False).cuda().eval()
model.fit([{'image':torch.randn(8,3,256,256,device='cuda')} for _ in range(4)],torch.device('cuda'))
images = torch.randn(8,3,256,256,device='cuda')
predict = bind_map(model)
emb = model.embed(images)
expected = model.anomaly_map(images).cpu().numpy()
qc.measure('embedding',8,lambda: model.embed(images),torch.cuda.synchronize)
qc.measure('distance',8,lambda: solve(emb,model.mean,model.chol),torch.cuda.synchronize)
bench('original_map',8,lambda: model.anomaly_map(images),expected)
bench('custom_map',8,lambda: predict(images),expected)
