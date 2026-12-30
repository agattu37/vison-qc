import torch, qc
from visionqc.models.autoencoder import gaussian_blur_map
def bind_map(model):
    mean = model.mean.contiguous()
    eye = torch.eye(mean.size(1),device=mean.device).expand_as(model.chol)
    weights = torch.linalg.solve_triangular(model.chol,eye,upper=False).transpose(1,2).contiguous()
    def predict(images):
        with torch.cuda.device(images.device):
            dist = qc.score(model.embed(images).contiguous(),mean,weights)
            grid = dist.view(len(images),1,model.embed_grid,model.embed_grid)
            up = torch.nn.functional.interpolate(grid,images.shape[-2:],mode='bilinear',align_corners=False)
            return gaussian_blur_map(up.squeeze(1),model.smooth_sigma)
    return predict
