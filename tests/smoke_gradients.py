import torch
from config import RASplatConfig
from lib.network import RASplatModel
torch.manual_seed(1314)
cfg=RASplatConfig().get_cfg()
cfg.raft.max_disp=32
cfg.raft.train_iters=18
cfg.raft.mixed_precision=False
model=RASplatModel(cfg,with_gaussian=True).cuda().train()
model.raft_stereo.freeze_bn()
data={}
for name,baseline in [('lmain',10.),('rmain',-10.)]:
 intr=torch.tensor([[[50.,0.,32.],[0.,50.,32.],[0.,0.,1.]]],device='cuda')
 data[name]={'img':torch.rand(1,3,64,64,device='cuda')*2-1,
 'flow':torch.full((1,1,64,64),2. if name=='lmain' else -2.,device='cuda'),
 'valid':torch.ones(1,1,64,64,device='cuda'), 'mask':torch.ones(1,1,64,64,device='cuda'),
 'intr':intr, 'ref_intr':intr.clone(), 'extr':torch.eye(4,device='cuda')[:3].unsqueeze(0),
 'Tf_x':torch.tensor([baseline],device='cuda')}
data,loss,_=model(data,is_train=True)
attribute_loss=sum(data[v][k].square().mean() for v in ['lmain','rmain'] for k in ['rot_maps','scale_maps','opacity_maps'])
attribute_loss.backward(retain_graph=True)
for name,module in [('image_encoder',model.img_encoder),('stereo',model.raft_stereo),('voxel',model.gs_parm_regresser.voxel_feat_mlp)]:
 grads=[p.grad for p in module.parameters() if p.grad is not None]
 assert grads and all(torch.isfinite(g).all() for g in grads),name
 norm=sum(g.abs().sum().item() for g in grads)
 assert norm>0,(name,norm)
 print(name,'attribute gradient L1',norm)
model.zero_grad(set_to_none=True)
loss.backward()
assert torch.isfinite(loss)
print('geometry_loss',loss.item(),'dual_view_ratio',data['voxel_gs']['stats']['dual_view_voxel_ratio'].item())
print('CUDA forward and both backward paths passed')
