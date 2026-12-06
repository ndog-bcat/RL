"""A train-only closed path and signed speed dynamics along that path."""
import numpy as np
import torch
from torch import nn

PATH_REPRESENTATION = 'closed_path_speed_v1'


class ClosedPath:
    def __init__(self, vertices):
        self.vertices=np.asarray(vertices,dtype=float)
        if self.vertices.ndim!=2 or self.vertices.shape[1]!=2 or len(self.vertices)<8:
            raise ValueError('Need at least eight 2D path vertices')
        self.edges=np.roll(self.vertices,-1,axis=0)-self.vertices
        self.lengths=np.linalg.norm(self.edges,axis=1)
        if not np.isfinite(self.vertices).all() or np.min(self.lengths)<1e-8:
            raise ValueError('Degenerate path')
        self.perimeter=float(self.lengths.sum())
        self.starts=np.r_[0,np.cumsum(self.lengths)[:-1]]

    @classmethod
    def fit(cls,positions,bins=64):
        """Radial medians around the pivot origin; validation is never supplied."""
        p=np.asarray(positions,dtype=float)
        angle=np.mod(np.arctan2(p[:,1],p[:,0]),2*np.pi)
        radius=np.linalg.norm(p,axis=1)
        index=np.floor(angle/(2*np.pi)*bins).astype(int)%bins
        radii=np.full(bins,np.nan);hits=np.bincount(index,minlength=bins)
        for i in range(bins):
            if hits[i]>=3:radii[i]=np.median(radius[index==i])
        valid=np.flatnonzero(np.isfinite(radii))
        if len(valid)<bins*.8:
            raise ValueError('Insufficient path coverage: need >=80% angular bins with >=3 training observations')
        missing=np.flatnonzero(~np.isfinite(radii))
        radii[missing]=np.interp(missing,np.r_[valid-bins,valid,valid+bins],np.tile(radii[valid],3))
        # Light circular smoothing suppresses detector jitter without a rectangle constraint.
        radii=(np.roll(radii,1)+2*radii+np.roll(radii,-1))/4
        theta=(np.arange(bins)+.5)*2*np.pi/bins
        path=cls(np.column_stack((radii*np.cos(theta),radii*np.sin(theta))))
        return path,dict(bins=bins,observed_bins=len(valid),interpolated_bins=len(missing),
                         bin_counts=hits.tolist(),assumption='Single star-shaped closed route around pivot origin')

    def project(self,positions):
        p=np.asarray(positions);shape=p.shape[:-1];flat=p.reshape(-1,2)
        # Small chunks keep memory bounded for long recordings.
        phases=[];distances=[]
        for chunk in np.array_split(flat,max(1,int(np.ceil(len(flat)/2048)))):
            delta=chunk[:,None,:]-self.vertices[None,:,:]
            u=np.clip(np.sum(delta*self.edges,axis=-1)/(self.lengths**2),0,1)
            projected=self.vertices[None,:,:]+u[:,:,None]*self.edges[None,:,:]
            d2=np.sum((chunk[:,None,:]-projected)**2,axis=-1)
            j=np.argmin(d2,axis=1);rows=np.arange(len(chunk))
            phases.append((self.starts[j]+u[rows,j]*self.lengths[j])/self.perimeter)
            distances.append(np.sqrt(d2[rows,j]))
        return np.concatenate(phases).reshape(shape),np.concatenate(distances).reshape(shape)

    def position_tangent(self,phase):
        q=np.mod(np.asarray(phase),1)*self.perimeter
        j=np.searchsorted(self.starts,q,side='right')-1
        u=(q-self.starts[j])/self.lengths[j]
        point=self.vertices[j]+u[...,None]*self.edges[j]
        tangent=self.edges[j]/self.lengths[j,None]
        return point,tangent

    def encode(self,states):
        phase,_=self.project(states[...,:2])
        _,tangent=self.position_tangent(phase)
        speed=np.sum(states[...,2:]*tangent,axis=-1)/self.perimeter
        return phase,speed


def phase_features(phase,speed,actions,previous_dt,age,dt):
    rows=torch.stack((torch.sin(2*torch.pi*phase),torch.cos(2*torch.pi*phase),
                      speed,actions,previous_dt,age),dim=-1)
    return torch.cat((rows.flatten(1),dt.reshape(-1,1)),dim=1)


class PathSpeedNet(nn.Module):
    def __init__(self,history=5,hidden=64):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(history*6+1,hidden),nn.SiLU(),
                               nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,1))

    def forward(self,x):return self.net(x).squeeze(-1)


class PathDynamics:
    """Adapter for the existing 75-feature relative-coordinate preview/evaluator."""
    def __init__(self,path,net,history,rate_scale,device='cpu'):
        self.path=path;self.net=net.to(device).eval();self.history=history
        self.rate_scale=float(rate_scale);self.device=torch.device(device)

    @classmethod
    def from_checkpoint(cls,c,device='cpu'):
        net=PathSpeedNet(c['history'],c['hidden_dim']);net.load_state_dict(c['state_dict'])
        return cls(ClosedPath(c['path_vertices']),net,c['history'],c['rate_scale'],device)

    @torch.no_grad()
    def predict_next(self,x,state,dt):
        x=np.asarray(x);h=self.history
        if x.shape[1]!=h*13+10:raise ValueError('Expected pivot_relative_v1 feature layout')
        rows=x[:,:h*13].reshape(-1,h,13)
        pivot0=x[:,-9:-7]
        states=np.concatenate((rows[:,:,:2]+pivot0[:,None,:],rows[:,:,8:10]),axis=-1)
        phase,speed=self.path.encode(states)
        tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=self.device)
        f=phase_features(tensor(phase),tensor(speed),tensor(rows[:,:,10]),
                         tensor(rows[:,:,11]),tensor(rows[:,:,12]),tensor(dt))
        rate=self.net(f).cpu().numpy()*self.rate_scale
        next_phase=phase[:,-1]+np.asarray(dt)*rate
        position,tangent=self.path.position_tangent(next_phase)
        return np.concatenate((position,tangent*(rate*self.path.perimeter)[:,None]),axis=1)
