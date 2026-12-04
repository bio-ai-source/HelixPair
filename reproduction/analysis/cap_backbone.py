from torch import nn
import torch
from helixpair.model import TFHierarchyEmbedding, FlatTFEmbedding, SharedTFEmbedding, MonomerEnergyHead

class SingleReference(nn.Module):
    """Actual existing embedding/monomer classes, with no unused pair modules."""
    def __init__(self, specification):
        super().__init__()
        s = specification
        if s['use_shared_tf_embedding']:
            self.embedding = SharedTFEmbedding(s['embedding_dim'])
        elif s['use_hierarchy_embedding']:
            self.embedding = TFHierarchyEmbedding(s['num_families'], s['num_subfamilies'],
                s['num_paralogs'], s['num_tfs'], s['embedding_dim'])
        else:
            self.embedding = FlatTFEmbedding(s['num_tfs'], s['embedding_dim'])
        self.monomer_head = MonomerEnergyHead(s['sequence_channels'], s['embedding_dim'], s['monomer_hidden_dim'])
        self.use_anchor_refinement = s['use_anchor_refinement']

    def forward(self, anchor, **ids):
        context = self.embedding(**ids)
        energy, _ = self.monomer_head(anchor, context, use_anchor_refinement=self.use_anchor_refinement)
        return -energy

class FirstMax(nn.Module):
    def forward(self,x):return torch.max(x,dim=-1,keepdim=True).values

class Residual(nn.Module):
    def __init__(self,method,stats):
        super().__init__();self.method=method
        if method=='generic_control':
            self.head=nn.Sequential(nn.Linear(1491,47),nn.GELU(),nn.Linear(47,1))
            self.register_buffer('input_mean',stats['input_mean'].clone());self.register_buffer('input_scale',stats['input_scale'].clone())
        else:
            self.encoder=nn.Sequential(nn.Conv1d(13,64,9,padding=4),nn.GELU(),nn.Conv1d(64,64,7,padding=3),nn.GELU(),nn.Conv1d(64,64,5,padding=2),nn.GELU(),FirstMax())
            if method=='anchor_candidate':self.projector=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,16),nn.GELU())
            self.readout=nn.Sequential(nn.Linear(243 if method=='anchor_candidate' else 179,50),nn.GELU(),nn.Linear(50,1))
            self.register_buffer('geometry_mean',stats['mean'].clone());self.register_buffer('geometry_scale',stats['scale'].clone())
    def forward(self,b,ix):
        interface=b['masked_interface_tensor' if self.method=='masked_control' else 'interface_tensor'][ix]
        left,right=b['left_embedding'][ix],b['right_embedding'][ix]
        geometry=b['geometry_features'][ix];ll,rl=b['left_latent'][ix],b['right_latent'][ix]
        if self.method=='generic_control':
            x=torch.cat([interface.flatten(1),left*right,left,right,geometry,ll,rl],-1)
            return -self.head((x-self.input_mean)/self.input_scale).squeeze(-1)
        x=torch.cat([self.encoder(interface).squeeze(-1),left*right,left,right,(geometry-self.geometry_mean)/self.geometry_scale],-1)
        if self.method=='anchor_candidate':
            ql,qr=self.projector(ll),self.projector(rl);x=torch.cat([x,ql,qr,ql*qr,ql-qr],-1)
        return -self.readout(x).squeeze(-1)
