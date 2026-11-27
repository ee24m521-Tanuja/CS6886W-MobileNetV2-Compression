import argparse, json, torch
from models.mobilenetv2 import MobileNetV2CIFAR
from compression.quantization import quantize_model
from compression.memory import parameter_memory, activation_memory
from utils.data import loaders
from train import evaluate

def main(a):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, test=loaders(a.data,a.batch_size,a.workers)
    ckpt=torch.load(a.checkpoint,map_location='cpu')
    cfg=ckpt.get('args',{})
    model=MobileNetV2CIFAR(width_mult=cfg.get('width',1.0),dropout=cfg.get('dropout',0.2))
    model.load_state_dict(ckpt['model']); model=model.to(device).eval()
    qmodel=quantize_model(model,a.weight_bits,a.activation_bits).to(device).eval()
    loss,acc=evaluate(qmodel,test,device)
    sample=next(iter(test))[0][:1].to(device)
    wm=parameter_memory(model,a.weight_bits); am=activation_memory(qmodel,sample,a.activation_bits)
    total_fp=wm['fp32_weight_mb']+am['fp32_activation_mb']
    total_c=wm['compressed_weight_mb']+am['compressed_activation_mb']
    result={'weight_bits':a.weight_bits,'activation_bits':a.activation_bits,
            'test_loss':loss,'test_acc':acc,**wm,**am,
            'total_fp32_mb':total_fp,'total_compressed_mb':total_c,
            'total_compression_ratio':total_fp/total_c}
    print(json.dumps(result,indent=2))
    if a.wandb:
        import wandb
        wandb.init(project=a.project,config={'weight_bits':a.weight_bits,'activation_bits':a.activation_bits})
        wandb.log(result); wandb.finish()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True)
    p.add_argument('--weight-bits',type=int,default=8); p.add_argument('--activation-bits',type=int,default=8)
    p.add_argument('--data',default='./data'); p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--workers',type=int,default=2); p.add_argument('--wandb',action='store_true')
    p.add_argument('--project',default='cs6886-mobilenet-compression-sweep'); main(p.parse_args())
