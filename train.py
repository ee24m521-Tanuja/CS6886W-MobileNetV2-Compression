import argparse, json, os, random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from models.mobilenetv2 import MobileNetV2CIFAR
from utils.data import loaders


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); correct = total = 0; loss_sum = 0.0
    ce = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x); loss_sum += ce(out, y).item() * y.size(0)
        correct += out.argmax(1).eq(y).sum().item(); total += y.size(0)
    return loss_sum / total, 100.0 * correct / total

def main(a):
    seed_all(a.seed); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, test_loader = loaders(a.data, a.batch_size, a.workers)
    model = MobileNetV2CIFAR(width_mult=a.width, dropout=a.dropout).to(device)
    opt = SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.weight_decay, nesterov=True)
    sched = CosineAnnealingLR(opt, T_max=a.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    os.makedirs(a.output, exist_ok=True); history=[]; best=0.0
    use_wandb = a.wandb
    if use_wandb:
        import wandb
        wandb.init(project=a.project, config=vars(a))
    for epoch in range(1, a.epochs + 1):
        model.train(); seen=correct=0; running=0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device); opt.zero_grad(set_to_none=True)
            out=model(x); loss=ce(out,y); loss.backward(); opt.step()
            running += loss.item()*y.size(0); correct += out.argmax(1).eq(y).sum().item(); seen += y.size(0)
        test_loss, test_acc = evaluate(model, test_loader, device); sched.step()
        row={'epoch':epoch,'train_loss':running/seen,'train_acc':100*correct/seen,
             'test_loss':test_loss,'test_acc':test_acc,'lr':sched.get_last_lr()[0]}
        history.append(row); print(json.dumps(row))
        if use_wandb: wandb.log(row)
        if test_acc > best:
            best=test_acc; torch.save({'model':model.state_dict(),'args':vars(a),'best_acc':best}, os.path.join(a.output,'best.pt'))
    with open(os.path.join(a.output,'history.json'),'w') as f: json.dump(history,f,indent=2)
    print(f'Best test accuracy: {best:.2f}%')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='./data'); p.add_argument('--output',default='./outputs')
    p.add_argument('--epochs',type=int,default=150); p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--workers',type=int,default=2); p.add_argument('--lr',type=float,default=0.05)
    p.add_argument('--weight-decay',type=float,default=4e-5); p.add_argument('--label-smoothing',type=float,default=0.1)
    p.add_argument('--width',type=float,default=1.0); p.add_argument('--dropout',type=float,default=0.2)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--wandb',action='store_true')
    p.add_argument('--project',default='cs6886-mobilenet-compression')
    main(p.parse_args())
