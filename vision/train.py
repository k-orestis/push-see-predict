import os
import argparse
from dataset import *
from models.vision_models import *
from tqdm import tqdm
import time
import datetime
import torch.optim as optim
import torch
from torch.optim.lr_scheduler import MultiStepLR
from torchvision import transforms
from torchvision.utils import save_image
from transformers import ViTImageProcessor
from torch.optim.lr_scheduler import LambdaLR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
#device = torch.device("cuda")
torch.Tensor(1).to(device)
parser = argparse.ArgumentParser()

# A script to train the vision model on static images

parser.add_argument
parser.add_argument('--length', default=2, type=int, help='dataset length')
parser.add_argument('--encoder_dino', default=False, type=bool, help='use pretrained dino encoder')
parser.add_argument('--mov', default=False, type=bool, help='use actions that cause movement')
parser.add_argument('--rand', default=False, type=bool, help='use rand actions')
parser.add_argument('--cont', default=False, type=bool, help='continuous dataset')
parser.add_argument('--ent', default=False, type=bool, help='slot entropy in loss func')
parser.add_argument('--freeze_enc', default=False, type=bool, help='freeze encoder')
parser.add_argument('--load_model', default=None, type=str, help='where to load models' )
parser.add_argument('--model_dir', default='./tmp/model10.ckpt', type=str, help='where to save models' )
parser.add_argument('--img_dir', default='imgs', type=str, help='where to save imgs' )
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--num_slots', default=10, type=int, help='Number of slots in Slot Attention.')
parser.add_argument('--num_iterations', default=5, type=int, help='Number of attention iterations.')
parser.add_argument('--hid_dim', default=128, type=int, help='hidden dimension size')
parser.add_argument('--learning_rate', default=0.0005, type=float) #0.00005
parser.add_argument('--warmup_steps', default=5000, type=int, help='Number of warmup steps for the learning rate.')
parser.add_argument('--decay_rate', default=0.5, type=float, help='Rate for the learning rate decay.')
parser.add_argument('--decay_steps', default=10000, type=int, help='Number of steps for the learning rate decay.')
parser.add_argument('--num_workers', default=4, type=int, help='number of workers for loading data')
parser.add_argument('--num_epochs', default=100, type=int, help='number of workers for loading data')

opt = parser.parse_args()
resolution = (128, 128)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

processor = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            ])
if opt.cont:
    print('train on continuous heuristic dataset')
    train_set = PokeContDataset(length = opt.length, transform=processor)
    eval_set = PokeContDataset(length = 2, transform = processor, new_dt = True)
    opt.batch_size = opt.batch_size//4
elif opt.rand:
    print('train on continuous dataset with random actions')
    train_set = PokeContDataset(length = opt.length, transform=processor, rand_act = True)
    eval_set = PokeContDataset(length = 2, transform = processor)
    opt.batch_size = opt.batch_size//4
elif opt.mov:
    print('train on continuous dataset with moving actions')
    train_set = PokeContDatasetRefinev2(transform=processor)
    eval_set = PokeContDataset(length = 1, transform = processor, new_dt = 'hr')
    opt.batch_size = opt.batch_size//4
else:
    print('train on single frame dataset')
    train_set = PARTNET(length = opt.length, color=opt.color, split='train', transform=processor)
    eval_set = PokeContDataset(length = 2, transform = processor, new_dt = True)

model = SlotAttentionAutoEncoder(resolution, num_slots=opt.num_slots, encoder_dino = opt.encoder_dino,
                                 num_iterations= opt.num_iterations, hid_dim=opt.hid_dim, init_res=8, 
                                 freeze_enc=opt.freeze_enc).to(device)
params = [{'params': model.parameters()}]
optimizer = optim.Adam(params, lr=opt.learning_rate)
scheduler = MultiStepLR(optimizer, milestones=[40,80], gamma=0.2)

if opt.load_model != None:
 model.load_my_state_dict(torch.load(opt.load_model)['model_state_dict'])
 if 'optimizer_state_dict' in opt.load_model:
    optimizer.load_state_dict(opt.load_model['optimizer_state_dict'])


criterion = nn.MSELoss()



train_dataloader = torch.utils.data.DataLoader(train_set, batch_size=opt.batch_size,
                        shuffle=True, num_workers=2, drop_last = True)
test_dataloader = torch.utils.data.DataLoader(eval_set, batch_size=opt.batch_size,
                        shuffle=True, num_workers=2, drop_last = True)
# Learning rate scheduler settings
decay_rate = 0.5
decay_steps = 100000
warmup_steps = 10000

# Custom learning rate schedule with warmup and decay
def lr_lambda(step):
    if step < warmup_steps:
        # Linear warmup
        return step / warmup_steps
    else:
        # Exponential decay
        return decay_rate ** ((step - warmup_steps) / decay_steps)
# Create the scheduler
#scheduler = LambdaLR(optimizer, lr_lambda)


start = time.time()
i = 0
epsilon, loss_scale, ent_scale = 1e-5, 1, 1e-6 #starts from 1e-6 [e-4, e-3]
best_loss = 10
for epoch in range(1, opt.num_epochs):
    model.train()
    j = 0
    total_loss = 0

    for sample in tqdm(train_dataloader):
        i += 1

        if opt.cont or opt.rand or opt.mov:
            image = sample[1].to(device)[:,:4]
            input = sample[0].to(device)[:,:4]
            image = image.reshape(opt.batch_size*4, *image.shape[2:])
            input = input.reshape(opt.batch_size*4, *input.shape[2:])
        else:
            image = ((sample['image'].to(device))) #/ 255.0) - 0.5) * 2.0
            input = (sample['t_image'].to(device))

        
        recon_combined, recons, masks, slots = model(input)
        recon_loss = loss_scale * criterion(recon_combined, image)
        entropy_loss = ent_scale * -(masks * torch.log(masks + epsilon)).sum(dim=1).mean()
        if j%32 == 0:
            print('recon, ent, cos ',recon_loss.item(), entropy_loss.item(), )
            print('min max', torch.max(recon_combined).item(), torch.min(recon_combined).item(), torch.max(masks).item(), torch.min(masks).item())
        loss = recon_loss + (entropy_loss if opt.ent else 0)

        del recons, masks, slots

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        j+=1

    
    total_loss /= (len(train_dataloader))

    print ("Epoch: {}, Loss: {}, Time: {}".format(epoch, total_loss,
        datetime.timedelta(seconds=time.time() - start)))
    scheduler.step()

    if epoch%10 == 1: # evaluate
        model.eval()
        total_loss = 0
        for sample in tqdm(test_dataloader):
            image = sample[1].to(device)[:,0]
            input = sample[0].to(device)[:,0]
            with torch.no_grad():
                recon_combined, recons, masks, slots = model(input)
                recon_loss = loss_scale * criterion(recon_combined, image)
            loss = recon_loss + (entropy_loss if opt.ent else 0)
            total_loss += loss.item()
        total_loss /= (len(test_dataloader))
        print ("Eval: {}, Loss: {}, Time: {}".format(epoch, total_loss,
        datetime.timedelta(seconds=time.time() - start)))


    if total_loss < best_loss:
        best_loss = total_loss
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            }, opt.model_dir)
