import argparse
from dataset import *
from models.vision_models import *
from tqdm import tqdm
import time
import datetime
import torch.optim as optim
import torch
from torch.optim.lr_scheduler import MultiStepLR
from unet_model import UNet
from torch.optim.lr_scheduler import LambdaLR

# Script to train the vision model on continuous action dataset

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
parser = argparse.ArgumentParser()

parser.add_argument('--length', default=2, type=int, help='length of datasets')
parser.add_argument('--mov', default=False, type=bool, help='use actions that cause movement')
parser.add_argument('--encoder_dino', default=False, type=bool, help='use dino encoder')
parser.add_argument('--clust', default=False, type=bool, help='merge slots with agglo clustering')
parser.add_argument('--ent', default=False, type=bool, help='add entropy to loss func')
parser.add_argument('--load_model', default=None, type=str, help='where to load models from' )
parser.add_argument('--model_dir', default='./tmp/model10.ckpt', type=str, help='where to save models' )
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--num_slots', default=10, type=int, help='Number of slots in Slot Attention.')
parser.add_argument('--num_iterations', default=5, type=int, help='Number of attention iterations.')
parser.add_argument('--hid_dim', default=128, type=int, help='hidden dimension size')
parser.add_argument('--learning_rate', default=0.0005, type=float) #for not wm 0.00005
parser.add_argument('--warmup_steps', default=10000, type=int, help='Number of warmup steps for the learning rate.')
parser.add_argument('--decay_rate', default=0.5, type=float, help='Rate for the learning rate decay.')
parser.add_argument('--decay_steps', default=100000, type=int, help='Number of steps for the learning rate decay.')
parser.add_argument('--num_workers', default=8, type=int, help='number of workers for loading data')
parser.add_argument('--num_epochs', default=1000, type=int, help='number of workers for loading data')



opt = parser.parse_args()
resolution = (128, 128)

processor = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            ])

if not opt.mov:
    train_set = PokeContDataset(length = opt.length, transform=processor, rand_act = True)
else:
    train_set = PokeContDatasetRefinev2(transform=processor, max_length = 3700)

eval_set = PokeContDataset(length = 4, transform = processor, new_dt = 'hr')

model = ContSlotAttentionAutoEncoder(resolution, opt.encoder_dino, opt.num_slots, opt.num_iterations, 
                                     opt.hid_dim,wm = opt.wm, clust= opt.clust).to(device)

if opt.load_model != None:
 model.load_my_state_dict(torch.load(opt.load_model)['model_state_dict'])
 #for param in model.encoder_cnn.parameters():
 #           param.requires_grad = False


criterion = nn.MSELoss()

params = [{'params': model.parameters()}]

train_dataloader = torch.utils.data.DataLoader(train_set, batch_size=opt.batch_size,
                        shuffle=True, num_workers=opt.num_workers, drop_last=True)
test_dataloader = torch.utils.data.DataLoader(eval_set, batch_size=opt.batch_size,
                        shuffle=True, num_workers=opt.num_workers, drop_last = True)
optimizer = optim.Adam(params, lr=opt.learning_rate)
scheduler = MultiStepLR(optimizer, milestones=[10, 100], gamma=0.2)

start = time.time()

epsilon, loss_scale, ent_scale, seg_scale, mask_scale = 1e-5, 1, 1e-4, 1e-3, 0.0001
best_loss = 10
for epoch in range(1, opt.num_epochs):
    model.train()
    j = 0
    total_loss = 0
    if epoch == 1:
        # Keep learning rate at 1e-6 for the first epoch
        for param_group in optimizer.param_groups:
            param_group['lr'] = 1e-6
    elif epoch == 2:
        # Set learning rate to 1e-4 from the second epoch
        for param_group in optimizer.param_groups:
            param_group['lr'] = opt.learning_rate
   # else:
        # Use the learning rate scheduler for subsequent epochs
    #    scheduler.step()
    
    for tr_images, images, actions in tqdm(train_dataloader):
        images = images.to(device)[:,:4] #.reshape(opt.batch_size*4, *images.shape[2:]) #.unsqueeze(1)
        tr_images = tr_images.to(device)[:,:4] #.reshape(opt.batch_size*4, *tr_images.shape[2:]) #.unsqueeze(1)
        actions = actions = actions.to(torch.float32).to(device)

        batch_size, frames, num_channels, width, height = (opt.batch_size,4,3,128,128) #images.shape
        
        recon_combined, recons, masks, slots1, filters, slots_used = model(tr_images) #, actions[:,1:4])
        recon_loss = loss_scale * criterion(recon_combined, images)
        masks_ent = masks.reshape(batch_size * frames, opt.num_slots, 1, width, height)
        entropy_loss = ent_scale * -(masks_ent * torch.log(masks_ent + epsilon)).sum(dim=1).mean()
        
        if j%32 == 0:
            print('recon, ent ',(recon_loss.item()), (entropy_loss.item()), (slots_used.item() if opt.clust else 0))
            print('min max', torch.max(recon_combined).item(), torch.min(recon_combined).item(), torch.max(masks).item(), torch.min(masks).item())         
        loss = (recon_loss) + (entropy_loss if opt.ent else 0) 
        total_loss += loss.item()

        optimizer.zero_grad()
        if loss.item() >0:
            loss.backward()
        optimizer.step()
        j+=1

    total_loss /= len(train_dataloader)

    print ("Epoch: {}, Loss: {}, Time: {}".format(epoch, total_loss,
        datetime.timedelta(seconds=time.time() - start)))
    
    if epoch%2==1: # evaluate
        model.eval()
        total_loss2 = 0
        mikos = 0
        for sample in tqdm(test_dataloader):
            images = sample[1].to(device)[:,:4]
            tr_images = sample[0].to(device)[:,:4]
            actions = sample[2].to(torch.float32).to(device)
            #images = images.to(device)[:,:4] #.reshape(opt.batch_size*4, *images.shape[2:]) #.unsqueeze(1)
            #tr_images = tr_images.to(device)[:,:4] #.reshape(opt.batch_size*4, *tr_images.shape[2:]) #.unsqueeze(1)
            with torch.no_grad():
                recon_combined, recons, masks, slots1, filters, slots_used = model(tr_images) #, actions[:,1:4])
                right_or = (actions[:,1] == 8/16) # test actions with the right orientation
                if right_or.any():
                        mikos+=1                
                if not opt.mov:
                    recon_loss = loss_scale * criterion(recon_combined, images)
                else:
                    recon_loss = loss_scale * criterion(recon_combined[right_or], images[right_or]) if right_or.any() else torch.tensor(0.0, device=recon_combined.device)
                total_loss2+=recon_loss.item() 
        total_loss2 = total_loss2 / ((len(test_dataloader)) if (not opt.mov) else mikos)
        print ("Eval: {}, Loss: {}, Time: {}".format(epoch, total_loss2,
        datetime.timedelta(seconds=time.time() - start)))
 
    scheduler.step()
    if total_loss2 < best_loss:
        best_loss = total_loss2
        torch.save({
            'model_state_dict': model.state_dict(),
            }, opt.model_dir)

