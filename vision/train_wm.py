import argparse
from dataset import *
from models.vision_models import *
from models.world_models import *
from tqdm import tqdm
import time
import datetime
import torch.optim as optim
import torch
from torch.optim.lr_scheduler import MultiStepLR
from unet_model import UNet
from torch.optim.lr_scheduler import LambdaLR


# Script to train the world model on continuous action dataset

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
device = torch.device("cuda")
torch.Tensor(1).to(device)
parser = argparse.ArgumentParser()

parser.add_argument('--length', default=2, type=int, help='length of datasets')
parser.add_argument('--mov', default=False, type=bool, help='use actions that cause movement')
parser.add_argument('--encoder_dino', default=False, type=bool, help='use dino encoder')
parser.add_argument('--clust', default=False, type=bool, help='merge slots with agglo clustering')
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
#train_set = PokeContDataset(length = opt.length, transform=processor)

model = ContSlotAttentionAutoEncoder(resolution, opt.encoder_dino, opt.num_slots, opt.num_iterations, 
                                     opt.hid_dim,wm = True, mask_=opt.mask, clust= opt.clust).to(device)

if opt.load_model != None:
 model.load_my_state_dict(torch.load(opt.load_model)['model_state_dict'])
 #for param in model.encoder_cnn.parameters():
 #           param.requires_grad = False

tr_model = TransitionGNN(batch_size=opt.batch_size).to(device) 
tr_model.load_state_dict(torch.load('./res_3_wm.ckpt')['nps'])


criterion = nn.MSELoss()

train_dataloader = torch.utils.data.DataLoader(train_set, batch_size=opt.batch_size,
                        shuffle=True, num_workers=opt.num_workers, drop_last=True)
test_dataloader = torch.utils.data.DataLoader(eval_set, batch_size=opt.batch_size,
                        shuffle=True, num_workers=opt.num_workers, drop_last = True)

optimizer = optim.Adam(tr_model.parameters(), lr=opt.learning_rate) 
scheduler = MultiStepLR(optimizer, milestones=[10, 100], gamma=0.2)

start = time.time()

epsilon, loss_scale, ent_scale, seg_scale, mask_scale = 1e-5, 1, 1e-4, 1e-3, 0.0001
best_loss = 10
for epoch in range(1, opt.num_epochs):
    tr_model.train()
    j = 0
    total_loss = 0 
    for tr_images, images, actions in tqdm(train_dataloader):
        images = images.to(device)[:,:4] #.reshape(opt.batch_size*4, *images.shape[2:]) #.unsqueeze(1)
        tr_images = tr_images.to(device)[:,:4] #.reshape(opt.batch_size*4, *tr_images.shape[2:]) #.unsqueeze(1)
        actions = actions = actions.to(torch.float32).to(device)
        #print(images.shape)
        batch_size, frames, num_channels, width, height = (opt.batch_size,4,3,128,128) #images.shape
        with torch.no_grad():
                recon_combined, recons, masks, slots1, filters, slots_used = model(tr_images)

        high_rew = (actions[:,5] > 0.)
        oob = high_rew
        slots2 = slots1[:opt.batch_size] + tr_model(slots1[:opt.batch_size], actions[:, 1:4]) # maybe wo sum
        #slots2 = tr_model(slots1[:opt.batch_size], actions[:, 1:4]) 
        pred_obs = model.from_slots(slots2)[0]
        tr_loss = 1000*criterion(pred_obs[oob], images[oob,-1]) if oob.any() else torch.tensor(0.0, device=pred_obs.device)
        #tr_loss+= 1000*tr_loss2
        if j%32 == 0:
            print('loss ',(tr_loss.item()))
        loss = tr_loss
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
            with torch.no_grad():
                recon_combined, recons, masks, slots1, filters, slots_used = model(tr_images) 
                right_or = (actions[:,1] == 8/16)
                if right_or.any():
                        mikos+=1

                slots2 = slots1[:opt.batch_size] + tr_model(slots1[:opt.batch_size], actions[:, 1:4]) 
                pred_obs = model.from_slots(slots2)[0]
                
                tr_loss = 1000*criterion(pred_obs[right_or], images[right_or, -1]) if right_or.any() else torch.tensor(0.0, device=pred_obs.device)
                total_loss2 += tr_loss.item()
        total_loss2 = total_loss2 / ((len(test_dataloader)) if (not opt.wm and not opt.mov) else mikos)
        print ("Eval: {}, Loss: {}, Time: {}".format(epoch, total_loss2,
        datetime.timedelta(seconds=time.time() - start)))
 
    scheduler.step()
    if total_loss2 < best_loss:
        best_loss = total_loss2
        torch.save({
                'model_state_dict': model.state_dict(),
                'nps': tr_model.state_dict()
                }, opt.model_dir)
