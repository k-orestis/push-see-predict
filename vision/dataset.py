import os
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torch.utils.data import Dataset
import pickle as pkl


# 40 * 40 eisodes of length 6 items 2-10
class PARTNET(Dataset):
    def __init__(self, length = 2, color = False, transform = None):
        super(PARTNET, self).__init__()
        
        self.length = length
        cl = '_c' if color else ''
        self.root_dir = '../visual-pushing-grasping-master/logs' + cl #'../my_seg/visual-pushing-grasping-master/logs' #'../sec_seg/logs' #   
        self.files = os.listdir(self.root_dir)
        self.dir = [os.path.join(self.root_dir,f, 'data', 'color-images')  for f in self.files[:self.length]]

        self.img_transform = transforms.Compose([
                transforms.ToTensor()])
        self.tr = transform

    def __getitem__(self, index):
        path = self.dir[index//246]
        ep = (index%246) // 6
        num = (index%246) % 6
        image = Image.open(os.path.join(path, format((ep*1000 + num), "06") + ".0.color.png")).convert("RGB")
        image = image.resize((128 , 128))
        sample = {'image': self.img_transform(image), 't_image': self.tr(image)}
        return sample
            
    
    def __len__(self):
        return 246*len(self.dir)



class PokeContDataset(Dataset):
    def __init__(self, length  = 10, transform=None, new_dt = False, rand_act = False):
        super(PokeContDataset, self).__init__()
        self.length = length
        
        if new_dt:
             print('ne')
             dirr = '../visual-pushing-grasping-master/mixed_dataset_last'
        elif rand_act:
             dirr = '../visual-pushing-grasping-master/logs_random/logs'
        else:
             dirr =  '../visual-pushing-grasping-master/cont_dataset2' #'../my_seg/visual-pushing-grasping-master/logs/cont_dataset' #'./logs' #'../sec_seg/logs_cont'
        self.actions = []
        self.imgs = []
        self.tr_imgs = []
        self.new_dt = new_dt
        if new_dt:
             #self.rand_files = ['2025-01-18.16:44:59',  '2025-01-18.16:14:01',  '2025-01-18.15:43:17', '2025-01-18.15:12:46']
             self.rand_files = ['2025-02-04.14:01:12',  '2025-02-04.15:05:14', '2025-02-04.14:32:28', '2025-02-04.15:42:43' ]
             self.rand = []
        

        normalize = transforms.Normalize(
        mean= [0, 0, 0], #[0.4914, 0.4822, 0.4465],
        std=[0.5, 0.5, 0.5] # [0.2023, 0.1994, 0.2010],
        )
        self.im_transform = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor(),
            ])
        if transform is None:
            self.train_transform = self.im_transform
        else:
             self.train_transform = transform
        evala = 0     
        for f in os.listdir(dirr):
            print(f)
            if self.new_dt:
                if self.new_dt == 'r' and (f not in self.rand_files):
                    continue
                elif self.new_dt == 'hr' and (f in self.rand_files):
                    continue
            evala+=1
            if evala>length:
                break
            mikos_arxeiou = 0
            r = (self.new_dt and (f in self.rand_files))
            dirr2 = os.path.join(dirr,f, 'data', 'color-images')
            act_dir = os.path.join(dirr, f, 'transitions','executed-action.log.txt')
            list_in_pairs = [os.path.join(dirr2, i) for i in sorted(os.listdir(dirr2))]
            #list_in_pairs = [item for idx, item in enumerate(list_in_pairs) if (idx+1)%26 != 0]
            j = 0
            self.p = []
            while(j<len(list_in_pairs)):
                for i in range(5):
                    #print(list_in_pairs[j])
                    im = list_in_pairs[j]
                    cur_im = [im]
                    self.p.append(int(list_in_pairs[j].split('/')[-1].split('.')[0])//100)
                    j+=1
                    while((int(list_in_pairs[j].split('/')[-1].split('.')[0])%1000 // 100) == i):
                        im = list_in_pairs[j]
                        next_im = im
                        #print(list_in_pairs[j].split('/')[-1])
                        cur_im.append(next_im) 
                        j+=1
                        #if (j) == len(list_in_pairs):
                        #    break
                    for i in range(0, 5 - len(cur_im)):
                         #print('one', list_in_pairs[j].split('/')[-1])
                         cur_im.append(next_im)
                    self.imgs.append(cur_im)
                    mikos_arxeiou+=1
                j+=1
            
            self.actions.append((np.loadtxt(act_dir) / np.array([1, 16, 223, 223, 1]))[:mikos_arxeiou])
            if self.new_dt:
                self.rand+=((len(self.imgs) - len(self.rand))*[r])
            #print(f, (np.loadtxt(act_dir) / np.array([1, 16, 223, 223, 1])).shape, len(self.actions),len(self.imgs), len(self.tr_imgs), len(list_in_pairs) )
        self.actions = np.concatenate(self.actions, axis = 0)


        print('created dataset')
        print('action shape: ',self.actions.shape, 'image shape: ', len(self.imgs),  len(self.imgs[4]))


    def __len__(self):
            return len(self.actions)
        
    def __getitem__(self, idx):
            tr, r = [], []
            lista = self.imgs[idx]
            for im in lista:
                image = Image.open(im)
                r.append(self.im_transform(image).to(torch.float32).unsqueeze(0))
                tr.append(self.train_transform(image).to(torch.float32).unsqueeze(0))
            if self.new_dt:
                 return torch.cat(tr), torch.cat(r), self.actions[idx], self.rand[idx]

            else:
                return torch.cat(tr), torch.cat(r), self.actions[idx]
            

# dataset with actions that cause movement
class PokeContDatasetRefinev2(Dataset):
    def __init__(self, length  = 1, home = False, transform=None, new_dt = 'r', max_length = 4000):
        super(PokeContDatasetRefinev2, self).__init__()
        self.length = length
        print('refineee')
        
        dirr =  '../visual-pushing-grasping-master/logs/' #'../my_seg/visual-pushing-grasping-master/logs/cont_dataset' #'./logs' #'../sec_seg/logs_cont'
        self.actions = []
        max_length = max_length  # 2100
        self.imgs = []
        self.files = ['2025-03-23.21:54:01'] #['2025-03-22.15:49:50'] #['2025-03-20.17:20:32'] #['2025-02-18.18:08:22']
        

        normalize = transforms.Normalize(
        mean= [0, 0, 0], #[0.4914, 0.4822, 0.4465],
        std=[0.5, 0.5, 0.5] # [0.2023, 0.1994, 0.2010],
        )
        self.im_transform = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor(),
            ])
        if transform is None:
            self.train_transform = self.im_transform
        else:
             self.train_transform = transform
           
        for f in os.listdir(dirr):
            if f not in self.files:
                 continue
            print(f)
            dirr2 = os.path.join(dirr,f, 'data', 'color-images')
            act_dir = os.path.join(dirr, f, 'transitions','executed-action.log.txt')
            list_in_pairs = [os.path.join(dirr2, i) for i in sorted(os.listdir(dirr2))]
            #list_in_pairs = [item for idx, item in enumerate(list_in_pairs) if (idx+1)%26 != 0]
            j = 0
            it = 0
            self.p = []
            print(len(list_in_pairs))
            while(j<len(list_in_pairs)):
                for i in range(10):
                    #print(list_in_pairs[j])
                    im = list_in_pairs[j]
                    cur_im = [im]
                    j+=1
                    k = 0
                    while((int(list_in_pairs[j].split('/')[-1].split('.')[0])%1000 // 100) == i):
                        im = list_in_pairs[j]
                        next_im =im
                        cur_im.append(next_im)
                        j+=1
                        k+=1
                        #if (j) == len(list_in_pairs):
                        #    break
                    for i in range(0, 5 - len(cur_im)):
                         #print('one', list_in_pairs[j].split('/')[-1])
                         cur_im.append(next_im)
                    self.imgs.append(cur_im)
                    it+=1
                    if it == max_length:
                             break
                j+=1
                if it >= max_length:
                    break
            ll = it #len(self.imgs)
            print(ll)
            self.actions.append(np.loadtxt(act_dir) / np.array([1, 16, 223, 223, 1]))
            with open(os.path.join(dirr,f, 'rew.pkl'), 'rb') as f:
                data = pkl.load(f)
            self.rand = np.array(data['rew'])[:ll]
            #print(f, (np.loadtxt(act_dir) / np.array([1, 16, 223, 223, 1])).shape, len(self.actions),len(self.imgs), len(self.tr_imgs), len(list_in_pairs) )
        self.actions = np.concatenate(self.actions, axis = 0)[:ll] #[self.rand>0.01]
        self.actions = np.hstack((self.actions, self.rand.reshape(-1, 1)))
        self.imgs = (self.imgs)[:ll] #[self.rand>0.01]

        print('created dataset')
        print('action shape: ',self.actions.shape, 'image shape: ', len(self.imgs),  len(self.imgs[2]))


    def __len__(self):
            return len(self.actions)
        
    def __getitem__(self, idx):
        tr, r = [], []
        lista = self.imgs[idx]
        for im in lista:
            image = Image.open(im)
            r.append(self.im_transform(image).to(torch.float32).unsqueeze(0))
            tr.append(self.train_transform(image).to(torch.float32).unsqueeze(0))
        
        return torch.cat(tr), torch.cat(r), self.actions[idx]
