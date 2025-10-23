import numpy as np 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim
import ipdb
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from ops import *
def important_notec3(g_x):
    max_idx = torch.argmax(g_x, dim=2, keepdim=True)  
    g_x.zero_()  
    g_x.scatter_(2, max_idx, 1)  

    return g_x

class sample_generator(nn.Module):
    def __init__(self, pitch_range):
        super(sample_generator, self).__init__()
        self.gf_dim   = 64
        self.y_dim   = 13
        self.n_channel = 256
        self.y_embedding = nn.Sequential(
            nn.Linear(self.y_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        

        self.h1      = nn.ConvTranspose2d(in_channels=208, out_channels=pitch_range, kernel_size=(2,1), stride=(2,2))
        self.h2      = nn.ConvTranspose2d(in_channels=208, out_channels=pitch_range, kernel_size=(2,1), stride=(2,2))
        self.h3      = nn.ConvTranspose2d(in_channels=208, out_channels=pitch_range, kernel_size=(2,1), stride=(2,2))
        self.h4      = nn.ConvTranspose2d(in_channels=208, out_channels=1, kernel_size=(1,pitch_range), stride=(1,2))

        self.h0_prev = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=(1,pitch_range), stride=(1,2))
        self.h1_prev = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2,1), stride=(2,2))
        self.h2_prev = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2,1), stride=(2,2))
        self.h3_prev = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2,1), stride=(2,2))

        self.linear1 = nn.Linear(164,1024)
        self.linear2 = nn.Linear(1088,self.gf_dim*2*2*1)

    def forward(self, z, prev_x, y ,batch_size,pitch_range):

        # h3_prev = F.leaky_relu(self.batch_nor_256(self.h0_prev(prev_x)),0.2)
        h0_prev = lrelu(batch_norm_2d_cpu(self.h0_prev(prev_x)),0.2)   #[72, 16, 16, 1]
        h1_prev = lrelu(batch_norm_2d_cpu(self.h1_prev(h0_prev)),0.2)  #[72, 16, 8, 1]
        h2_prev = lrelu(batch_norm_2d_cpu(self.h2_prev(h1_prev)),0.2)  #[72, 16, 4, 1]
        h3_prev = lrelu(batch_norm_2d_cpu(self.h3_prev(h2_prev)),0.2)  #[72, 16, 2, 1])

        y_embedded = self.y_embedding(y)
        yb = y_embedded.view(batch_size,  64, 1, 1)  #(72,13,1,1)

        z = torch.cat((z,y_embedded),1)         #(72,113)

        h0 = F.relu(batch_norm_1d_cpu(self.linear1(z)))    #(72,1024)
        h0 = torch.cat((h0,y_embedded),1)   #(72,1037)

        h1 = F.relu(batch_norm_1d_cpu(self.linear2(h0)))   #(72, 256)
        h1 = h1.view(batch_size, self.gf_dim * 2, 2, 1)     #(72,128,2,1)
        h1 = conv_cond_concat(h1,yb) #(b,141,2,1)
        h1 = conv_prev_concat(h1,h3_prev)  #(72, 157, 2, 1)

        h2 = F.relu(batch_norm_2d_cpu(self.h1(h1)))  #(72, 128, 4, 1)
        h2 = conv_cond_concat(h2,yb) #([72, 141, 4, 1])
        h2 = conv_prev_concat(h2,h2_prev)  #([72, 157, 4, 1])

        h3 = F.relu(batch_norm_2d_cpu(self.h2(h2)))  #([72, 128, 8, 1]) 
        h3 = conv_cond_concat(h3,yb)  #([72, 141, 8, 1])
        h3 = conv_prev_concat(h3,h1_prev) #([72, 157, 8, 1])

        h4 = F.relu(batch_norm_2d_cpu(self.h3(h3)))  #([72, 128, 16, 1])
        h4 = conv_cond_concat(h4,yb)  #([72, 141, 16, 1])
        h4 = conv_prev_concat(h4,h0_prev) #([72, 157, 16, 1])

        g_x = torch.sigmoid(self.h4(h4)) #([72, 1, 16, 128])

        return important_notec3(g_x)



class generator(nn.Module):
    def __init__(self,pitch_range):
        super(generator, self).__init__()
        self.gf_dim   = 64
        self.y_dim   = 13
        self.n_channel = 256

        self.y_embedding = nn.Sequential(
            nn.Linear(self.y_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )

        self.h1      = nn.ConvTranspose2d(in_channels=208, out_channels=pitch_range, kernel_size=(2,1), stride=(2,2))
        self.h2      = nn.ConvTranspose2d(in_channels=208, out_channels=pitch_range, kernel_size=(2,1), stride=(2,2))
        self.h3      = nn.ConvTranspose2d(in_channels=208, out_channels=pitch_range, kernel_size=(2,1), stride=(2,2))
        self.h4      = nn.ConvTranspose2d(in_channels=208, out_channels=1, kernel_size=(1,pitch_range), stride=(1,2))

        self.h0_prev = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=(1,pitch_range), stride=(1,2))
        self.h1_prev = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2,1), stride=(2,2))
        self.h2_prev = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2,1), stride=(2,2))
        self.h3_prev = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2,1), stride=(2,2))

        self.linear1 = nn.Linear(164,1024)
        self.linear2 = nn.Linear(1088,self.gf_dim*2*2*1)

    def forward(self, z, prev_x, y ,batch_size,pitch_range):

        # h3_prev = F.leaky_relu(self.batch_nor_256(self.h0_prev(prev_x)),0.2)
        h0_prev = lrelu(batch_norm_2d(self.h0_prev(prev_x)),0.2)   #[72, 16, 16, 1]
        h1_prev = lrelu(batch_norm_2d(self.h1_prev(h0_prev)),0.2)  #[72, 16, 8, 1]
        h2_prev = lrelu(batch_norm_2d(self.h2_prev(h1_prev)),0.2)  #[72, 16, 4, 1]
        h3_prev = lrelu(batch_norm_2d(self.h3_prev(h2_prev)),0.2)  #[72, 16, 2, 1])

        y_embedded = self.y_embedding(y)
        yb = y_embedded.view(batch_size, 64, 1, 1) #MODIFIED  #(72,13,1,1)

        z = torch.cat((z,y_embedded),1)  #MODIFIED #(72,113)

        h0 = F.relu(batch_norm_1d(self.linear1(z)))  #NOW IS (72,1024)  #(72,1024)
        h0 = torch.cat((h0,y_embedded),1)   #MODIFIED NOW (72, 1088) #(72,1037)

        h1 = F.relu(batch_norm_1d(self.linear2(h0)))   #(72, 256)
        h1 = h1.view(batch_size, self.gf_dim * 2, 2, 1)     #(72,128,2,1)
        h1 = conv_cond_concat(h1,yb) #(b,141,2,1)
        h1 = conv_prev_concat(h1,h3_prev)  #(72, 157, 2, 1)

        h2 = F.relu(batch_norm_2d(self.h1(h1)))  #(72, 128, 4, 1)
        h2 = conv_cond_concat(h2,yb) #([72, 141, 4, 1])
        h2 = conv_prev_concat(h2,h2_prev)  #([72, 157, 4, 1])

        h3 = F.relu(batch_norm_2d(self.h2(h2)))  #([72, 128, 8, 1]) 
        h3 = conv_cond_concat(h3,yb)  #([72, 141, 8, 1])
        h3 = conv_prev_concat(h3,h1_prev) #([72, 157, 8, 1])

        h4 = F.relu(batch_norm_2d(self.h3(h3)))  #([72, 128, 16, 1])
        h4 = conv_cond_concat(h4,yb)  #([72, 141, 16, 1])
        h4 = conv_prev_concat(h4,h0_prev) #([72, 157, 16, 1])

        g_x = torch.sigmoid(self.h4(h4)) #([72, 1, 16, 128])

        return g_x


class discriminator(nn.Module):
    def __init__(self,pitch_range):
        super(discriminator, self).__init__()

        self.df_dim = 64
        self.dfc_dim = 1024
        self.y_dim = 13

        self.h0_prev = nn.Conv2d(in_channels=14, out_channels=14, kernel_size=(2,pitch_range), stride=(2,2))
        #out channels = y_dim +1 
        self.h1_prev = nn.Conv2d(in_channels=27, out_channels=77, kernel_size=(4,1), stride=(2,2))
        # out channels = df_dim + y_dim
        self.linear1 = nn.Linear(244,self.dfc_dim)
        self.linear2 = nn.Linear(1037,1)

    def forward(self,x,y,batch_size,pitch_range):        

        yb = y.view(batch_size,self.y_dim, 1, 1)
        x = conv_cond_concat(x, yb)  #x.shape torch.Size([72, 14, 16, 128])
        
        #h0 = lrelu(self.h0_prev(x),0.2)
        h0 = torch.nn.functional.leaky_relu(self.h0_prev(x), 0.2)  # Out-of-place version
        fm = h0
        h0 = conv_cond_concat(h0, yb) #torch.Size([72, 27, 8, 1])

        h1 = lrelu(batch_norm_2d(self.h1_prev(h0)),0.2)  #torch.Size([72, 77, 3, 1])
        h1 = h1.view(batch_size, -1)  #torch.Size([72, 231])
        h1 = torch.cat((h1,y),1)  #torch.Size([72, 244])

        h2 = lrelu(batch_norm_1d(self.linear1(h1)))
        h2 = torch.cat((h2,y),1)  #torch.Size([72, 1037])

        h3 = self.linear2(h2)
        h3_sigmoid = torch.sigmoid(h3)


        return h3_sigmoid, h3, fm


class MultitrackGenerator(nn.Module):
    def __init__(self, pitch_range, num_tracks=4):
        super(MultitrackGenerator, self).__init__()
        self.gf_dim = 64
        self.y_dim = 13
        self.num_tracks = num_tracks  
        self.n_channel = 256

        self.linear1 = nn.Linear(100 + self.y_dim, 1024)  # no embedding for y
        self.linear2 = nn.Linear(1037, self.gf_dim * 2 * 2 * 1)

        self.h1 = nn.ConvTranspose2d(in_channels=157, out_channels=pitch_range * num_tracks, kernel_size=(2,1), stride=(2,2))
        self.h2 = nn.ConvTranspose2d(in_channels=157, out_channels=pitch_range * num_tracks, kernel_size=(2,1), stride=(2,2))
        self.h3 = nn.ConvTranspose2d(in_channels=157, out_channels=pitch_range * num_tracks, kernel_size=(2,1), stride=(2,2))
        self.h4 = nn.ConvTranspose2d(in_channels=157, out_channels=num_tracks, kernel_size=(1,pitch_range), stride=(1,2))

    def forward(self, z, prev_x, y, batch_size, pitch_range):
        yb = y.view(batch_size, self.y_dim, 1, 1)
        z = torch.cat((z, y), 1)  

        h0 = F.relu(self.linear1(z))
        h0 = torch.cat((h0, y), 1)

        h1 = F.relu(self.linear2(h0))
        h1 = h1.view(batch_size, self.gf_dim * 2, 2, 1)

        h2 = F.relu(self.h1(h1))
        h3 = F.relu(self.h2(h2))
        h4 = F.relu(self.h3(h3))

        g_x = torch.sigmoid(self.h4(h4))  

        return g_x  #(batch, num_tracks, time, pitch)

class MultitrackDiscriminator(nn.Module):
    def __init__(self, pitch_range, num_tracks=4):
        super(MultitrackDiscriminator, self).__init__()
        self.df_dim = 64
        self.dfc_dim = 1024
        self.num_tracks = num_tracks  

        self.h0 = nn.Conv2d(num_tracks, 64, kernel_size=(4,4), stride=(2,2))
        self.h1 = nn.Conv2d(64, 128, kernel_size=(4,4), stride=(2,2))
        self.linear1 = nn.Linear(128 * 4 * 4, self.dfc_dim)
        self.linear2 = nn.Linear(self.dfc_dim, 1)

    def forward(self, x):
        h0 = F.leaky_relu(self.h0(x), 0.2)
        h1 = F.leaky_relu(self.h1(h0), 0.2)
        h1_flat = h1.view(h1.shape[0], -1)
        h2 = F.leaky_relu(self.linear1(h1_flat))
        h3 = torch.sigmoid(self.linear2(h2))  

        return h3
