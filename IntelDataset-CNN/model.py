import torch
import torch.nn as nn
## ------ CCN Model ------
class CNN(nn.Module):
    def __init__(self,num_classes):
        super().__init__() ## Running the init of nn.Module to prepare the sweet feature inside
        ## Features Exctractor
        self.features = nn.Sequential(
            # BLOCK
            # 3 is the input channels YAAA musab "RGB", and out is 32 Feature Maps
            nn.Conv2d(3,32,kernel_size=3,padding=1),
            nn.BatchNorm2d(32), ## added after the model stuck on less than 70% 
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # BLOCK
            # 32 the inputs "the prvious feature maps" and out is new 64 Feature Maps
            nn.Conv2d(32,64,kernel_size=3,padding=1),
            nn.BatchNorm2d(64), ## added after the model stuck on less than 70% 
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # BLOCK
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), ## added after the model stuck on less than 70% 
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # Adding this to remove the need to calculate , and make it ready for any data shpaes training
             nn.AdaptiveAvgPool2d((1, 1)), 
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            # because maxpooling 150X150 is 150-> 75->37.5"becomes 37 only" ->18.5 "becomse 18 only" ,
            # using AdaptiveAvgPool to make it dynamic
            # nn.Linear(128*18*18,128),
            # After  nn.AdaptiveAvgPool2d((1, 1)), no need for the above line , now it becommes :
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Dropout(0.2), # 0.5 might be too much
            # nn.Dropout(0.5),
            nn.Linear(128,num_classes)
        )

    def forward(self,x):
        x = self.features(x)
        x = self.classifier(x)
        return x
        