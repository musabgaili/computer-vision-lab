
from torchvision.transforms import v2
import torch

MEAN= [0.4302, 0.4575, 0.4538]
STD= [0.2355, 0.2345, 0.2429]
eval_transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),

    ##### v2.Resize((150,150)) # resizing the training images , but here all the images are same size , so no resizing  ####
    v2.Resize((150,150)), ##  same reason as train transform
    # NO AUGMENTATION BECAUSE THIS IS TESTING AND WE NEED NO MODS , aug only for trainig 

    # Mean: tensor([0.4302, 0.4575, 0.4538])
    # Std : tensor([0.2355, 0.2345, 0.2429])
    v2.Normalize(
        mean=MEAN,
        std=STD,
    ),
])