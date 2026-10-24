# crowd_datasets/SHHA/loading_data.py

import torchvision.transforms as T
from .SHHA import SHHA


def loading_data(data_root):
    """
    data_root/
      train/
        xxx.jpg
        xxx_point.txt
        xxx_box.txt
      test/
        xxx.jpg
        xxx_point.txt
        xxx_box.txt
    """

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    # ✅ 여기서 고정 리사이즈 크기 지정
    resize_to = 1024  # (H,W) = (1024,1024)

    train_set = SHHA(
        data_root,
        train=True,
        transform=transform,
        resize_to=resize_to,   # ✅ 추가
        patch=False,
        flip=True,
        num_patches=4,
        patch_size=512
    )
    val_set = SHHA(
        data_root,
        train=False,
        transform=transform,
        resize_to=resize_to,   # ✅ 추가
        patch=False,
        flip=False,
        num_patches=1,
        patch_size=None
    )

    return train_set, val_set
