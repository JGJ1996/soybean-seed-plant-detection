# crowd_datasets/SHHA/loading_data.py
import torchvision.transforms as T
from .SHHA import SHHA


def loading_data(data_root, args=None):
    """
    data_root/
      train/
        xxx.jpg
        xxx_point.txt
        xxx_box.txt   (crop mode에서 사용)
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

    mode = "full"
    resize_to = 1024
    flip = True
    return_vis = False

    if args is not None:
        mode = str(getattr(args, "train_mode", "full")).lower().strip()
        return_vis = bool(getattr(args, "return_vis", False))

    if mode == "crop":
        resize_to = int(getattr(args, "crop_resize", 256) if args is not None else 256)
        flip = bool(getattr(args, "crop_flip", True) if args is not None else True)
    else:
        resize_to = int(getattr(args, "full_resize", 1024) if args is not None else 1024)
        flip = bool(getattr(args, "full_flip", True) if args is not None else True)

    train_set = SHHA(
        data_root,
        train=True,
        transform=transform,
        resize_to=resize_to,
        flip=flip,
        mode=mode,
        return_vis=False,   # train에서는 vis 불필요
    )

    val_set = SHHA(
        data_root,
        train=False,
        transform=transform,
        resize_to=resize_to,
        flip=False,
        mode=mode,
        return_vis=return_vis,  # test 시 True로 켜면 target에 vis_img 포함
    )

    return train_set, val_set
