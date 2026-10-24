import torchvision.transforms as T
from .SHHA import SHHA


def loading_data(data_root, args):
    transform = T.Compose([T.ToTensor()])
    resize_to = args.resize

    train_set = SHHA(
        data_root, True, transform, resize_to,
        flip=True,
        use_point_map=args.use_point_map,
        point_sigma=args.point_sigma
    )
    val_set = SHHA(
        data_root, False, transform, resize_to,
        flip=False,
        use_point_map=args.use_point_map,
        point_sigma=args.point_sigma
    )
    return train_set, val_set
