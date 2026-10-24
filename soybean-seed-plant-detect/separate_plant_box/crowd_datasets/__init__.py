def build_dataset(args):
    """
    Returns a callable: loader(data_root) -> (train_set, val_set)
    """
    if args.dataset_file == 'SHHA':
        from crowd_datasets.SHHA.loading_data import loading_data
        return lambda data_root: loading_data(data_root, args=args)
    return None
