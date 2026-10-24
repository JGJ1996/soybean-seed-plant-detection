# crowd_datasets/__init__.py
def build_dataset(args):
    if args.dataset_file == "SHHA":
        from crowd_datasets.SHHA.loading_data import loading_data
        # args를 넘겨서 mode/resize/return_vis를 결정
        return lambda data_root: loading_data(data_root, args=args)
    return None
