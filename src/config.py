DEFAULT_RECONSTRUCT_WEIGHT = 0.3


def config(args):
    if args.reconstruct_weight is None:
        args.reconstruct_weight = DEFAULT_RECONSTRUCT_WEIGHT
