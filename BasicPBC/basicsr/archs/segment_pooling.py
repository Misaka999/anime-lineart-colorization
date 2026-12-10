"""Mean pooling over labeled image regions using native PyTorch."""


def super_pixel_pooling(features, labels, *, reduce="mean"):
    if reduce != "mean":
        raise ValueError("Superpixel pooling supports mean reduction only.")

    num_regions = int(labels.max().item()) + 1 if labels.numel() else 0
    pooled = features.new_zeros((*features.shape[:-1], num_regions))
    indices = labels.expand_as(features)
    return pooled.scatter_reduce_(-1, indices, features, reduce="mean", include_self=False)
