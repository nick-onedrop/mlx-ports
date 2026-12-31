"""Strict model-specific weight validation."""


def check_keys(model, weights: dict) -> None:
    """**남는 키도 모자란 키도 없어야 한다.** `update`는 모르는 키를 조용히 무시한다."""
    from mlx.utils import tree_flatten

    want = {k for k, _ in tree_flatten(model.parameters())}
    have = set(weights)
    if want != have:
        raise ValueError(
            f"키가 맞지 않는다.\n  모델에만: {sorted(want - have)[:8]}\n"
            f"  파일에만: {sorted(have - want)[:8]}"
        )
    from mlx.utils import tree_flatten as flat

    for key, value in flat(model.parameters()):
        if tuple(value.shape) != tuple(weights[key].shape):
            raise ValueError(
                f"{key} 모양이 다르다: 모델 {value.shape}, 파일 {weights[key].shape}"
            )
