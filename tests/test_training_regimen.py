import numpy as np
import torch
from torch import nn

from cosmx_nsclc_ccnn.models import (
    CosmxTopoPatchResidualRank2,
    DeepSetClassifier,
    SpatialGATClassifier,
)
from cosmx_nsclc_ccnn.training import (
    _gradient_accumulation_window_size,
    _optimizer_step_due,
    _resolve_target_vector_loss_weights,
    _target_subset_metrics,
    _training_epoch_order,
    target_vector_loss,
)


def test_training_order_is_deterministic_per_epoch_and_complete():
    first = _training_epoch_order(
        32, epoch=4, shuffle_seed=41, shuffle_training=True
    )
    repeated = _training_epoch_order(
        32, epoch=4, shuffle_seed=41, shuffle_training=True
    )
    next_epoch = _training_epoch_order(
        32, epoch=5, shuffle_seed=41, shuffle_training=True
    )

    np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(np.sort(first), np.arange(32))
    assert not np.array_equal(first, next_epoch)


def test_training_order_can_be_left_sequential_for_reproduction():
    order = _training_epoch_order(
        12, epoch=7, shuffle_seed=41, shuffle_training=False
    )
    np.testing.assert_array_equal(order, np.arange(12))


def test_gradient_accumulation_steps_on_full_and_partial_windows():
    due = [
        step
        for step in range(1, 11)
        if _optimizer_step_due(step, 10, gradient_accumulation_steps=4)
    ]
    sizes = [
        _gradient_accumulation_window_size(step, 10, gradient_accumulation_steps=4)
        for step in range(1, 11)
    ]

    assert due == [4, 8, 10]
    assert sizes == [4, 4, 4, 4, 4, 4, 4, 4, 2, 2]


def test_primary_target_metrics_ignore_auxiliary_dimensions():
    true = np.asarray(
        [[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        dtype=float,
    )
    pred = true.copy()
    pred[:, 1] = 10.0
    metrics = _target_subset_metrics(
        true,
        pred,
        np.isfinite(true) & np.isfinite(pred),
        ("interface", "auxiliary", "asymmetry"),
        ("interface", "asymmetry"),
        prefix="primary_interface_vector",
    )

    assert metrics["primary_interface_vector_mae"] == 0.0
    assert metrics["primary_interface_vector_rmse"] == 0.0
    assert metrics["primary_interface_vector_r2_mean"] == 1.0


def test_target_vector_loss_can_downweight_an_auxiliary_dimension():
    output = {
        "logits": torch.zeros(1),
        "target_vector_pred": torch.tensor([2.0, 10.0, 4.0]),
    }
    batch = {"target_vector": torch.zeros(3)}

    loss = target_vector_loss(output, batch, mode="mse", weights=(1.0, 0.0, 1.0))

    torch.testing.assert_close(loss, torch.tensor(10.0))


def test_target_vector_loss_weight_mapping_follows_column_order():
    weights = _resolve_target_vector_loss_weights(
        {"loss_weights": {"interface": 1.0, "radial": 0.25, "asymmetry": 0.75}},
        ("interface", "radial", "asymmetry"),
    )
    assert weights == (1.0, 0.25, 0.75)


def test_residual_target_head_can_start_at_train_mean_zero():
    model = CosmxTopoPatchResidualRank2(
        gene_dim=8,
        n_classes=3,
        hidden_dim=12,
        target_vector_dim=3,
        target_vector_zero_init=True,
    )
    final_linear = next(
        module
        for module in reversed(model.residual_target_vector_head)
        if isinstance(module, nn.Linear)
    )
    torch.testing.assert_close(final_linear.weight, torch.zeros_like(final_linear.weight))
    torch.testing.assert_close(final_linear.bias, torch.zeros_like(final_linear.bias))


def test_residual_target_head_can_be_linear():
    model = CosmxTopoPatchResidualRank2(
        gene_dim=8,
        n_classes=3,
        hidden_dim=12,
        target_vector_dim=3,
        target_vector_head_layers=1,
    )

    linear_layers = [
        module for module in model.residual_target_vector_head if isinstance(module, nn.Linear)
    ]
    assert len(linear_layers) == 1
    assert linear_layers[0].in_features == 61
    assert linear_layers[0].out_features == 3


def test_independent_residual_target_heads_are_separate_and_zero_initialized():
    model = CosmxTopoPatchResidualRank2(
        gene_dim=8,
        n_classes=3,
        hidden_dim=12,
        target_vector_dim=3,
        target_vector_zero_init=True,
        target_vector_independent_heads=True,
    )

    assert model.residual_target_vector_head is None
    assert len(model.residual_target_vector_heads) == 3
    for head in model.residual_target_vector_heads:
        final_linear = next(
            module for module in reversed(head) if isinstance(module, nn.Linear)
        )
        torch.testing.assert_close(final_linear.weight, torch.zeros_like(final_linear.weight))
        torch.testing.assert_close(final_linear.bias, torch.zeros_like(final_linear.bias))


def test_baseline_target_heads_can_start_at_train_mean_zero():
    models = [
        DeepSetClassifier(
            gene_dim=8,
            n_classes=3,
            hidden_dim=12,
            target_vector_dim=3,
            target_vector_zero_init=True,
        ),
        SpatialGATClassifier(
            gene_dim=8,
            n_classes=3,
            hidden_dim=12,
            target_vector_dim=3,
            target_vector_zero_init=True,
        ),
    ]
    for model in models:
        torch.testing.assert_close(
            model.target_vector_head.weight,
            torch.zeros_like(model.target_vector_head.weight),
        )
        torch.testing.assert_close(
            model.target_vector_head.bias,
            torch.zeros_like(model.target_vector_head.bias),
        )
