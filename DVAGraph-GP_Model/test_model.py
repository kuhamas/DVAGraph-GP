# -*- coding: utf-8 -*-
"""Synthetic unit tests for the DVAGraph-GP model architecture."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from models.model import (
    AdaptiveFeatureGraph,
    ChebyshevGraphConvolution,
    DVAGraphGP,
    count_trainable_parameters,
    dvagraph_loss,
)


def make_test_config(input_dim=257):
    return replace(config.MODEL_CONFIG, input_dim=input_dim)


def test_configuration():
    config.validate_config()
    config.MODEL_CONFIG.validate()
    assert config.GRAPH_TRAINING_LATENT_SOURCE == (
        "sampled_reparameterized_Z_current_minibatch"
    )
    assert config.USE_GRAPH_EMA is False
    assert config.CHEBYSHEV_DEGREE == 2
    assert config.DECODER_HIDDEN_DIMS == (512, 512)


def test_graph_construction():
    cfg = make_test_config()
    graph = AdaptiveFeatureGraph(cfg)

    z = torch.randn(32, cfg.latent_dim)
    adjacency, details = graph(z, return_details=True)

    assert adjacency.shape == (64, 64)
    assert torch.isfinite(adjacency).all()
    assert torch.allclose(adjacency, adjacency.T, atol=1e-6)
    assert torch.allclose(
        torch.diag(adjacency),
        torch.full((64,), cfg.graph_self_loop_weight),
        atol=1e-6,
    )
    # Before symmetrization, exactly K off-diagonal selections are retained
    # for every row.
    assert torch.all(
        (details["topk_adjacency"] > 0).sum(dim=1) == cfg.graph_topk
    )


def test_chebyshev_filter():
    cfg = make_test_config()
    graph = AdaptiveFeatureGraph(cfg)
    graph_filter = ChebyshevGraphConvolution(cfg)

    z = torch.randn(16, cfg.latent_dim, requires_grad=True)
    adjacency = graph(z)
    h_graph, details = graph_filter(z, adjacency, return_details=True)

    assert h_graph.shape == (16, 64)
    assert details["T0"].shape == (16, 64)
    assert details["T1"].shape == (16, 64)
    assert details["T2"].shape == (16, 64)
    assert graph_filter.theta.shape == (3,)
    assert graph_filter.graph_projection.weight.shape == (64, 64)
    assert graph_filter.graph_projection.bias.shape == (64,)


def test_training_forward_uses_sampled_z():
    cfg = make_test_config()
    model = DVAGraphGP(model_config=cfg)
    model.train()

    x = torch.randint(0, 2, (8, cfg.input_dim)).float()
    output = model(x, return_details=True)

    assert output["prediction"].shape == (8, 1)
    assert output["z"].shape == (8, 64)
    assert output["mu"].shape == (8, 64)
    assert output["logvar"].shape == (8, 64)
    assert output["reconstruction"].shape == (8, cfg.input_dim)
    assert output["adjacency"].shape == (64, 64)
    assert output["graph_source"] == (
        "sampled_reparameterized_Z_current_training_minibatch"
    )

    # During training, graph input is exactly the sampled Z tensor.
    assert output["graph_input"] is output["z"]
    # The reparameterized sample is not simply the posterior mean.
    assert not torch.equal(output["z"], output["mu"])

    # The decoder follows three FC layers: 64 -> 512 -> 512 -> D.
    assert model.vae.decoder_fc1.in_features == 64
    assert model.vae.decoder_fc1.out_features == 512
    assert model.vae.decoder_fc2.in_features == 512
    assert model.vae.decoder_fc2.out_features == 512
    assert model.vae.decoder_fc3.in_features == 512
    assert model.vae.decoder_fc3.out_features == cfg.input_dim

    # Regression concatenates H_graph and Z; no pooling operation.
    assert output["h_combined"].shape == (8, 128)
    assert output["regression_details"]["H_reg"].shape == (8, 128)
    assert model.regression.fusion.in_features == 128
    assert model.regression.fusion.out_features == 128
    assert model.regression.output.out_features == 1

    # No graph EMA is implemented.
    assert not hasattr(model, "graph_ema")
    assert not hasattr(model, "update_graph_ema")


def test_loss_and_backpropagation():
    cfg = make_test_config()
    model = DVAGraphGP(model_config=cfg)
    model.train()

    x = torch.randint(0, 2, (8, cfg.input_dim)).float()
    y = torch.randn(8, 1)

    output = model(x)
    loss, parts = dvagraph_loss(output, y, cfg)

    assert torch.isfinite(loss)
    assert set(parts.keys()) == {
        "prediction_loss",
        "reconstruction_loss",
        "kl_loss",
        "weighted_prediction_loss",
        "weighted_reconstruction_loss",
        "weighted_kl_loss",
        "total_loss",
    }

    loss.backward()

    assert model.vae.initial_projection.weight.grad is not None
    assert model.vae.fc_mu.weight.grad is not None
    assert model.vae.fc_logvar.weight.grad is not None
    assert model.graph_convolution.theta.grad is not None
    assert model.graph_convolution.graph_projection.weight.grad is not None
    assert model.regression.fusion.weight.grad is not None
    assert model.regression.output.weight.grad is not None


def test_frozen_training_graph_and_deterministic_inference():
    cfg = make_test_config()
    model = DVAGraphGP(model_config=cfg)

    x_train = torch.randint(0, 2, (24, cfg.input_dim)).float()
    x_validation = torch.randint(0, 2, (7, cfg.input_dim)).float()

    # Freeze graph from training data only.
    model.freeze_graph_from_training_data(x_train, batch_size=8)
    assert model.has_frozen_graph

    frozen_before = model.frozen_adjacency.detach().clone()

    model.eval()
    with torch.no_grad():
        output_1 = model(x_validation, return_details=True)
        output_2 = model(x_validation, return_details=True)

    assert output_1["prediction"].shape == (7, 1)
    assert output_1["z"].shape == (7, 64)
    assert output_1["mu"].shape == (7, 64)
    assert torch.equal(output_1["z"], output_1["mu"])
    assert output_1["graph_input"] is output_1["z"]
    assert output_1["graph_source"] == (
        "frozen_graph_from_training_partition_posterior_means"
    )

    # Evaluation is deterministic and the graph remains unchanged.
    assert torch.allclose(
        output_1["prediction"],
        output_2["prediction"],
        atol=0.0,
        rtol=0.0,
    )
    assert torch.equal(model.frozen_adjacency, frozen_before)
    assert output_1["reconstruction"] is None
    assert output_1["reconstruction_loss"] is None
    assert output_1["kl_loss"] is None


def test_default_wheat_model_parameter_count():
    model = DVAGraphGP()
    parameter_count = count_trainable_parameters(model)

    # This assertion records the actual architecture count for the current
    # three-layer decoder implementation; it is not forced to the manuscript's
    # reported 14.19M value.
    assert parameter_count > 14_000_000
    assert parameter_count < 15_000_000
    print("Wheat2000 trainable parameters: {0:,}".format(parameter_count))


def main():
    tests = [
        ("configuration", test_configuration),
        ("adaptive graph construction", test_graph_construction),
        ("Chebyshev graph filtering", test_chebyshev_filter),
        ("training forward uses sampled Z", test_training_forward_uses_sampled_z),
        ("composite loss and backpropagation", test_loss_and_backpropagation),
        ("frozen graph and deterministic inference", test_frozen_training_graph_and_deterministic_inference),
        ("Wheat2000 parameter count", test_default_wheat_model_parameter_count),
    ]

    for label, test in tests:
        test()
        print("PASS | {0}".format(label))

    print("Overall: PASS ({0}/{0} tests)".format(len(tests)))


if __name__ == "__main__":
    main()
