from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F

import config as project_config


TensorLike = Union[torch.Tensor, Any]


def _resolve_model_config(
    input_dim: Optional[int],
    model_config: Optional[project_config.ModelConfig],
) -> project_config.ModelConfig:
    """Resolve and validate the immutable model configuration."""
    if model_config is None:
        model_config = project_config.MODEL_CONFIG
        if input_dim is not None and int(input_dim) != model_config.input_dim:
            model_config = replace(model_config, input_dim=int(input_dim))
    elif input_dim is not None and int(input_dim) != model_config.input_dim:
        raise ValueError(
            "input_dim ({0}) conflicts with model_config.input_dim ({1}).".format(
                input_dim, model_config.input_dim
            )
        )

    model_config.validate()
    return model_config


def _as_model_tensor(
    value: TensorLike,
    reference_parameter: torch.Tensor,
    name: str,
    expected_features: int,
) -> torch.Tensor:
    """Convert an input to the model's device/dtype and validate its shape."""
    tensor = torch.as_tensor(
        value,
        device=reference_parameter.device,
        dtype=reference_parameter.dtype,
    )

    if tensor.ndim != 2:
        raise ValueError(
            "{0} must have shape [n_samples, n_features]; received {1}.".format(
                name, tuple(tensor.shape)
            )
        )
    if tensor.shape[0] < 1:
        raise ValueError("{0} cannot be empty.".format(name))
    if tensor.shape[1] != expected_features:
        raise ValueError(
            "{0} must contain {1} features; received {2}.".format(
                name, expected_features, tensor.shape[1]
            )
        )
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(
            "{0} contains NaN or infinite values. The model does not impute "
            "or otherwise preprocess input data.".format(name)
        )

    return tensor


class DCFVAE(nn.Module):
    """
    Dilated Convolutional Fusion Variational Autoencoder.

    Encoder:
        D -> 256 -> MaxPool -> three dilated branches (64 each)
        -> concatenate 192 -> 1x1 Conv 32 -> Dropout -> Flatten 4096
        -> parallel mu and log-variance heads (64 each).

    Decoder:
        64 -> 512 -> 512 -> D.
    """

    def __init__(
        self,
        model_config: project_config.ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = model_config
        self.input_dim = int(model_config.input_dim)
        self.latent_dim = int(model_config.latent_dim)

        # Eq. (1): fully connected marker projection D -> 256 with GELU.
        self.initial_projection = nn.Linear(
            self.input_dim,
            model_config.initial_projection_dim,
        )

        # Eq. (2): add a channel dimension and reduce 256 positions to 128.
        self.max_pool = nn.MaxPool1d(
            kernel_size=project_config.MAXPOOL_KERNEL_SIZE,
            stride=project_config.MAXPOOL_STRIDE,
        )

        # Eqs. (3)-(4): three parallel dilated convolutional branches.
        self.dilated_branches = nn.ModuleList()
        self.branch_layer_norms = nn.ModuleList()

        for dilation, kernel_size in zip(
            model_config.dilation_rates,
            model_config.branch_kernel_sizes,
        ):
            # For odd kernel size 3, padding=dilation preserves length:
            # L_out = L_in + 2*d - d*(3-1) = L_in.
            padding = int(dilation * (kernel_size - 1) // 2)

            self.dilated_branches.append(
                nn.Conv1d(
                    in_channels=project_config.BRANCH_INPUT_CHANNELS,
                    out_channels=model_config.branch_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=dilation,
                    padding=padding,
                    bias=True,
                )
            )
            self.branch_layer_norms.append(
                nn.LayerNorm(model_config.branch_channels)
            )

        # Eqs. (5)-(7): concatenate 3 x 64 channels, fuse 192 -> 32,
        # apply GELU and dropout, then flatten 32 x 128 = 4096.
        self.fusion_conv = nn.Conv1d(
            in_channels=(
                len(model_config.dilation_rates) * model_config.branch_channels
            ),
            out_channels=model_config.fusion_channels,
            kernel_size=project_config.FUSION_KERNEL_SIZE,
            stride=1,
            bias=True,
        )
        self.encoder_dropout = nn.Dropout(
            p=model_config.encoder_dropout_rate
        )

        flattened_dim = (
            model_config.fusion_channels * model_config.pooled_length
        )
        if flattened_dim != 4096:
            raise ValueError(
                "The configured encoder must flatten to 4096 features; got {0}.".format(
                    flattened_dim
                )
            )

        # Eq. (8): two parallel posterior parameter heads.
        self.fc_mu = nn.Linear(flattened_dim, model_config.latent_dim)
        self.fc_logvar = nn.Linear(flattened_dim, model_config.latent_dim)

        # Eqs. (10)-(12): three fully connected decoder layers.
        hidden_1, hidden_2 = model_config.decoder_hidden_dims
        self.decoder_fc1 = nn.Linear(model_config.latent_dim, hidden_1)
        self.decoder_fc2 = nn.Linear(hidden_1, hidden_2)
        self.decoder_fc3 = nn.Linear(hidden_2, self.input_dim)

    def _encode_features(
        self,
        x: torch.Tensor,
        return_details: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Run the deterministic convolutional feature-extraction path."""
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                "Encoder input must have shape [B, {0}].".format(self.input_dim)
            )

        # Eq. (1)
        projected = F.gelu(self.initial_projection(x))

        # Eq. (2): [B, 256] -> [B, 1, 256] -> [B, 1, 128].
        pooled = self.max_pool(projected.unsqueeze(1))

        expected_pooled_shape = (
            1,
            self.cfg.pooled_length,
        )
        if tuple(pooled.shape[1:]) != expected_pooled_shape:
            raise RuntimeError(
                "MaxPooling produced {0}; expected [B, 1, {1}].".format(
                    tuple(pooled.shape), self.cfg.pooled_length
                )
            )

        branch_outputs: List[torch.Tensor] = []

        # Eqs. (3)-(4): Conv1D -> GELU -> LayerNorm across channels.
        for conv, layer_norm in zip(
            self.dilated_branches,
            self.branch_layer_norms,
        ):
            branch = F.gelu(conv(pooled))                 # [B, 64, 128]
            branch = layer_norm(branch.transpose(1, 2))   # [B, 128, 64]
            branch = branch.transpose(1, 2).contiguous()  # [B, 64, 128]
            branch_outputs.append(branch)

        # Eq. (5): channel-wise concatenation.
        concatenated = torch.cat(branch_outputs, dim=1)  # [B, 192, 128]

        # Eq. (6): 1x1 convolution -> GELU -> Dropout(0.20).
        fused_pre_dropout = F.gelu(self.fusion_conv(concatenated))
        fused = self.encoder_dropout(fused_pre_dropout)

        # Eq. (7): 32 x 128 = 4096.
        flattened = fused.flatten(start_dim=1)

        details = None
        if return_details:
            details = {
                "projected": projected,
                "pooled": pooled,
                "branch_d2": branch_outputs[0],
                "branch_d4": branch_outputs[1],
                "branch_d6": branch_outputs[2],
                "concatenated": concatenated,
                "fused_pre_dropout": fused_pre_dropout,
                "fused": fused,
                "flattened": flattened,
            }

        return flattened, details

    def encode(
        self,
        x: torch.Tensor,
        return_details: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[Dict[str, torch.Tensor]],
    ]:
        """Return posterior mean mu and log-variance."""
        flattened, details = self._encode_features(
            x,
            return_details=return_details,
        )
        mu = self.fc_mu(flattened)
        logvar = self.fc_logvar(flattened)
        return mu, logvar, details

    def encode_mu(
        self,
        x: torch.Tensor,
        return_details: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]],
    ]:
        """Return deterministic posterior means without computing log-variance."""
        flattened, details = self._encode_features(
            x,
            return_details=return_details,
        )
        mu = self.fc_mu(flattened)

        if return_details:
            return mu, details
        return mu

    @staticmethod
    def reparameterize(
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. (9): Z = mu + epsilon * exp(0.5 * log-variance)."""
        standard_deviation = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(standard_deviation)
        return mu + epsilon * standard_deviation

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Eqs. (10)-(12): reconstruct X from Z.

        The final reconstruction layer is linear, as written in Eq. (12).
        No sigmoid is applied here.
        """
        hidden_1 = F.gelu(self.decoder_fc1(z))
        hidden_2 = F.gelu(self.decoder_fc2(hidden_1))
        reconstruction = self.decoder_fc3(hidden_2)
        return reconstruction


class AdaptiveFeatureGraph(nn.Module):
    """
    Dynamic adaptive graph construction over the 64 latent dimensions.

    Input:
        Z with shape [n_individuals, latent_dim].

    Output:
        A_adp with shape [latent_dim, latent_dim].

    Each graph node is a latent dimension. Its activation profile is the
    corresponding column of Z across the individuals in the current batch
    (training) or the relevant training reference partition (evaluation).
    """

    def __init__(
        self,
        model_config: project_config.ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = model_config

    def forward(
        self,
        z: torch.Tensor,
        return_details: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        if z.ndim != 2 or z.shape[1] != self.cfg.latent_dim:
            raise ValueError(
                "Graph input Z must have shape [N, {0}].".format(
                    self.cfg.latent_dim
                )
            )
        if z.shape[0] < 1:
            raise ValueError("Graph input Z must contain at least one individual.")

        # Eq. (13): normalize each latent-dimension activation profile
        # across individuals. This is column-wise L2 normalization.
        column_norms = torch.linalg.vector_norm(
            z,
            ord=2,
            dim=0,
            keepdim=True,
        )
        z_bar = z / column_norms.clamp_min(self.cfg.graph_norm_epsilon)

        # Eq. (14): pairwise cosine similarity between latent dimensions.
        similarity = z_bar.transpose(0, 1) @ z_bar

        # Eq. (15): ELU transformation and diagonal masking.
        diagonal_mask = torch.eye(
            self.cfg.latent_dim,
            dtype=torch.bool,
            device=z.device,
        )
        masked_scores = F.elu(similarity).masked_fill(
            diagonal_mask,
            float("-inf"),
        )

        # Eq. (16): row-wise softmax.
        probabilities = torch.softmax(masked_scores, dim=1)

        # Eq. (17): retain the K=8 largest off-diagonal weights per row.
        topk_values, topk_indices = torch.topk(
            probabilities,
            k=self.cfg.graph_topk,
            dim=1,
            largest=True,
            sorted=True,
        )
        topk_adjacency = torch.zeros_like(probabilities).scatter(
            dim=1,
            index=topk_indices,
            src=topk_values,
        )

        # Eq. (18): union-based max symmetrization plus unit self-loops.
        symmetric_adjacency = torch.maximum(
            topk_adjacency,
            topk_adjacency.transpose(0, 1),
        )
        identity = torch.eye(
            self.cfg.latent_dim,
            dtype=z.dtype,
            device=z.device,
        )
        adjacency = symmetric_adjacency
        if project_config.GRAPH_ADD_UNIT_SELF_LOOPS:
            adjacency = (
                adjacency
                + self.cfg.graph_self_loop_weight * identity
            )

        if return_details:
            details = {
                "normalized_latent_profiles": z_bar,
                "cosine_similarity": similarity,
                "masked_elu_scores": masked_scores,
                "row_softmax": probabilities,
                "topk_adjacency": topk_adjacency,
                "symmetric_adjacency": symmetric_adjacency,
                "adjacency": adjacency,
            }
            return adjacency, details

        return adjacency


class ChebyshevGraphConvolution(nn.Module):
    """
    Second-order Chebyshev spectral graph filter (R=2).

    Implements Eqs. (19)-(24), including trainable theta_0, theta_1, theta_2,
    trainable W_g and b_g, and dropout after the linear projection.
    """

    def __init__(
        self,
        model_config: project_config.ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = model_config

        # The config explicitly specifies three terms: T0, T1 and T2.
        if self.cfg.chebyshev_num_terms != 3:
            raise ValueError("DAGSC requires exactly T0, T1 and T2.")

        if project_config.CHEBYSHEV_COEFFICIENT_INITIALIZATION != "ones":
            raise ValueError(
                "Unsupported Chebyshev coefficient initialization: {0}".format(
                    project_config.CHEBYSHEV_COEFFICIENT_INITIALIZATION
                )
            )
        self.theta = nn.Parameter(
            torch.ones(self.cfg.chebyshev_num_terms)
        )

        if not self.cfg.graph_filter_has_linear_projection:
            raise ValueError(
                "The manuscript requires the trainable W_g and b_g projection."
            )

        # Eq. (24): W_g and b_g, both trainable.
        self.graph_projection = nn.Linear(
            self.cfg.latent_dim,
            self.cfg.latent_dim,
            bias=True,
        )
        self.dropout = nn.Dropout(
            p=self.cfg.graph_filter_dropout_rate
        )

    def scaled_laplacian(
        self,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Construct L_hat = (2/lambda_max) * L_tilde - I."""
        expected_shape = (
            self.cfg.latent_dim,
            self.cfg.latent_dim,
        )
        if tuple(adjacency.shape) != expected_shape:
            raise ValueError(
                "Adjacency must have shape {0}; received {1}.".format(
                    expected_shape, tuple(adjacency.shape)
                )
            )

        # Eq. (19): weighted node degrees, including self-loops.
        degree = adjacency.sum(dim=1).clamp_min(
            self.cfg.graph_norm_epsilon
        )
        inverse_sqrt_degree = degree.rsqrt()

        # Eq. (21): symmetric normalized graph Laplacian.
        normalized_adjacency = (
            inverse_sqrt_degree.unsqueeze(1)
            * adjacency
            * inverse_sqrt_degree.unsqueeze(0)
        )
        identity = torch.eye(
            self.cfg.latent_dim,
            dtype=adjacency.dtype,
            device=adjacency.device,
        )
        normalized_laplacian = identity - normalized_adjacency

        # Scaled Laplacian:
        # L_hat = (2 / lambda_max_approx) * L_tilde - I.
        # With lambda_max_approx=2, this simplifies to L_tilde - I.
        scaled_laplacian = (
            (2.0 / self.cfg.chebyshev_lambda_max_approx)
            * normalized_laplacian
            - identity
        )
        return scaled_laplacian

    def forward(
        self,
        z: torch.Tensor,
        adjacency: torch.Tensor,
        return_details: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        if z.ndim != 2 or z.shape[1] != self.cfg.latent_dim:
            raise ValueError(
                "Chebyshev input Z must have shape [B, {0}].".format(
                    self.cfg.latent_dim
                )
            )
        if adjacency.device != z.device:
            raise ValueError("Z and adjacency must be on the same device.")

        adjacency = adjacency.to(dtype=z.dtype)
        scaled_laplacian = self.scaled_laplacian(adjacency)

        # Eqs. (22)-(23): Chebyshev terms through degree R=2.
        # The manuscript writes the feature propagation as right multiplication
        # by L_hat: Z T_1 = Z L_hat and Z T_2 = 2 Z T_1 L_hat - Z.
        t0 = z
        t1 = z @ scaled_laplacian
        t2 = 2.0 * (t1 @ scaled_laplacian) - t0

        # Eq. (24): sum theta_l * ZT_l, then W_g + b_g, then dropout.
        polynomial_features = (
            self.theta[0] * t0
            + self.theta[1] * t1
            + self.theta[2] * t2
        )
        projected = self.graph_projection(polynomial_features)
        h_graph = self.dropout(projected)

        if return_details:
            return h_graph, {
                "scaled_laplacian": scaled_laplacian,
                "T0": t0,
                "T1": t1,
                "T2": t2,
                "polynomial_features": polynomial_features,
                "projected_before_dropout": projected,
                "H_graph": h_graph,
            }

        return h_graph


class RegressionFusion(nn.Module):
    """
    Regression module from Eqs. (25)-(27).

    Concatenate H_graph and the original latent representation Z:
        [B, 64] + [B, 64] -> [B, 128]
    Then:
        Linear(128, 128) -> GELU -> Dropout(0.20) -> Linear(128, 1).

    No global mean pooling is used.
    """

    def __init__(
        self,
        model_config: project_config.ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = model_config

        self.fusion = nn.Linear(
            self.cfg.regression_input_dim,
            self.cfg.regression_fusion_dim,
            bias=True,
        )
        self.dropout = nn.Dropout(
            p=self.cfg.regression_dropout_rate
        )
        self.output = nn.Linear(
            self.cfg.regression_fusion_dim,
            1,
            bias=True,
        )

    def forward(
        self,
        h_graph: torch.Tensor,
        z: torch.Tensor,
        return_details: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        if h_graph.shape != z.shape:
            raise ValueError(
                "H_graph and Z must have identical shapes; got {0} and {1}.".format(
                    tuple(h_graph.shape), tuple(z.shape)
                )
            )

        # Eq. (25): concatenate along the feature dimension.
        h_combined = torch.cat((h_graph, z), dim=1)

        if h_combined.shape[1] != self.cfg.regression_input_dim:
            raise RuntimeError(
                "Regression concatenation produced {0} features; expected {1}.".format(
                    h_combined.shape[1], self.cfg.regression_input_dim
                )
            )

        # Eq. (26): fully connected projection -> GELU -> dropout.
        h_reg_pre_dropout = F.gelu(self.fusion(h_combined))
        h_reg = self.dropout(h_reg_pre_dropout)

        # Eq. (27): final linear phenotype prediction.
        prediction = self.output(h_reg)

        details = {
            "H_combined": h_combined,
            "H_reg_pre_dropout": h_reg_pre_dropout,
            "H_reg": h_reg,
            "prediction": prediction,
        }

        if return_details:
            return prediction, details

        return prediction


class DVAGraphGP(nn.Module):
    """
    Complete DVAGraph-GP model.

    model.train():
        sampled Z -> dynamic mini-batch graph -> Chebyshev filter
        -> concatenate [H_graph, Z] -> regression;
        decoder reconstruction and KL terms are calculated.

    model.eval():
        deterministic mu -> fixed graph built from training-partition mu
        -> Chebyshev filter -> concatenate [H_graph, mu] -> regression;
        decoder and training-only auxiliary losses are skipped.
    """

    def __init__(
        self,
        input_dim: Optional[int] = None,
        model_config: Optional[project_config.ModelConfig] = None,
    ) -> None:
        super().__init__()

        project_config.validate_config()
        self.cfg = _resolve_model_config(input_dim, model_config)

        if project_config.GRAPH_MODE != "sparse_dynamic":
            raise ValueError(
                "The primary DVAGraph-GP model requires sparse_dynamic graph mode."
            )
        if project_config.USE_GRAPH_EMA:
            raise ValueError(
                "Graph EMA must be disabled for the manuscript-aligned primary model."
            )
        if not project_config.GRAPH_RECOMPUTE_EACH_TRAINING_MINIBATCH:
            raise ValueError(
                "The adaptive graph must be recomputed for each training mini-batch."
            )
        if project_config.GRAPH_TRAINING_LATENT_SOURCE != (
            "sampled_reparameterized_Z_current_minibatch"
        ):
            raise ValueError(
                "The training graph must be constructed from sampled Z."
            )
        if project_config.GRAPH_INFERENCE_LATENT_SOURCE != "posterior_mean_mu":
            raise ValueError(
                "Deterministic evaluation must use posterior mean mu."
            )

        self.vae = DCFVAE(self.cfg)
        self.graph_learner = AdaptiveFeatureGraph(self.cfg)
        self.graph_convolution = ChebyshevGraphConvolution(self.cfg)
        self.regression = RegressionFusion(self.cfg)

        # This buffer stores only the graph frozen from the relevant training
        # partition for deterministic validation or outer-test inference.
        # There is deliberately no graph EMA state or EMA update method.
        self.register_buffer(
            "frozen_adjacency",
            torch.empty(0, 0),
            persistent=True,
        )

    @property
    def has_frozen_graph(self) -> bool:
        return tuple(self.frozen_adjacency.shape) == (
            self.cfg.latent_dim,
            self.cfg.latent_dim,
        )

    def clear_frozen_graph(self) -> None:
        """Remove a previously frozen graph before a new training/evaluation cycle."""
        parameter = next(self.parameters())
        self.frozen_adjacency = torch.empty(
            0,
            0,
            device=parameter.device,
            dtype=parameter.dtype,
        )

    @torch.no_grad()
    def freeze_graph_from_training_data(
        self,
        x_train: TensorLike,
        batch_size: int = 256,
    ) -> torch.Tensor:
        """
        Construct and freeze A_adp from deterministic mu of training data only.

        Use this method:
        - after inner-training when preparing inner-validation; or
        - after outer-training refit when preparing outer-test prediction.

        Never pass validation or outer-test observations to this method.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        parameter = next(self.parameters())
        x_tensor = _as_model_tensor(
            x_train,
            parameter,
            "training-reference genotype matrix",
            self.cfg.input_dim,
        )

        was_training = self.training
        self.eval()

        try:
            mu_batches: List[torch.Tensor] = []

            for start in range(0, x_tensor.shape[0], batch_size):
                x_batch = x_tensor[start:start + batch_size]
                mu_batch = self.vae.encode_mu(x_batch)
                mu_batches.append(mu_batch.detach())

            # The graph is built from deterministic posterior means of the
            # complete relevant training partition, not from validation/test.
            mu_train = torch.cat(mu_batches, dim=0)
            adjacency = self.graph_learner(mu_train)

            self.frozen_adjacency = adjacency.detach().clone()

        finally:
            self.train(was_training)

        return self.frozen_adjacency

    def forward(
        self,
        x: torch.Tensor,
        return_details: bool = False,
    ) -> Dict[str, Any]:
        """Run the stochastic training path or deterministic inference path."""
        parameter = next(self.parameters())
        x = _as_model_tensor(
            x,
            parameter,
            "genotype input",
            self.cfg.input_dim,
        )

        encoder_details = None
        graph_details = None
        chebyshev_details = None
        regression_details = None

        if self.training:
            # TRAINING:
            # Encode x -> mu, logvar; sample Z via reparameterization.
            mu, logvar, encoder_details = self.vae.encode(
                x,
                return_details=return_details,
            )
            z = self.vae.reparameterize(mu, logvar)

            # Decoder uses the same sampled Z for reconstruction.
            reconstruction = self.vae.decode(z)
            reconstruction_loss = F.mse_loss(
                reconstruction,
                x,
                reduction="mean",
            )
            kl_loss = -0.5 * torch.mean(
                1.0 + logvar - mu.pow(2) - torch.exp(logvar)
            )

            # Critical methodological point:
            # DAGSC receives sampled Z from the current training mini-batch.
            graph_source = "sampled_reparameterized_Z_current_training_minibatch"

            if return_details:
                adjacency, graph_details = self.graph_learner(
                    z,
                    return_details=True,
                )
            else:
                adjacency = self.graph_learner(z)

        else:
            # DETERMINISTIC VALIDATION/TEST:
            # Use posterior means. No random latent sample, decoder or KL.
            if not self.has_frozen_graph:
                raise RuntimeError(
                    "Evaluation requires a frozen graph constructed from the "
                    "relevant training partition. Call "
                    "freeze_graph_from_training_data(x_train) before evaluation."
                )

            if return_details:
                mu, encoder_details = self.vae.encode_mu(
                    x,
                    return_details=True,
                )
            else:
                mu = self.vae.encode_mu(x)

            z = mu
            logvar = None
            reconstruction = None
            reconstruction_loss = None
            kl_loss = None
            adjacency = self.frozen_adjacency
            graph_source = "frozen_graph_from_training_partition_posterior_means"

        # The graph filter receives the same representation used to construct
        # the graph: sampled Z during training and deterministic mu at evaluation.
        if return_details:
            h_graph, chebyshev_details = self.graph_convolution(
                z,
                adjacency,
                return_details=True,
            )
        else:
            h_graph = self.graph_convolution(z, adjacency)

        # Keep the two regression representations available in the returned
        # output regardless of whether detailed intermediate diagnostics were
        # requested.
        prediction, regression_details = self.regression(
            h_graph,
            z,
            return_details=True,
        )

        output: Dict[str, Any] = {
            "prediction": prediction,
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "reconstruction": reconstruction,
            "reconstruction_loss": reconstruction_loss,
            "kl_loss": kl_loss,
            "adjacency": adjacency,
            "h_graph": h_graph,
            "h_combined": regression_details["H_combined"],
            "h_reg": regression_details["H_reg"],
            "graph_input": z,
            "graph_source": graph_source,
        }

        if return_details:
            output["encoder_details"] = encoder_details
            output["graph_details"] = graph_details
            output["chebyshev_details"] = chebyshev_details
            output["regression_details"] = regression_details

        return output


def dvagraph_loss(
    output: Dict[str, Any],
    y: torch.Tensor,
    model_config: Optional[project_config.ModelConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Composite training objective, Eqs. (28)-(31):

        L_total = lambda_pred * L_pred
                + lambda_recon * L_recon
                + lambda_kl * L_KL.

    y must contain the source-prepared phenotype values as supplied. This
    function does not standardize or transform the phenotype target.
    """
    cfg = (
        project_config.MODEL_CONFIG
        if model_config is None
        else model_config
    )
    cfg.validate()

    prediction = output.get("prediction")
    reconstruction_loss = output.get("reconstruction_loss")
    kl_loss = output.get("kl_loss")

    if prediction is None:
        raise ValueError("Model output does not contain phenotype predictions.")
    if reconstruction_loss is None or kl_loss is None:
        raise ValueError(
            "The composite training loss requires training-mode output, "
            "including reconstruction and KL losses."
        )

    if y.ndim == 1:
        y = y.unsqueeze(1)

    if tuple(y.shape) != tuple(prediction.shape):
        raise ValueError(
            "Phenotype target shape {0} does not match prediction shape {1}.".format(
                tuple(y.shape), tuple(prediction.shape)
            )
        )

    y = y.to(
        device=prediction.device,
        dtype=prediction.dtype,
    )

    prediction_loss = F.mse_loss(
        prediction,
        y,
        reduction="mean",
    )

    total_loss = (
        cfg.lambda_pred * prediction_loss
        + cfg.lambda_recon * reconstruction_loss
        + cfg.lambda_kl * kl_loss
    )

    components = {
        "prediction_loss": prediction_loss,
        "reconstruction_loss": reconstruction_loss,
        "kl_loss": kl_loss,
        "weighted_prediction_loss": cfg.lambda_pred * prediction_loss,
        "weighted_reconstruction_loss": cfg.lambda_recon * reconstruction_loss,
        "weighted_kl_loss": cfg.lambda_kl * kl_loss,
        "total_loss": total_loss,
    }

    return total_loss, components


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the exact number of trainable parameters in the instantiated model."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


__all__ = [
    "DCFVAE",
    "AdaptiveFeatureGraph",
    "ChebyshevGraphConvolution",
    "RegressionFusion",
    "DVAGraphGP",
    "dvagraph_loss",
    "count_trainable_parameters",
]
