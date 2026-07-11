"""Main APEX-PINN trainer.

Orchestrates:
    * Architecture instantiation (MLP / KAN / Transformer)
    * Hard-constraint enforcement
    * Residual-adaptive collocation
    * Multi-fidelity staged training
    * Adam → L-BFGS optimiser switching
    * Callback system (logging, checkpointing, early stopping)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from src.architectures import build_backbone
from src.physics.coupled_mhd import CoupledMHDSystem
from src.training.adaptive_sampling import AdaptiveCollocationSampler
from src.training.callbacks import (
    Callback,
    Checkpointer,
    ConsoleLogger,
    EarlyStopping,
    MetricsHistory,
    TensorBoardLogger,
)
from src.training.loss_functions import MultiTaskLoss
from src.training.multi_fidelity import MultiFidelityScheduler
from src.utils.config import Config
from src.utils.logger import TBWriter, get_logger, setup_logger
from src.utils.seed import get_device, set_seed


# Names of all PDE residual components
_ALL_TASK_NAMES = [
    "momentum_x",
    "momentum_y",
    "continuity",
    "energy",
    "induction_x",
    "induction_y",
    "div_B",
    "bc",
    "ic",
    "data",
]


class APEXTrainer:
    """End-to-end trainer for a single APEX-PINN experiment.

    Parameters
    ----------
    cfg : Config
        Full experiment configuration (loaded from YAML).
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.device = get_device()

        # Reproducibility
        set_seed(cfg.training.seed)

        # Output paths
        arch_name = cfg.architecture.name
        self.run_dir = Path(cfg.output.results_dir) / arch_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Logging
        self.logger = setup_logger(self.run_dir)
        self.tb_writer = TBWriter(
            self.run_dir / "tensorboard" if cfg.output.tensorboard else None
        )

        # Build model
        self.model = self._build_model()
        self.model.to(self.device)
        self.logger.info(
            f"Built {arch_name} model with "
            f"{self.model.backbone.count_parameters():,} parameters."
        )

        # Loss
        self.loss_fn = self._build_loss()

        # Collocation sampler
        self.sampler = self._build_sampler()

        # Multi-fidelity scheduler
        self.mf_scheduler = self._build_mf_scheduler()

        # Optimiser(s)
        self.optimizer: optim.Optimizer
        self.scheduler: Optional[optim.lr_scheduler._LRScheduler]
        self._build_optimizers()

        # Callbacks
        self.callbacks = self._build_callbacks()

        # Physics parameters (from config)
        phys = cfg.problem.physics
        self.phys_params = {
            "Re": float(phys.Re),
            "Ha": float(phys.Ha),
            "Ra": float(phys.Ra),
            "Pr": float(phys.Pr),
            "Rem": float(phys.Rem),
        }

    # -----------------------------------------------------------------
    # Builder helpers
    # -----------------------------------------------------------------

    def _build_model(self) -> CoupledMHDSystem:
        arch_cfg = self.cfg.architecture
        name = arch_cfg.name

        # Architecture-specific kwargs
        kwargs: Dict[str, Any] = {
            "input_dim": arch_cfg.input_dim,
            "output_dim": arch_cfg.output_dim,
        }
        if name == "mlp":
            mlp = arch_cfg.mlp
            kwargs["hidden_dims"] = mlp.hidden_dims
            kwargs["num_frequencies"] = mlp.num_frequencies
            kwargs["sigma"] = mlp.sigma
        elif name == "kan":
            kan = arch_cfg.kan
            kwargs["hidden_dims"] = kan.hidden_dims
            kwargs["grid_size"] = kan.grid_size
        elif name == "transformer":
            tr = arch_cfg.transformer
            kwargs["embed_dim"] = tr.embed_dim
            kwargs["num_heads"] = tr.num_heads
            kwargs["num_layers"] = tr.num_layers

        backbone = build_backbone(name, **kwargs)

        hc_cfg = self.cfg.hard_constraints
        domain = {
            "x": list(self.cfg.problem.domain.x),
            "y": list(self.cfg.problem.domain.y),
        }

        return CoupledMHDSystem(
            backbone=backbone,
            hard_constraints={
                "div_free_velocity": hc_cfg.div_free_velocity,
                "div_free_B": hc_cfg.div_free_B,
            },
            domain=domain,
        )

    def _build_loss(self) -> MultiTaskLoss:
        loss_cfg = self.cfg.loss
        initial = loss_cfg.initial_weights.to_dict()
        return MultiTaskLoss(
            task_names=_ALL_TASK_NAMES,
            initial_weights=initial,
            learnable=loss_cfg.learnable_weights,
        ).to(self.device)

    def _build_sampler(self) -> AdaptiveCollocationSampler:
        coll = self.cfg.collocation
        domain = {
            "x": list(self.cfg.problem.domain.x),
            "y": list(self.cfg.problem.domain.y),
        }
        t_range = (self.cfg.problem.time.t_start, self.cfg.problem.time.t_end)

        phases = None
        if coll.adaptive.enabled:
            phases = []
            for p in coll.adaptive.phases:
                phases.append({
                    "epoch": p["epoch"],
                    "n_interior": p["n_interior"],
                    "mode": p["mode"],
                })

        return AdaptiveCollocationSampler(
            domain=domain,
            t_range=t_range,
            phases=phases,
            alpha=float(coll.adaptive.alpha),
            device=self.device,
        )

    def _build_mf_scheduler(self) -> Optional[MultiFidelityScheduler]:
        mf = self.cfg.multi_fidelity
        if not mf.enabled:
            return None
        stages = [s if isinstance(s, dict) else s.to_dict() for s in mf.stages]
        return MultiFidelityScheduler(
            stages=stages,
            total_epochs=self.cfg.training.epochs,
        )

    def _build_optimizers(self) -> None:
        opt_cfg = self.cfg.training.optimizer
        params = list(self.model.parameters()) + list(self.loss_fn.parameters())

        self.optimizer = optim.Adam(
            params,
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.weight_decay,
        )

        sched_cfg = self.cfg.training.scheduler
        if sched_cfg.name == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=sched_cfg.T_max,
                eta_min=sched_cfg.eta_min,
            )
        elif sched_cfg.name == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=2000, gamma=0.5
            )
        else:
            self.scheduler = None

        # Store L-BFGS config for later switch
        self._lbfgs_config = {
            "start_epoch": opt_cfg.get("lbfgs_start_epoch", None),
            "lr": opt_cfg.get("lbfgs_lr", 1.0),
            "max_iter": opt_cfg.get("lbfgs_max_iter", 20),
        }
        self._using_lbfgs = False

    def _build_callbacks(self) -> List[Callback]:
        cbs: List[Callback] = [
            ConsoleLogger(every_n=100),
            MetricsHistory(),
        ]
        if self.cfg.output.tensorboard:
            cbs.append(TensorBoardLogger(self.tb_writer))
        if self.cfg.output.save_checkpoints:
            cbs.append(
                Checkpointer(
                    self.run_dir / "checkpoints",
                    every_n=self.cfg.output.checkpoint_every,
                )
            )
        return cbs

    # -----------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """Run the full training loop.

        Returns
        -------
        dict
            Final metrics summary.
        """
        epochs = self.cfg.training.epochs

        for cb in self.callbacks:
            cb.on_train_start()

        for epoch in range(epochs):
            logs = self._train_epoch(epoch)

            for cb in self.callbacks:
                cb.on_epoch_end(
                    epoch, logs, model=self.model, optimizer=self.optimizer
                )

            # Early stopping check
            for cb in self.callbacks:
                if isinstance(cb, EarlyStopping) and cb.should_stop:
                    break

            # Optimizer switch: Adam → L-BFGS
            lbfgs_start = self._lbfgs_config.get("start_epoch")
            if (
                lbfgs_start is not None
                and epoch == lbfgs_start
                and not self._using_lbfgs
                and self.cfg.training.optimizer.name == "adam_lbfgs"
            ):
                self._switch_to_lbfgs()

        for cb in self.callbacks:
            cb.on_train_end()

        self.tb_writer.close()

        # Save final metrics history
        for cb in self.callbacks:
            if isinstance(cb, MetricsHistory):
                cb.save(self.run_dir / "training_history.json")

        return self._final_summary()

    def _train_epoch(self, epoch: int) -> Dict[str, Any]:
        """Execute a single training epoch."""
        self.model.train()

        # Sample collocation points
        coords_interior = self.sampler.sample_interior(
            n=self.cfg.collocation.n_interior, epoch=epoch
        )
        coords_boundary = self.sampler.sample_boundary(
            n_per_side=self.cfg.collocation.n_boundary // 4
        )
        coords_initial = self.sampler.sample_initial(
            n=self.cfg.collocation.n_initial
        )

        # Append physics parameters to coordinates
        coords_interior = self._append_params(coords_interior)
        coords_boundary = self._append_params(coords_boundary)
        coords_initial = self._append_params(coords_initial)

        if self._using_lbfgs:
            return self._lbfgs_step(
                coords_interior, coords_boundary, coords_initial, epoch
            )

        # --- Adam step ---
        self.optimizer.zero_grad()
        loss_dict = self._compute_losses(
            coords_interior, coords_boundary, coords_initial, epoch
        )
        total = loss_dict["total"]
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        # Update residuals for adaptive sampling
        if self.cfg.collocation.adaptive.enabled and (epoch + 1) % 100 == 0:
            self._update_residual_weights(coords_interior)

        return self._format_logs(loss_dict, epoch)

    def _compute_losses(
        self,
        coords_int: torch.Tensor,
        coords_bc: torch.Tensor,
        coords_ic: torch.Tensor,
        epoch: int,
    ) -> Dict[str, torch.Tensor]:
        """Compute all losses: PDE + BC + IC + data."""
        # PDE residuals on interior
        pde_losses = self.model.compute_total_pde_loss(
            coords_int, **self.phys_params
        )

        # Boundary condition loss (Dirichlet: u=v=0 on walls for cavity)
        fields_bc = self.model(coords_bc)
        bc_loss = torch.mean(fields_bc["u"] ** 2 + fields_bc["v"] ** 2)

        # Initial condition loss (quiescent start: u=v=0, T=T0)
        fields_ic = self.model(coords_ic)
        ic_loss = torch.mean(
            fields_ic["u"] ** 2 + fields_ic["v"] ** 2 + fields_ic["T"] ** 2
        )

        # Aggregate
        raw_losses = {}
        for key in pde_losses:
            if key != "total":
                raw_losses[key] = pde_losses[key]
        raw_losses["bc"] = bc_loss
        raw_losses["ic"] = ic_loss

        # Data loss (multi-fidelity)
        if self.mf_scheduler is not None:
            stage = self.mf_scheduler.get_active_stage(epoch)
            if stage.data_coords is not None and stage.data_weight > 0:
                data_coords = self._append_params(
                    stage.data_coords.to(self.device)
                )
                data_preds = self.model(data_coords)
                raw_losses["data"] = self.mf_scheduler.data_loss(
                    data_preds, epoch, data_coords
                )

        # Apply learnable task weights
        weighted = self.loss_fn(raw_losses)
        return weighted

    def _lbfgs_step(
        self,
        coords_int: torch.Tensor,
        coords_bc: torch.Tensor,
        coords_ic: torch.Tensor,
        epoch: int,
    ) -> Dict[str, Any]:
        """Single L-BFGS optimisation step (closure-based)."""
        loss_dict_ref: Dict[str, torch.Tensor] = {}

        def closure():
            self.optimizer.zero_grad()
            ld = self._compute_losses(coords_int, coords_bc, coords_ic, epoch)
            loss_dict_ref.update(ld)
            ld["total"].backward()
            return ld["total"]

        self.optimizer.step(closure)
        return self._format_logs(loss_dict_ref, epoch)

    def _switch_to_lbfgs(self) -> None:
        """Replace Adam with L-BFGS."""
        self.logger.info("Switching optimiser to L-BFGS.")
        params = list(self.model.parameters()) + list(self.loss_fn.parameters())
        self.optimizer = optim.LBFGS(
            params,
            lr=self._lbfgs_config["lr"],
            max_iter=self._lbfgs_config["max_iter"],
            line_search_fn="strong_wolfe",
        )
        self.scheduler = None
        self._using_lbfgs = True

    def _append_params(self, coords: torch.Tensor) -> torch.Tensor:
        """Append physics parameters (Ha, Ra, Rem) to coordinates."""
        N = coords.shape[0]
        Ha = torch.full((N, 1), self.phys_params["Ha"], device=self.device)
        Ra = torch.full((N, 1), self.phys_params["Ra"], device=self.device)
        Rem = torch.full((N, 1), self.phys_params["Rem"], device=self.device)
        full = torch.cat([coords, Ha, Ra, Rem], dim=1)
        return full.requires_grad_(True)

    def _update_residual_weights(self, coords: torch.Tensor) -> None:
        """Evaluate residuals and pass to the sampler for RAC."""
        # We must keep gradients enabled because self.model.residuals uses torch.autograd.grad.
        was_training = self.model.training
        self.model.eval()
        
        residuals = self.model.residuals(
            coords.requires_grad_(True), **self.phys_params
        )
        total_res = sum(r.abs() for r in residuals.values())
        self.sampler.update_residuals(
            coords[:, :3].detach(), total_res.detach()  # only spatial coords
        )
        
        if was_training:
            self.model.train()

    def _format_logs(
        self, loss_dict: Dict[str, Any], epoch: int
    ) -> Dict[str, Any]:
        logs: Dict[str, Any] = {"epoch": epoch}
        for key, val in loss_dict.items():
            if isinstance(val, torch.Tensor):
                logs[key] = val.item()
            elif isinstance(val, dict):
                logs[key] = val
        logs["total_loss"] = loss_dict.get("total", torch.tensor(0.0)).item()
        if self.scheduler is not None:
            logs["lr"] = self.scheduler.get_last_lr()[0]
        else:
            logs["lr"] = self.optimizer.param_groups[0]["lr"]
        return logs

    def _final_summary(self) -> Dict[str, Any]:
        return {
            "architecture": self.cfg.architecture.name,
            "parameters": self.model.backbone.count_parameters(),
            "run_dir": str(self.run_dir),
        }
