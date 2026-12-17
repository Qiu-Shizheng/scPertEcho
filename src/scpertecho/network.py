"""scPertEcho response prediction from aligned, encoded inputs.

See docs/network.md for feature definitions and the inference contract.
The scoring package works independently of this optional PyTorch module.
"""

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class SourceBank:
    """Aligned source tensors. Rows refer to source measurements, not individual cells."""

    gsem: Tensor
    gene_prior: Tensor
    context_ids: Tensor
    labels: Tensor
    effects: Tensor
    mean: Tensor
    sd: Tensor
    basal: Tensor
    scales: Tensor
    de_available: Tensor
    rec_code: Tensor
    rec_rms: Tensor
    out_basis: Tensor


class FunctionalPrior(nn.Module):
    def __init__(self, n_genes):
        super().__init__()
        self.text = nn.Sequential(
            nn.Linear(128, 192), nn.GELU(), nn.Linear(192, 128), nn.LayerNorm(128)
        )
        self.fitness = nn.Sequential(
            nn.Linear(68, 96), nn.GELU(), nn.Linear(96, 64), nn.LayerNorm(64)
        )
        self.interaction = nn.Sequential(
            nn.Linear(64, 96), nn.GELU(), nn.Linear(96, 64), nn.LayerNorm(64)
        )
        self.cell = nn.Sequential(nn.Linear(514, 160), nn.GELU(), nn.LayerNorm(160))
        self.route = nn.Sequential(
            nn.Linear(160 + 3 + 4, 128), nn.GELU(), nn.Linear(128, 256)
        )
        self.projection = nn.Sequential(
            nn.Linear(256 + 160 + 7, 256),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(256, 192),
        )
        self.id_code = nn.Embedding(n_genes, 48)
        nn.init.normal_(self.id_code.weight, std=0.02)
        self.gene = nn.Sequential(
            nn.Linear(128 + 134 + 48 + 2, 256),
            nn.GELU(),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
        )
        self.cell_axis = nn.Linear(160, 192)
        self.temperature = nn.Parameter(torch.tensor([-1.8, -0.7]))

    def forward(self, bank, genes, q):
        annotations = q["prior"]
        basal = q["basal"]
        cell = self.cell(q["context"][-1]).expand(len(basal), -1)
        text = self.text(q["target"])
        fitness = self.fitness(annotations[:, :68]) * annotations[:, 68:69]
        interaction = self.interaction(annotations[:, 69:133]) * annotations[:, 133:]
        summaries = annotations[:, 64:68]
        if self.training:
            mask = torch.rand((3, len(text), 1), device=text.device) > 0.15
            text, fitness, interaction = (
                text * mask[0],
                fitness * mask[1],
                interaction * mask[2],
            )
            summaries = summaries * mask[1]
        priors = torch.cat((text, fitness, interaction), dim=1)
        condition = torch.cat((cell, basal, summaries), dim=1)
        features = priors * (1 + 0.5 * torch.tanh(self.route(condition)))
        t = self.projection(torch.cat((features, condition), dim=1))
        feat = torch.cat(
            (
                bank.gsem[genes],
                bank.gene_prior[genes],
                self.id_code(genes),
                q["control_features"][genes],
            ),
            dim=1,
        )
        g = self.gene(feat) * (1 + 0.4 * torch.tanh(self.cell_axis(cell[:1])))
        tr, td = t.chunk(2, dim=1)
        gr, gd = g.chunk(2, dim=1)
        z = (tr @ gr.T) * self.temperature[0].exp() / 10
        de = (
            q["prior_logit"][genes][None] + (td @ gd.T) * self.temperature[1].exp() / 10
        )
        return z, de, tr, gr


class Recovery(nn.Module):
    """Learn which local and coordinated source responses persist between captures."""

    def __init__(self):
        super().__init__()
        self.dictionary = nn.Sequential(
            nn.Linear(262, 128), nn.GELU(), nn.Linear(128, 96), nn.LayerNorm(96)
        )
        self.decoder = nn.Linear(96, 96, bias=False)
        self.shrink = nn.Parameter(torch.tensor([-1.5, 0.1, 0.1, 0.05, 0.0]))
        self.scale = nn.Parameter(torch.tensor(-1.0))

    def forward(self, bank, g, x, mask, base):
        A = self.dictionary(torch.cat((bank.gsem[g], bank.gene_prior[g]), dim=1))
        B = self.decoder(A)
        m = mask.float()
        n = m.sum(-1, keepdim=True).clamp_min(1.0)
        norm = ((m * x.square()).sum(-1, keepdim=True) / n).sqrt()
        a, b, c, d, e = self.shrink.unbind()
        gate = torch.sigmoid(a + b * x.abs() + c * base + d * norm + e * base * x.abs())
        code = (x * m) @ A
        shared = (code @ B.T) * (self.scale.exp() / n)
        return (x * gate + shared) * m


class ScPertEcho(nn.Module):
    """Source pooling, a cell-state residual, and a prior for unavailable readouts."""

    def __init__(self, n_genes):
        super().__init__()
        self.recovery = Recovery()
        self.prior = FunctionalPrior(n_genes)
        self.ctx = nn.Sequential(nn.Linear(514, 96), nn.GELU(), nn.LayerNorm(96))
        self.source = nn.Sequential(
            nn.Linear(96 + 6 + 3, 96), nn.GELU(), nn.Linear(96, 32)
        )
        self.dest = nn.Sequential(
            nn.Linear(96 + 96 + 3, 96), nn.GELU(), nn.Linear(96, 32)
        )
        self.bypass = nn.Parameter(torch.tensor([-0.15, -0.82, -1.6]))
        self.delta_code = nn.Sequential(nn.Linear(96, 96, bias=False), nn.LayerNorm(96))
        self.target_state = nn.Sequential(
            nn.Linear(96 + 6, 96), nn.SiLU(), nn.Linear(96, 96)
        )
        self.change_gene = nn.Linear(96, 96, bias=False)
        self.change_power = nn.Parameter(torch.tensor(-1.9))
        self.response_gate = nn.Sequential(
            nn.Linear(15, 32), nn.SiLU(), nn.Linear(32, 3)
        )
        self.target_gate = nn.Sequential(
            nn.Linear(96 + 32 + 10, 64), nn.SiLU(), nn.Linear(64, 3)
        )
        self.gain = nn.Parameter(torch.tensor([0.28, 0.36, -0.9]))
        # The source dictionary and RMS are computed once and have no dependence on output slicing.

    @torch.no_grad()
    def encode_sources(
        self,
        gsem,
        gene_prior,
        context_ids,
        effects,
        labels,
        mean,
        sd,
        basal,
        scales,
        de_available,
        columns,
    ):
        """Prepare summaries before subsetting the output axis. Call after loading weights."""
        if (
            gsem.ndim != 2
            or gsem.shape[1] != 128
            or gene_prior.shape != (len(gsem), 134)
        ):
            raise ValueError(
                "Expected one row per gene and 128 and 134 input features."
            )
        if effects.shape != labels.shape or effects.shape != (
            len(context_ids),
            len(gsem),
        ):
            raise ValueError("Source rows and gene columns must align.")
        if (
            mean.shape != sd.shape
            or mean.shape != basal.shape
            or mean.shape[1] != len(gsem)
        ):
            raise ValueError("Source statistics must align with gene and context axes.")
        if (
            scales.shape != (len(context_ids), 6)
            or len(de_available) != len(mean)
            or len(columns) != len(mean)
        ):
            raise ValueError(
                "Check context flags, source covariates and measured columns."
            )
        if (
            context_ids.ndim != 1
            or context_ids.dtype != torch.long
            or (context_ids < 0).any()
            or (context_ids >= len(mean)).any()
        ):
            raise ValueError("Invalid source context index.")
        if (
            not torch.isfinite(effects).all()
            or not torch.isfinite(sd).all()
            or (sd <= 0).any()
        ):
            raise ValueError(
                "Store missing effects as zero with negative labels. Scales must be finite and positive."
            )
        embedding = self.recovery.dictionary(torch.cat((gsem, gene_prior), 1))
        code = effects.new_zeros((len(context_ids), 96))
        rms = effects.new_zeros((len(context_ids),))
        for c, idx in enumerate(columns):
            ids = (context_ids == c).nonzero(as_tuple=True)[0]
            valid_columns = torch.as_tensor(
                idx, device=effects.device, dtype=torch.long
            )
            if (
                valid_columns.ndim != 1
                or valid_columns.unique().numel() != valid_columns.numel()
                or (valid_columns < 0).any()
                or (valid_columns >= len(gsem)).any()
            ):
                raise ValueError(
                    "Expected distinct indices of the genes measured in this source."
                )
            table = embedding[valid_columns]
            for rows in ids.split(112):
                index = (rows[:, None], valid_columns)
                mask = labels[index] >= 0
                n = mask.sum(1).clamp_min(1)
                z = (
                    (effects[index] - mean[c, valid_columns]) / sd[c, valid_columns]
                ).clamp(-8, 8) * mask
                rms[rows] = (z.square().sum(1) / n).sqrt()
                code[rows] = (z @ table) / n[:, None]
        return SourceBank(
            gsem,
            gene_prior,
            context_ids,
            labels,
            effects,
            mean,
            sd,
            basal,
            scales,
            de_available,
            code,
            rms,
            self.recovery.decoder(embedding),
        )

    @torch.inference_mode()
    def predict(
        self,
        bank: SourceBank,
        genes: Tensor,
        query: Mapping[str, Tensor],
        *,
        retrieve: bool = True,
    ) -> Tensor:
        """Return mean changes on the query expression scale, targets by genes."""
        if self.training:
            raise RuntimeError("Call eval() before prediction.")
        if (
            genes.dtype != torch.long
            or genes.ndim != 1
            or genes.numel() == 0
            or genes.unique().numel() != len(genes)
            or (genes < 0).any()
            or (genes >= len(bank.gsem)).any()
        ):
            raise ValueError(
                "Provide a vector of distinct, valid downstream gene indices."
            )
        ids = query["sources"]
        if (
            ids.ndim != 2
            or not ids.numel()
            or ids.dtype != torch.long
            or (ids < -1).any()
            or (ids >= len(bank.context_ids)).any()
        ):
            raise ValueError("Use valid source row indices and -1 for padding.")
        if query["context"].shape != (len(bank.mean) + 1, 514):
            raise ValueError(
                "Append the query context after the ordered source contexts."
            )
        if (
            query["target"].shape != (len(ids), 128)
            or query["prior"].shape != (len(ids), 134)
            or query["basal"].shape != (len(ids), 3)
        ):
            raise ValueError("Target descriptors must match the number of queries.")
        if (query["prior_sd"][genes] <= 0).any():
            raise ValueError("The output scale must be positive.")
        z, _ = self.forward(bank, genes, query, disable=not retrieve)
        result = z * query["prior_sd"][genes] + query["baseline"][genes]
        if not torch.isfinite(result).all():
            raise ValueError(
                "A non-finite response was produced. Check the encoded inputs."
            )
        return result

    def recovered(self, bank, g, z, ids, basal):
        a, b, c, d, e = self.recovery.shrink.unbind()
        k = (
            a
            + b * z.abs()
            + c * basal
            + d * bank.rec_rms[ids][..., None]
            + e * basal * z.abs()
        ).sigmoid()
        proj = (bank.rec_code[ids] @ bank.out_basis[g].T) * self.recovery.scale.exp()
        return z * k + proj

    def forward(self, bank, g, q, disable=False):
        prior, de, t, gene = self.prior(bank, g, q)
        if disable:
            return prior, de
        state = self.ctx(q["context"])
        query = state[-1].expand(len(t), -1)
        src = q["sources"]
        keep = src >= 0
        if self.training:
            keep = keep & (torch.rand_like(src, dtype=torch.float32) > 0.09)
            keep = keep & (torch.rand(len(src), 1, device=src.device) > 0.15)
        ids = src.clamp_min(0)
        c = bank.context_ids[ids]
        lab = bank.labels[ids[:, :, None], g]
        m = (lab >= 0) & keep[:, :, None]
        isde = bank.de_available[c]
        flags = torch.stack((q["distance"][c], (c == 20).float(), isde.float()), -1)
        info = bank.scales[ids]
        key = self.source(torch.cat((state[c] - query[:, None, :], info, flags), -1))
        token = self.dest(torch.cat((query, t, q["basal"]), 1))
        rank = q["ranks"][c]
        attn = rank + 1.9 * torch.tanh((key * token[:, None]).sum(2) / 9)
        w = attn.masked_fill(~keep, -1.0e4).softmax(1) * keep.float()
        summary = (key * w[..., None]).sum(1)

        def weight(a):
            # Log-domain masked softmax makes a lone observed source receive exactly 1.
            return (
                a[..., None].expand_as(m).masked_fill(~m, -1.0e4).softmax(1) * m.float()
            )

        a = weight(attn)
        b = weight(rank)
        raw = bank.effects[ids[:, :, None], g]
        mu = bank.mean[c[:, :, None], g]
        sd = bank.sd[c[:, :, None], g]
        z = ((raw - mu) / sd).clamp(-8, 8)
        basal = bank.basal[c[:, :, None], g]
        rz = self.recovered(bank, g, z, ids, basal)
        direct = (z * a).sum(1)
        filt = (rz * a).sum(1)
        var = ((z.square() * a).sum(1) - direct.square()).clamp_min(0.0)
        count = m.sum(1).float()
        dp = q["control_features"][g, 0][None].expand_as(direct)
        sb = (a * basal).sum(1)
        dg = (dp - sb) * q["control_features"][g, 1][None]
        evidence = (a * (lab > 0)).sum(1)
        de_seen = (a * isde[..., None]).sum(1)
        gwps = (a * (c[:, :, None] == 20)).sum(1)
        # Relative source confidence and expression change of the perturbed gene.
        observed = w * info[:, :, 5]
        mass = observed.sum(1, keepdim=True)
        target = q["basal"][:, :1]
        origin = (observed * info[:, :, 4]).sum(1, keepdim=True) / mass.clamp_min(
            1.0e-12
        )
        origin = torch.where(mass > 0, origin, target)
        dt = (target - origin) * q["basal"][:, 1:2]
        aux = torch.cat(
            (
                q["basal"],
                origin,
                mass,
                dt,
                dt.abs(),
                (w[..., None] * info[:, :, :3]).sum(1),
            ),
            1,
        )
        tl = F.layer_norm(t, (96,))
        change = query - (w[..., None] * state[c]).sum(1)
        state_gate = self.delta_code(change) * torch.tanh(
            self.target_state(torch.cat((tl, aux[:, :6]), 1))
        )
        residual = (
            state_gate @ self.change_gene(gene).T * self.change_power.exp() / 10.0
        )
        gain, level, share = self.target_gate(torch.cat((tl, summary, aux), 1)).split(
            1, dim=1
        )
        # Repeated support for a consistent signed change carries more information.
        agreement = direct.abs() / ((a * z.abs()).sum(1) + 0.05)
        signed_de = (a * z * (lab > 0)).sum(1)
        support = (direct.sign() * signed_de).tanh()
        cues = torch.stack(
            (
                count.log1p(),
                direct.abs(),
                filt.abs(),
                var.log1p(),
                dp,
                sb,
                dg,
                dg.abs(),
                evidence,
                de_seen,
                gwps,
                torch.tanh(prior * direct),
                prior.abs(),
                agreement,
                support,
            ),
            2,
        )
        smooth, strength, power = (self.response_gate(cues) + self.bypass).unbind(-1)
        # Retain signed responses with measured differential expression in the same gate.
        conserved = torch.lerp(direct, filt, torch.sigmoid(smooth - 1.3 * support))
        # A centered anchor retains native scale without adding the source background twice.
        anchor = ((raw - mu) * b).sum(1) / q["prior_sd"][g].clamp_min(0.02)
        native = torch.sigmoid(self.gain[2] + level)
        local_gain = torch.exp(
            0.65 * torch.tanh(self.gain[0] * dg)
            + 0.65 * torch.tanh(self.gain[1] * dt + gain)
        )
        shared = torch.lerp(conserved, anchor, native)
        # One expression decoder, learned jointly. No output adjustment.
        strength = torch.sigmoid(
            strength + share + 0.8 * support + 0.5 * (agreement - 0.5)
        )
        transferred = (
            local_gain * strength * shared
            + (0.14 + 0.70 * torch.sigmoid(power)) * prior
            + residual
        )
        return torch.where(count > 0, transferred, prior), de
