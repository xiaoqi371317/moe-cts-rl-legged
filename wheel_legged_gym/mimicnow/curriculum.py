"""Screen command/terrain cells in imagination; use only real trials as Beta evidence."""

import torch

from .dynamics import observe, tracking_error


class Curriculum:
    def __init__(self, families, levels, device):
        self.families, self.levels = families, levels
        self.device = device
        # Cell centers in physical command units. Add jitter when collecting.
        self.centers = torch.cartesian_prod(
            torch.tensor([-1.6, -0.8, 0.0, 0.8, 1.6], device=device),
            torch.tensor([-1.33, 0.0, 1.33], device=device),
            torch.tensor([0.1167, 0.15, 0.1833], device=device),
        )
        self.jitter = torch.tensor([0.4, 0.666, 0.01665], device=device)
        self.scales = torch.tensor([2.0, 0.25, 5.0], device=device)
        self.bins = len(self.centers)
        self.count = families * levels * self.bins
        self.cells = torch.arange(self.count, device=device)
        self.family = self.cells // (levels * self.bins)
        self.level = (self.cells // self.bins) % levels
        self.commands = self.centers[self.cells % self.bins]
        self.wins = torch.zeros(self.count, device=device)
        self.fails = torch.zeros_like(self.wins)
        self.risk = torch.zeros_like(self.wins)
        self.recent = torch.zeros_like(self.wins)
        self.refresh(0.0)

    def record(self, ids, failed):
        self.wins.scatter_add_(0, ids, (~failed).float())
        self.fails.scatter_add_(0, ids, failed.float())

    def refresh(self, progress):
        """Make one posterior draw per cell, amortized over the following resets."""
        self.wins.mul_(0.975)
        self.fails.mul_(0.975)
        posterior = torch.distributions.Beta(1.0 + self.fails, 2.0 + self.wins).sample()
        candidates = (self.recent > 0.0) | (self.fails > 0.5)
        # Gradually expose more levels and command magnitudes; retain broad coverage.
        allowed = self.level <= min(self.levels - 1, 1 + int(progress * self.levels))
        easy = (self.commands[:, 0].abs() < 1.0) & (self.commands[:, 1].abs() < 1.0)
        base = allowed.float() * torch.where(easy, 1.0, 0.15 + 0.85 * progress)
        review = base * candidates * posterior.square()
        # Normalize within the fixed terrain columns before mixing distributions.
        base = base.view(self.families, -1)
        review = review.view_as(base)
        base = base / base.sum(1, keepdim=True)
        mass = review.sum(1, keepdim=True)
        review = torch.where(mass > 0.0, review / mass.clamp_min(1e-9), base)
        share = 0.55 * progress
        self.probabilities = (1.0 - share) * base + share * review
        self.cdf = self.probabilities.cumsum(1).contiguous()
        self.cdf[:, -1] = 1.0
        self.priority = (1.0 + 3.0 * candidates.float() * posterior).contiguous()

    def sample(self, family, level=None):
        # A command change within a trial cannot teleport to another terrain.
        if level is None:
            offset = family * (self.levels * self.bins)
            cdf = self.cdf
            index = family
        else:
            index = family * self.levels + level
            offset = index * self.bins
            cdf = self.probabilities.reshape(-1, self.bins).cumsum(1)
            # Levels can be above the active curriculum after a schedule change.
            total = cdf[:, -1:]
            cdf = torch.where(
                total > 0.0,
                cdf / total.clamp_min(1e-9),
                (torch.arange(self.bins, device=self.device) + 1.0) / self.bins,
            )
        u = torch.rand((len(index), 1), device=self.device)
        local = torch.searchsorted(cdf[index], u, right=True).flatten().clamp_max(cdf.shape[1] - 1)
        cell = offset + local
        center = self.centers[cell % self.bins]
        command = center + (2.0 * torch.rand_like(center) - 1.0) * self.jitter
        return cell, command * self.scales

    @torch.no_grad()
    def screen(self, policy, world, sim, horizon):
        """Test all commands from one real rolling state per visited family and level.

        Unvisited rows are left unscored. This is a short-horizon screen for
        relative difficulty, never a substitute for a simulated evaluation.
        """
        device = self.device
        group = sim.family * self.levels + sim.level
        order = torch.randperm(len(group), device=device)
        ids = torch.full((self.families * self.levels,), -1, device=device, dtype=torch.long)
        ids.scatter_reduce_(0, group[order], torch.arange(len(order), device=device), reduce="amax")
        source = ids[self.cells // self.bins]
        valid = source >= 0
        rows = order[source.clamp_min(0)]
        x = sim.state[rows]
        xi = sim.context[rows]
        hist = sim.history[rows]
        cmd = self.commands * self.scales
        hist[:, -19:-16] = cmd
        risk = torch.zeros_like(self.risk)
        for _ in range(horizon):
            action = policy(hist[:, -25:], hist)
            x = world(x, xi, action)
            obs = observe(x, cmd, action)
            hist = torch.cat((hist[:, 25:], obs), -1)
            v, w, h = tracking_error(x, cmd).abs().unbind(-1)
            risk = torch.maximum(risk, torch.maximum((1.0 + x[:, 5]) * 8.0, h * 12.0))
        # Initial command transients alone should not count as tracking failures.
        risk = torch.maximum(risk, 0.55 * v + 0.25 * w).nan_to_num(nan=5.0).clamp_max(5.0)
        self.risk.copy_(torch.where(valid, risk, self.risk))
        self.recent.sub_(1.0).clamp_min_(0.0)
        self.recent.masked_fill_(valid & (risk > 0.8), 3.0)
        return valid.float().mean(), (valid & (risk > 0.8)).float().mean()

    def state_dict(self):
        return {key: getattr(self, key) for key in ("wins", "fails", "risk", "recent")}

    def load_state_dict(self, values):
        for key in self.state_dict():
            getattr(self, key).copy_(values[key])
