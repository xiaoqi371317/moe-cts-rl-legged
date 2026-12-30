"""GPU ring. Transitions own their noisy histories and pre-reset terminal states."""

from collections import deque

import torch

from .dynamics import CONTEXT, STATE


class ArchiveSlots:
    """Keep increasingly sparse old chunks by rotating host-side slot numbers.

    All occupied slots form one dense prefix. Promoting an older chunk to
    the next time scale never copies a tensor. Only a new arrival does so.
    """

    def __init__(self, scales=6, per_scale=4):
        self.queues = [deque() for _ in range(scales)]
        self.per_scale = per_scale
        self.total = scales * per_scale
        self.used = 0
        self.replace = [0] * scales

    def reserve(self):
        queues = self.queues
        if len(queues[0]) < self.per_scale:
            free = self.used
            self.used += 1
        else:
            free = queues[0].popleft()
            for i in range(len(queues) - 1):
                self.replace[i] += 1
                if self.replace[i] % 2 == 0:
                    break
                older = queues[i + 1]
                older.append(free)
                if len(older) <= self.per_scale:
                    free = self.used
                    self.used += 1
                    break
                free = older.popleft()
        queues[0].append(free)
        return free


class Replay:
    def __init__(self, capacity, envs, device, startup_share=0.0, archive_share=0.0, chunk_steps=16):
        if not (
            0 <= archive_share
            and 0 <= startup_share
            and archive_share + startup_share <= 1
            and chunk_steps >= 1
        ):
            raise ValueError("Invalid replay shares or chunk length")
        self.capacity, self.envs, self.device = capacity, envs, device
        self.size = self.write = 0
        self.seen = 0
        self.startup_share = startup_share
        self.archive_share = archive_share
        self.archive = ArchiveSlots()
        self.chunk = min(chunk_steps, capacity)
        rows = capacity + (self.archive.total * self.chunk if archive_share else 0)
        self.begin = torch.full((envs,), -1, dtype=torch.long, device=device)
        self.end = torch.zeros_like(self.begin)

        def empty(size, dtype=torch.float32):
            return torch.empty(rows, envs, size, dtype=dtype, device=device)

        self.s, self.next = empty(STATE), empty(STATE)
        self.context, self.action = empty(CONTEXT), empty(6)
        self.history = empty(125)
        self.cell = empty(1, torch.long).squeeze(-1)
        self.done = empty(1, torch.bool).squeeze(-1)

    @torch.no_grad()
    def add(self, s, context, action, nxt, done, history, cell, neutral=None):
        i = self.write
        if (
            self.archive_share
            and self.size == self.capacity
            and (self.seen - self.capacity) % self.chunk == 0
        ):
            # All these transitions are about to leave the FIFO. A chunk
            # crossing the ring boundary must remain in chronological order.
            dest = self.capacity + self.archive.reserve() * self.chunk
            count = min(self.chunk, self.capacity - i)
            for x in (self.s, self.next, self.context, self.action, self.history, self.cell, self.done):
                x[dest : dest + count].copy_(x[i : i + count])
                if count < self.chunk:
                    x[dest + count : dest + self.chunk].copy_(x[: self.chunk - count])
        self.s[i].copy_(s)
        self.next[i].copy_(nxt)
        self.context[i].copy_(context)
        self.action[i].copy_(action)
        self.done[i].copy_(done)
        self.history[i].copy_(history)
        self.cell[i].copy_(cell)
        self.seen += 1
        if self.startup_share:
            # Tag up to 0.32 seconds AFTER the neutral tick of a standing
            # reset. Keep absolute times so wrapped or failed runs are safe.
            if neutral is not None:
                self.begin.masked_fill_(neutral, self.seen)
                self.end.masked_fill_(neutral, self.seen + 32)
            self.end.masked_fill_(done & (self.end > self.seen), self.seen)
        self.write = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def finish_trials(self):
        """Break every chain before an out-of-band simulation reset."""
        if self.size:
            self.done[(self.write - 1) % self.capacity].fill_(True)
            self.end.clamp_max_(self.seen)

    def _startup(self, rows, cols, length):
        """Replace a fraction by recent starts, without a dynamic-size GPU gather."""
        k = int(len(rows) * self.startup_share)
        if k == 0:
            return
        pool = torch.randint(self.envs, (k, 16), device=self.device)
        starts = self.begin[pool]
        ends = self.end[pool].clamp_max(self.seen - length + 1)
        valid = (starts >= self.seen - self.size) & (starts < ends)
        pick = valid.int().argmax(1, keepdim=True)
        col = pool.gather(1, pick).flatten()
        span = (ends - starts).gather(1, pick).flatten().clamp_min(1)
        offset = (torch.rand(k, device=self.device) * span).long()
        row = (self.begin[col] + offset) % self.capacity
        found = valid.any(1)
        rows[:k] = torch.where(found, row, rows[:k])
        cols[:k] = torch.where(found, col, cols[:k])

    def _historical(self, rows, cols):
        k = int(len(cols) * self.archive_share)
        if not k or not self.archive.used:
            return
        length = len(rows)
        if length > self.chunk:
            raise ValueError("Archive chunks must cover a full world-model window")
        chosen = torch.randint(self.archive.used, (k,), device=self.device)
        offset = torch.randint(self.chunk - length + 1, (k,), device=self.device)
        start = self.capacity + chosen * self.chunk + offset
        rows[:, -k:] = start + torch.arange(length, device=self.device)[:, None]
        cols[-k:] = torch.randint(self.envs, (k,), device=self.device)

    def windows(self, batch, length):
        if length < 1 or length > self.size:
            raise ValueError("Insufficient real steps for a contiguous dynamics window")
        start = torch.randint(self.size - length + 1, (batch,), device=self.device)
        cols = torch.randint(self.envs, (batch,), device=self.device)
        first = (self.write - self.size + start) % self.capacity
        self._startup(first, cols, length)
        rows = (first + torch.arange(length, device=self.device)[:, None]) % self.capacity
        self._historical(rows, cols)
        done = self.done[rows, cols]
        keep = torch.cat((torch.ones_like(done[:1]), ~done[:-1])).float().cumprod(0)
        return (
            self.s[rows[0], cols],
            self.context[rows, cols],
            self.action[rows, cols],
            self.next[rows, cols],
            keep,
        )

    def starts(self, batch, priority):
        if not self.size:
            raise ValueError("Empty replay")
        # Uniform support plus more practice on the curriculum's review cells.
        rows = torch.randint(self.size, (2 * batch,), device=self.device)
        cols = torch.randint(self.envs, (2 * batch,), device=self.device)
        weight = priority[self.cell[rows, cols]]
        keys = torch.empty_like(weight).exponential_() / weight
        chosen = torch.topk(keys, batch, largest=False, sorted=False).indices
        r, c = rows[chosen], cols[chosen]
        self._startup(r, c, 1)
        self._historical(r[None], c)
        return self.s[r, c], self.context[r, c], self.history[r, c]
