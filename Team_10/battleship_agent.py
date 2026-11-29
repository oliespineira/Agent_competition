"""Battleship agent (moving ships).

Course sessions used are cited in brackets, e.g. [Session 17].

Problem formulation [Sessions 2 and 3]
--------------------------------------
We play in a partially observable, stochastic, sequential environment. We never see the
enemy ships: the hidden state is where each of them is. On each turn we can move one of
our ships, then either shoot a cell or use sonar. What we observe is HIT / MISS / SUNK
and, after a sonar scan, a noisy count of ship cells in a 3x3 square. The goal is to sink
all 17 enemy segments before the rival sinks ours, so we want to do it in as few turns
as possible.

How it decides
--------------
* Belief state [Session 17]. The enemy ships can move, so remembering where we missed is
  not enough: a cell that was empty three turns ago may hold a ship now. As in Mini
  Battleship, the agent keeps track of where each enemy ship could be, but instead of a
  set of positions it keeps a probability for each one (top-left cell and orientation)
  [Session 23]. Every turn has two steps:
    1. PREDICT [Session 17 "Hidden movement"]: the rival has had one turn, so each ship
       may have moved one cell. predict_ship_belief spreads the probability to the
       neighbouring positions (predict_np does the same with numpy, for speed).
    2. FILTER [Session 17 "Belief-state filtering"]: then we use what we saw. A MISS
       removes every position covering that cell, because it was empty at that moment.
       A HIT does the same for the ships that can still move. A sonar reading is a
       Bayes update with sonar_posterior [Session 23].
  We do not know how often the rival moves, so we keep three hypotheses: it never moves,
  it moves on 25% of its turns, or it moves every turn. Each one has its own belief.
  After each shot, Bayes' rule [Session 23] checks how well each hypothesis predicted the
  result and updates how much we trust it. The three beliefs are then combined using
  those probabilities.
* Hunt: when we have no unexplained hits, we shoot the cell most likely to contain a
  ship (the highest marginal probability [Session 23]).
* Target, as a CSP [Sessions 8 and 9]: once we have hits that do not belong to a sunk
  ship, we work out which ship placements could explain them.
    - Variables: the enemy ships not sunk yet.
    - Domains: their possible positions through a hit cell (consistent_placements, with
      forward checking).
    - Constraints: every hit covered exactly once, no two ships overlapping, sunk cells
      excluded, and no cell that was missed AFTER that ship's first hit. A hit ship can
      no longer move, but before its first hit it could have been anywhere.
  Backtracking lists every assignment that fits, and we shoot the cell that appears in
  the most of them.
* Logical inference [Session 11]: some things are known for certain. The number of hits
  still to explain is always total hits minus the lengths of the sunk ships. When only
  one assignment fits, we also know exactly which cells belonged to each sunk ship
  (attributions()).
* Sonar, value of information [Session 17 "Why information matters"]: we only scan when
  no single cell looks promising. At that point learning where the ships are is worth
  more than a shot in the dark.
* Defence: we move one undamaged ship every turn, so the rival's old misses are no
  longer true. We prefer sideways moves of short ships and move away from our damaged
  ships.
* Clock: each turn only processes the new observations. If less than RESERVE_S seconds
  are left, the agent switches to a cheap rule. Every answer is checked against the
  judge's rules before it is returned.
"""
import random

import numpy as np

# ---------------------------------------------------------------------------------
# Settings. Each improvement cycle in the README changed one of them.
# ---------------------------------------------------------------------------------
# Hypotheses for P(rival moves a ship on its turn) [Session 23]. 0 and 1 are the two
# extremes; 0.25 is a hand-chosen middle case for a rival that moves only now and then.
# It was not tuned: Bayes over the three shifts weight to whichever fits the rival best.
MOVE_RATES = (0.0, 0.25, 1.0)
DEFENSIVE_MOVES = True     # move one of our undamaged ships every turn
DESIGNED_PLACEMENT = True  # random layout with no two ships sharing a side, all able to move
USE_SONAR = True
SONAR_THRESHOLD = 0.12     # scan only while hunting and the best cell is below this (0.08 and 0.20 tested worse)
RESERVE_S = 0.6            # below this clock, play the cheap fallback. Hand-chosen: whole games
                           # use about 0.2 s, so 0.6 s is a wide margin for the cheap rule
TARGET_NODE_CAP = 20000    # limit on backtracking nodes per turn (time safety). Hand-chosen
                           # round number, not measured or tuned
EXTRA_SHIP_WEIGHT = 0.3    # prior: fewer ships explaining a group of hits is more likely.
                           # Each extra ship multiplies an assignment's weight by 0.3.
                           # Hand-chosen, not tuned: only needs to be clearly below 1

DIRS = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


# ---------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------
def ship_cells(row, col, orientation, length):
    """The cells a ship covers, given its top-left cell and orientation ("H" or "V")."""
    if orientation == "H":
        return [(row, col + i) for i in range(length)]
    return [(row + i, col) for i in range(length)]


def fits(row, col, orientation, length, size):
    """True if a ship with this top-left cell and orientation stays inside the board."""
    if orientation == "H":
        return 0 <= row < size and 0 <= col and col + length - 1 < size
    return 0 <= col < size and 0 <= row and row + length - 1 < size


def neighbours(cell, size):
    """The cells that share a side with `cell` (up, down, left, right), inside the board."""
    r, c = cell
    return [(r + dr, c + dc) for dr, dc in DIRS.values() if 0 <= r + dr < size and 0 <= c + dc < size]


# ---------------------------------------------------------------------------------
# Required algorithms (tested by check_requirements): also used by the agent.
# ---------------------------------------------------------------------------------
def consistent_placements(length, board_size, blocked, required):
    """Every position [row, col, orientation] where one ship of `length` could be.

    A position is valid if the ship stays on the board, avoids every `blocked` cell and
    covers every `required` cell. In CSP terms [Session 8] this list is the ship's domain:
    all the values its variable can still take.
    To avoid testing hopeless positions we prune first, as in forward checking [Session 9].
    If some cells are required, they must lie in a single row (horizontal ship) or a single
    column (vertical ship), otherwise that orientation is skipped. And we only try top-left
    cells close enough to reach all of them, instead of the whole board."""
    blocked = {tuple(c) for c in blocked}
    required = {tuple(c) for c in required}
    found = []
    for orientation in ("H", "V"):
        if required:
            rows = [r for r, _ in required]
            cols = [c for _, c in required]
            if (orientation == "H" and len(set(rows)) > 1) or (orientation == "V" and len(set(cols)) > 1):
                continue
            if orientation == "H":
                row_range, col_range = [rows[0]], range(max(cols) - length + 1, min(cols) + 1)
            else:
                row_range, col_range = range(max(rows) - length + 1, min(rows) + 1), [cols[0]]
        else:
            row_range = col_range = range(board_size)
        for row in row_range:
            for col in col_range:
                if not fits(row, col, orientation, length, board_size):
                    continue
                cells = ship_cells(row, col, orientation, length)
                if blocked.isdisjoint(cells) and required.issubset(cells):
                    found.append([int(row), int(col), orientation])
    return found


def sonar_likelihood(reading, true_count, region_cells, correct_probability):
    """How likely is this sonar reading if the square really holds `true_count` ship cells?

    This is the sensor model [Session 23]. The sonar is right with probability
    `correct_probability`; otherwise it is off by one, up or down, with equal chance.
    Near the limits some errors are impossible (a count cannot be negative or larger than
    the cells in the square), so we drop them and share their probability among the
    readings that remain."""
    error = (1 - correct_probability) / 2
    raw = {true_count: correct_probability, true_count - 1: error, true_count + 1: error}
    valid = {k: v for k, v in raw.items() if 0 <= k <= region_cells}
    total = sum(valid.values())
    return valid.get(reading, 0.0) / total if total > 0 else 0.0


def sonar_posterior(prior, reading, region_cells, correct_probability):
    """Update our belief about the true count in the square after a sonar reading.

    This is Bayes' rule [Session 23]: for each possible count we multiply how likely it was
    before the scan (the prior) by how likely the reading is if that count were true (the
    likelihood), and then rescale so everything adds up to 1. If the reading is impossible
    under every count, we keep the prior unchanged."""
    joint = {key: float(p) * sonar_likelihood(reading, int(key), region_cells, correct_probability)
             for key, p in prior.items()}
    total = sum(joint.values())
    if total <= 0:
        return {key: float(p) for key, p in prior.items()}
    return {key: value / total for key, value in joint.items()}


def predict_ship_belief(belief, length, orientation, move_probability):
    """Move the belief forward one rival turn: the PREDICT step [Session 17 "Hidden movement"].

    `belief` gives, for each top-left cell, the probability that this ship is there.
    The transition model: with `move_probability` the ship moves one cell, in one of the
    directions where it still fits on the board, all equally likely; otherwise it stays.
    A ship that cannot move at all stays where it is.
    It is the predict_belief function of Session 17, but with probabilities: instead of
    adding each destination to a set, we give it its share of the probability."""
    size = len(belief)
    new = [[0.0] * size for _ in range(size)]
    for row in range(size):
        for col in range(size):
            mass = belief[row][col]
            if not mass:
                continue
            options = [(row + dr, col + dc) for dr, dc in DIRS.values()
                       if fits(row + dr, col + dc, orientation, length, size)]
            if not options:
                new[row][col] += mass
                continue
            new[row][col] += mass * (1 - move_probability)
            share = mass * move_probability / len(options)
            for r, c in options:
                new[r][c] += share
    return new


# ---------------------------------------------------------------------------------
# Vectorised versions of the same models, for speed inside the game.
# ---------------------------------------------------------------------------------
_MODEL_CACHE = {}


def _model(length, orientation, size):
    """Precompute what predict_np needs for one ship shape, so the game does not pay for it.

    Returns: which top-left cells fit on the board, which of them can move in each
    direction, how many directions each one has (stored as 1/number, its share), and which
    cells can move at all. Results are cached; the 10x10 board is filled in at import time,
    before the clock starts."""
    key = (length, orientation, size)
    if key not in _MODEL_CACHE:
        valid = np.zeros((size, size), dtype=bool)
        for r in range(size):
            for c in range(size):
                valid[r, c] = fits(r, c, orientation, length, size)
        moves = {}
        options = np.zeros((size, size))
        for d, (dr, dc) in DIRS.items():
            ok = np.zeros((size, size), dtype=bool)
            for r in range(size):
                for c in range(size):
                    ok[r, c] = fits(r + dr, c + dc, orientation, length, size)
            moves[d] = ok
            options += ok
        share = np.divide(1.0, options, out=np.zeros_like(options), where=options > 0)
        _MODEL_CACHE[key] = (valid, moves, share, options > 0)
    return _MODEL_CACHE[key]


for _length in (2, 3, 4, 5):          # precompute at import time (not on the clock)
    for _o in ("H", "V"):
        _model(_length, _o, 10)


def _shift(array, dr, dc):
    """Slide a whole grid by (dr, dc) cells; whatever falls off the board is dropped.

    Nothing is ever lost here, because predict_np only shifts positions that are allowed to
    move in that direction."""
    out = np.zeros_like(array)
    size = array.shape[0]
    rs, rd = (slice(0, size - dr), slice(dr, size)) if dr >= 0 else (slice(-dr, size), slice(0, size + dr))
    cs, cd = (slice(0, size - dc), slice(dc, size)) if dc >= 0 else (slice(-dc, size), slice(0, size + dc))
    out[rd, cd] = array[rs, cs]
    return out


def predict_np(grid, length, orientation, p):
    """The same PREDICT step as predict_ship_belief, written with numpy so it runs fast.

    Instead of looping over cells, we move whole grids at once: each position keeps 1 - p of
    its probability and sends p, split equally, to the positions it can move to."""
    if p <= 0:
        return grid
    _, moves, share, can_move = _model(length, orientation, grid.shape[0])
    new = np.where(can_move, grid * (1 - p), grid)
    for d, (dr, dc) in DIRS.items():
        new += _shift(grid * moves[d] * share * p, dr, dc)
    return new


def occupancy(grid, length, orientation):
    """For each cell, the probability that this ship covers it.

    A cell is covered if the ship's top-left cell is at one of the `length` positions just
    before it, so we add up the probability of those positions. This is a marginal
    probability [Session 23]: we sum over every position that leads to the same answer."""
    occ = np.zeros_like(grid)
    size = grid.shape[0]
    for k in range(length):
        if orientation == "H":
            occ[:, k:] += grid[:, :size - k]
        else:
            occ[k:, :] += grid[:size - k, :]
    return occ


def zero_covering(grid, length, orientation, cell):
    """Rule out every position of this ship that would cover `cell`: the FILTER step [Session 17].

    We use it when a shot proves the cell was empty: any position covering it would have
    given a different result, so its probability becomes 0."""
    r, c = cell
    if orientation == "H":
        grid[r, max(0, c - length + 1):c + 1] = 0.0
    else:
        grid[max(0, r - length + 1):r + 1, c] = 0.0


def overlap_counts(length, orientation, size, region):
    """For each top-left cell, how many of the ship's cells would fall inside the sonar square."""
    r0, r1, c0, c1 = region
    rows = np.arange(size)[:, None]
    cols = np.arange(size)[None, :]
    if orientation == "H":
        in_rows = (rows >= r0) & (rows <= r1)
        span = np.clip(np.minimum(cols + length - 1, c1) - np.maximum(cols, c0) + 1, 0, None)
        return (in_rows * span).astype(int)
    in_cols = (cols >= c0) & (cols <= c1)
    span = np.clip(np.minimum(rows + length - 1, r1) - np.maximum(rows, r0) + 1, 0, None)
    return (in_cols * span).astype(int)


# ---------------------------------------------------------------------------------
# Belief over the enemy fleet
# ---------------------------------------------------------------------------------
class ShipBelief:
    """Our belief about where one enemy ship is.

    For each orientation ("H" and "V") we keep a 10x10 grid: the probability that the ship's
    top-left cell is there. Together the two grids add up to 1. At the start every position
    that fits on the board is equally likely."""

    def __init__(self, length, size, allowed):
        self.length = length
        self.grids = {}
        for o in ("H", "V"):
            self.grids[o] = allowed[(length, o)].astype(float)
        self.normalise(allowed)

    def mass(self):
        """Total probability left in both grids (1 after normalising)."""
        return float(self.grids["H"].sum() + self.grids["V"].sum())

    def normalise(self, allowed, recent_misses=()):
        """Rescale the grids so they add up to 1 again.

        If nothing is left, the belief has hit a contradiction [Session 17 "Filtering and
        contradictions"]: the ship moved more than this hypothesis allowed, so every position
        was ruled out. Then we start over from every allowed position, ruling out only our
        latest misses, which are still likely to be true. If even that leaves nothing, we start
        from the allowed positions alone."""
        total = self.mass()
        if not np.isfinite(total) or total < 1e-12:
            # Nothing left: the ship moved more than this hypothesis allowed (see docstring).
            for o in ("H", "V"):
                self.grids[o] = allowed[(self.length, o)].astype(float)
                for cell in recent_misses:
                    zero_covering(self.grids[o], self.length, o, cell)
            total = self.mass()
            if total < 1e-12:
                for o in ("H", "V"):
                    self.grids[o] = allowed[(self.length, o)].astype(float)
                total = max(self.mass(), 1e-12)
        for o in ("H", "V"):
            self.grids[o] /= total

    def occupancy(self):
        """For each cell, the probability that this ship covers it, in either orientation."""
        return occupancy(self.grids["H"], self.length, "H") + occupancy(self.grids["V"], self.length, "V")


class Tracker:
    """Everything we know about the enemy fleet, under ONE guess of how often the rival moves.

    It keeps a ShipBelief for every enemy ship that is not sunk yet [Session 17], plus the
    facts we are sure of: our hits, our misses and the ships we sank. Each turn it only
    reads the new observations, so it never redoes old work. We run three Trackers side by
    side, one per value of MOVE_RATES."""

    def __init__(self, size, lengths, my_parity, move_rate):
        self.size = size
        self.move_rate = move_rate
        self.log_weight = 0.0               # log P(shot results so far | this hypothesis) [Session 23]
        self.my_parity = my_parity          # parity of the turn numbers of our own actions
        self.allowed = {}
        for length in set(lengths):
            for o in ("H", "V"):
                self.allowed[(length, o)] = _model(length, o, size)[0].copy()
        self.ships = [ShipBelief(length, size, self.allowed) for length in sorted(lengths, reverse=True)]
        self.unsunk_lengths = sorted(lengths, reverse=True)
        self.belief_turn = 0                # the belief describes the board after this turn
        self.shots_seen = 0
        self.sonar_seen = 0
        self.hits = {}                      # cell -> turn of the hit
        self.sunk_events = []               # (cell, length, turn) for every SUNK
        self._attributions = None           # cache of attributions()
        self.last_miss = {}                 # cell -> turn of the latest real miss there
        self.recent_misses = []

    # --- PREDICT [Session 17] ---------------------------------------------------------------
    def advance_to(self, turn):
        """Apply one PREDICT step for every rival turn since our belief was last updated.

        The rival moves at most one ship per turn, so the chance that a given ship moved is
        the move rate split among the ships that can still move. A ship that has been hit is
        stuck where it is, so it does not count."""
        steps = sum(1 for t in range(self.belief_turn + 1, turn + 1) if t % 2 != self.my_parity)
        self.belief_turn = max(self.belief_turn, turn)
        if steps == 0 or self.move_rate <= 0 or not self.ships:
            return
        mobile = max(1, len(self.ships) - self.anchored_unsunk())
        p = min(1.0, self.move_rate / mobile)
        for _ in range(steps):
            for ship in self.ships:
                for o in ("H", "V"):
                    ship.grids[o] = predict_np(ship.grids[o], ship.length, o, p) * self.allowed[(ship.length, o)]
                ship.normalise(self.allowed, self.recent_misses)

    def anchored_unsunk(self):
        """How many enemy ships we know are hit but not sunk, and therefore cannot move.

        We count at most one: if there are unexplained hits, at least one ship is stuck. It may
        be more, so this is a safe lower bound."""
        return 1 if self.unexplained_hits() > 0 else 0

    def unexplained_hits(self):
        """How many of our hits do not belong to a ship we have already sunk.

        This is known for certain [Session 11]: total hits minus the lengths of the sunk ships,
        whichever cells those ships actually had."""
        return len(self.hits) - sum(length for _, length, _ in self.sunk_events)

    def attributions(self, cap=40):
        """Work out which of our hit cells belonged to each ship we sank.

        When two ships touch, a SUNK result does not tell us which hits were part of it. We
        solve it as a small CSP [Session 8] with backtracking:
          - Variables: the SUNK events.
          - Domain of each: straight lines of `length` hit cells through the cell where it sank,
            all hit before that turn (the shot that sinks a ship is always its last hit).
          - Constraint: no two sunk ships share a cell.
        Every solution is a possible explanation. If only one survives, we know the answer for
        certain [Session 11]. We keep at most `cap` solutions; 40 is a hand-chosen limit, not
        tuned, that keeps the search fast while still allowing several explanations."""
        if self._attributions is not None:
            return self._attributions
        events = sorted(self.sunk_events, key=lambda e: e[2])
        domains = []
        for cell, length, turn in events:
            options = []
            for r, c, o in consistent_placements(length, self.size, [], [cell]):
                cells = ship_cells(r, c, o, length)
                if all(x in self.hits and self.hits[x] <= turn for x in cells):
                    options.append(frozenset(cells))
            domains.append(options)
        found = []

        def search(i, used):
            if len(found) >= cap:
                return
            if i == len(domains):
                found.append(used)
                return
            for cells in domains[i]:
                if used.isdisjoint(cells):
                    search(i + 1, used | cells)

        search(0, frozenset())
        if not found:  # should not happen; fall back to the SUNK cells alone
            found = [frozenset(cell for cell, _, _ in events)]
        self._attributions = found
        return found

    # --- FILTER [Session 17] ---------------------------------------------------------------
    def apply_shot(self, entry):
        """Update the beliefs with the result of one of our shots: the FILTER step [Session 17].

          - While we are hunting, the result is also evidence about the move-rate guess: we
            add to log_weight how likely this guess thought a hit was [Session 23].
          - MISS: the cell was empty at that moment, so no ship can be covering it.
          - HIT: a ship is stuck on that cell for the rest of the game, so no other ship can
            be there. Target mode (the CSP) will look for the hit ship itself.
          - SUNK: also removes that ship from the beliefs (see sink).
        Shots at a cell that was already damaged give no new information and are skipped."""
        cell = tuple(entry["target"])
        turn = entry["turn"]
        if entry.get("already_damaged"):
            return                                  # no information
        if self.unexplained_hits() == 0 and self.ships:
            # Bayes over hypotheses [Session 23]: multiply in the likelihood this hypothesis
            # gave to the observed result (logs avoid underflow; clipped so a single
            # surprise cannot rule a hypothesis out for good). The 0.02 / 0.98 limits are
            # hand-chosen: one surprise costs at most log(1/0.02), about 4 units of log-weight.
            p_hit = min(0.98, max(0.02, float(self.hunt_map()[cell])))
            self.log_weight += np.log(p_hit if entry["result"] != "MISS" else 1 - p_hit)
        if entry["result"] == "MISS":
            self.last_miss[cell] = turn
            # Keep the last 3 misses for a belief restart (normalise): recent enough to still
            # be true for a moving ship. The number 3 is hand-chosen, not tuned.
            self.recent_misses = (self.recent_misses + [cell])[-3:]
            for ship in self.ships:
                for o in ("H", "V"):
                    zero_covering(ship.grids[o], ship.length, o, cell)
                ship.normalise(self.allowed, self.recent_misses)
            return
        self.hits[cell] = turn
        for key in self.allowed:
            zero_covering(self.allowed[key], key[0], key[1], cell)
        for ship in self.ships:
            for o in ("H", "V"):
                zero_covering(ship.grids[o], ship.length, o, cell)
            ship.normalise(self.allowed, self.recent_misses)
        if entry["result"] == "SUNK":
            self.sink(cell, int(entry["sunk_length"]))

    def sink(self, cell, length):
        """Record a SUNK result and stop tracking one enemy ship of that length."""
        self.sunk_events.append((cell, length, self.hits[cell]))
        self._attributions = None
        if length in self.unsunk_lengths:
            self.unsunk_lengths.remove(length)
        for i, ship in enumerate(self.ships):
            if ship.length == length:
                del self.ships[i]
                break

    def apply_sonar(self, entry, correct):
        """Update the beliefs with a sonar reading, using Bayes' rule [Session 23].

        The sonar tells us, with some noise, how many ship cells are inside a 3x3 square.
          1. Before the reading: for each ship, how likely it is to have 0, 1, 2... cells in
             the square. Adding the ships together gives how likely each total count is. This
             is a marginalisation [Sessions 23 and 25]: we sum over every way the ships could
             produce the same total (np.convolve does exactly that sum).
          2. After the reading: sonar_posterior turns that into updated probabilities for the
             true count.
          3. Each position of each ship is then scaled up or down depending on how well it fits
             the updated count, and the beliefs are normalised again.
        We only use sonar while every live ship can still move (no unexplained hits)."""
        if not self.ships or self.unexplained_hits() > 0:
            return                                  # only modelled while every live ship is mobile
        r, c = entry["center"]
        region = (max(0, r - 1), min(self.size - 1, r + 1), max(0, c - 1), min(self.size - 1, c + 1))
        cells_in_region = (region[1] - region[0] + 1) * (region[3] - region[2] + 1)
        known = sum(1 for (hr, hc) in self.hits if region[0] <= hr <= region[1] and region[2] <= hc <= region[3])
        overlaps, dists = [], []
        for ship in self.ships:
            ov = {o: overlap_counts(ship.length, o, self.size, region) for o in ("H", "V")}
            dist = np.zeros(ship.length + 1)
            for o in ("H", "V"):
                np.add.at(dist, ov[o].ravel(), ship.grids[o].ravel())
            overlaps.append(ov)
            dists.append(dist)
        total = np.array([1.0])
        for dist in dists:
            total = np.convolve(total, dist)
        prior = {str(n + known): float(p) for n, p in enumerate(total) if p > 0 and n + known <= cells_in_region}
        if not prior:
            return
        posterior = sonar_posterior(prior, int(entry["reading"]), cells_in_region, correct)
        for i, ship in enumerate(self.ships):
            rest = np.array([1.0])
            for j, dist in enumerate(dists):
                if j != i:
                    rest = np.convolve(rest, dist)
            factor = np.zeros(ship.length + 1)
            for k in range(ship.length + 1):
                for key, post in posterior.items():
                    n = int(key) - known - k
                    if 0 <= n < len(rest) and prior[key] > 0:
                        factor[k] += post * rest[n] / prior[key]
            for o in ("H", "V"):
                ship.grids[o] = ship.grids[o] * factor[overlaps[i][o]]
            ship.normalise(self.allowed, self.recent_misses)

    def ingest(self, observation):
        """Read only the observations we have not seen yet, in the order they happened.

        For each one we first move the beliefs forward to that turn (PREDICT) and then apply
        the result (FILTER). If the judge does not send the sonar accuracy we assume 0.8, a
        hand-chosen fallback; normally the observation provides it."""
        shots = observation["my_shots"][self.shots_seen:]
        sonar = observation["my_sonar"][self.sonar_seen:]
        self.shots_seen += len(shots)
        self.sonar_seen += len(sonar)
        entries = sorted([(e["turn"], "shot", e) for e in shots] + [(e["turn"], "sonar", e) for e in sonar],
                         key=lambda item: item[0])
        correct = observation.get("sonar_correct_probability", 0.8)  # 0.8: hand-chosen fallback
        for turn, kind, entry in entries:
            self.advance_to(turn - 1)
            if kind == "shot":
                self.apply_shot(entry)
            else:
                self.apply_sonar(entry, correct)
            self.belief_turn = turn
        self.advance_to(observation["turn"])

    # --- decisions ----------------------------------------------------------------
    def hunt_map(self):
        """For each cell, the expected number of enemy ship cells there, adding every live ship."""
        occ = np.zeros((self.size, self.size))
        for ship in self.ships:
            occ += ship.occupancy()
        return occ

    def target_map(self):
        """Score the cells around our hits, in target mode, as a CSP [Sessions 8 and 9].

        We look for every way the still-floating ships could cover all our unexplained hits,
        and count how often each cell appears in those solutions. We try every possible
        explanation of the sunk ships (attributions), since each one leaves different hits to
        explain. If the evidence contradicts itself and nothing fits, we simply score the cells
        next to the hits. Returns None when there is nothing to target."""
        if self.unexplained_hits() <= 0:
            return None
        weights = {}
        budget = {"nodes": 0}                       # shared by every attribution
        for resolved in self.attributions():
            unresolved = [cell for cell in self.hits if cell not in resolved]
            if unresolved and budget["nodes"] < TARGET_NODE_CAP:
                self._target_weights(unresolved, resolved, weights, budget)
        if not weights:
            # Inconsistent evidence: shoot around the hits of the first attribution.
            resolved = self.attributions()[0]
            for cell in self.hits:
                if cell not in resolved:
                    for x in neighbours(cell, self.size):
                        if x not in self.hits:
                            weights[x] = weights.get(x, 0.0) + 1.0
        return weights

    def _target_weights(self, unresolved, resolved, weights, state):
        """Find every way the remaining ships can cover the unexplained hits, by backtracking [Session 8].

        We take the oldest hit not yet covered (the variable), try each ship position that
        covers it and is still consistent (its domain, already pruned by forward checking
        [Session 9]), go on to the next uncovered hit, and undo the choice when we come back.
        Each complete solution adds weight to the cells it would occupy. A solution that uses
        more ships gets less weight (EXTRA_SHIP_WEIGHT per ship), because a few ships explaining
        all the hits is more likely than many."""
        unresolved = sorted(unresolved, key=lambda x: (self.hits[x], x))
        hit_set = set(unresolved)
        blocked = sorted(resolved)
        lengths = sorted(set(self.unsunk_lengths), reverse=True)
        counts = {L: self.unsunk_lengths.count(L) for L in lengths}
        domains = {}
        for cell in unresolved:
            for L in lengths:
                options = []
                for r, c, o in consistent_placements(L, self.size, blocked, [cell]):
                    cells = ship_cells(r, c, o, L)
                    hit_cells = [x for x in cells if x in hit_set]
                    if len(hit_cells) == L:
                        continue                    # every cell hit would mean it is sunk, not floating
                    first = min(self.hits[x] for x in hit_cells)
                    if any(self.last_miss.get(x, -1) > first for x in cells if x not in hit_set):
                        continue                    # we missed there after the ship was hit and stuck
                    options.append((frozenset(cells), frozenset(hit_cells)))
                domains[(cell, L)] = options

        def search(covered, used, chosen):
            state["nodes"] += 1
            if state["nodes"] > TARGET_NODE_CAP:
                return
            pending = next((x for x in unresolved if x not in covered), None)
            if pending is None:
                w = EXTRA_SHIP_WEIGHT ** len(chosen)
                for cells in chosen:
                    for x in cells:
                        if x not in hit_set:
                            weights[x] = weights.get(x, 0.0) + w
                return
            for L in lengths:
                if counts[L] == 0:
                    continue
                for cells, hit_cells in domains[(pending, L)]:
                    if not cells.isdisjoint(used) or not hit_cells.isdisjoint(covered):
                        continue
                    counts[L] -= 1
                    chosen.append(cells)
                    search(covered | hit_cells, used | cells, chosen)
                    chosen.pop()
                    counts[L] += 1

        search(frozenset(), frozenset(), [])


# ---------------------------------------------------------------------------------
# Game state kept between calls (one process per game)
# ---------------------------------------------------------------------------------
STATE = {"trackers": None, "last_key": None, "last_answer": None}


def _argmax_cell(scores, exclude):
    """The cell with the highest score, skipping `exclude`. A tiny random amount breaks ties."""
    best, best_value = None, -1.0
    for cell, value in scores.items():
        if cell in exclude:
            continue
        value = value + random.random() * 1e-9
        if value > best_value:
            best, best_value = cell, value
    return best


def _hunt_shot(trackers, exclude):
    """Choose a hunting shot by combining the three move-rate guesses [Session 23].

    Each Tracker's log_weight says how well its guess has predicted our shots so far. We
    turn those into probabilities, mix the three hunt maps with them, and shoot the most
    promising cell. We also return the mixed map, which decides whether to use sonar."""
    best = max(t.log_weight for t in trackers)
    weights = [np.exp(t.log_weight - best) for t in trackers]
    total = sum(weights)
    occ = sum(w / total * t.hunt_map() for w, t in zip(weights, trackers))
    tracker = trackers[0]
    scores = {(r, c): float(occ[r, c]) for r in range(tracker.size) for c in range(tracker.size)}
    return _argmax_cell(scores, exclude), occ


def _sonar_center(tracker, occ):
    """Where to scan: the centre of the 3x3 square with the most expected ship cells."""
    size = tracker.size
    best, best_value = None, -1.0
    for r in range(size):
        for c in range(size):
            value = occ[max(0, r - 1):r + 2, max(0, c - 1):c + 2].sum()
            if value > best_value:
                best, best_value = (r, c), value
    return best


def _damaged(observation):
    """Cells where we already hit a ship. We never shoot them again."""
    cells = set()
    for shot in observation["my_shots"]:
        if shot["result"] in ("HIT", "SUNK") or shot.get("already_damaged"):
            cells.add(tuple(shot["target"]))
    return cells


def _cheap_shot(observation):
    """A fast shot that needs no belief, for when time is short or something went wrong.

    If some hits are not explained by sunk ships, shoot next to one of them. Otherwise shoot
    a random cell of the checkerboard pattern, avoiding damaged cells and recent shots."""
    size = observation["board_size"]
    damaged = _damaged(observation)
    sunk_cells = 0
    for length in observation["enemy_ships_sunk"]:
        sunk_cells += length
    hits = [tuple(s["target"]) for s in observation["my_shots"] if s["result"] in ("HIT", "SUNK")]
    if len(hits) > sunk_cells:
        around = [x for cell in hits for x in neighbours(cell, size) if x not in damaged]
        if around:
            return random.choice(around)
    # Skip the cells of our last 20 shots: ships may have moved since, but recently
    # searched water is the least likely place for one. 20 is hand-chosen, not tuned.
    recent = {tuple(s["target"]) for s in observation["my_shots"][-20:]}
    cells = [(r, c) for r in range(size) for c in range(size) if (r + c) % 2 == 0 and (r, c) not in damaged | recent]
    if not cells:
        cells = [(r, c) for r in range(size) for c in range(size) if (r, c) not in damaged] or [(0, 0)]
    return random.choice(cells)


# ---------------------------------------------------------------------------------
# Our own fleet
# ---------------------------------------------------------------------------------
def _designed_placement(observation):
    """Place our fleet at random, with no two ships sharing a side.

    Ships kept apart are harder to find: when the rival sinks one, its next shots around
    that area do not land on a second ship. The gap also leaves free water next to every
    ship, so each one can move from the very first turn. Ships may still touch diagonally,
    because the reserved "halo" only uses the four side neighbours (neighbours()).
    Each ship is placed in turn on a random free position, and its halo is reserved.
    If a ship has no room left, we start the whole layout again. 2000 attempts is a
    hand-chosen safety limit, far more than ever needed; if all of them fail, we return
    None and the judge places the ships for us."""
    size = observation["board_size"]
    fleet = observation["fleet"]
    for _ in range(2000):
        occupied, halo, placements = set(), set(), []
        ok = True
        for item in fleet:
            length = item["length"]
            options = []
            for o in ("H", "V"):
                for r in range(size):
                    for c in range(size):
                        if not fits(r, c, o, length, size):
                            continue
                        cells = ship_cells(r, c, o, length)
                        if any(x in occupied or x in halo for x in cells):
                            continue
                        options.append((r, c, o, cells))
            if not options:
                ok = False
                break
            r, c, o, cells = random.choice(options)
            placements.append({"ship": item["ship"], "row": int(r), "col": int(c), "orientation": o})
            occupied.update(cells)
            for x in cells:
                halo.update(neighbours(x, size))
        if ok:
            return placements
    return None


def _choose_move(observation):
    """Defence: pick which of our ships to move this turn, and where.

    Moving is free, and the rival does not shoot again at cells where it missed. So a ship
    that drifts into water the rival has already searched becomes very hard to find.
    Each legal move gets a score, and we play the highest one:
      - +3 for every cell that leaves the danger zone (our damaged ships and the cells
        next to them, which is where the rival will aim next), and -2 for every cell
        that ends up inside it.
      - +1 for a sideways move: all of the ship's cells change, while a move along its
        own axis keeps most of them in place.
      - +0.3 per cell of length below 6 (so +0.9 for the 3-cell ships), because short
        ships are easier to hide.
      - A random number between 0 and 1, as large as the sideways bonus, so that close
        moves are chosen at random and the rival cannot predict us.
    These weights are hand-chosen: they only set the order of the preferences above
    (escape danger first, then move sideways, then prefer short ships) and were not
    tuned. The defence as a whole was tested (v2 in the README), the weights were not.
    Damaged ships cannot move, so legal_moves only contains undamaged ones."""
    moves = observation["legal_moves"]
    if not moves:
        return None
    size = observation["board_size"]
    ships = {s["ship"]: s for s in observation["my_ships"]}
    danger = set()
    for s in observation["my_ships"]:
        if s["damaged_cells"] and not s["sunk"]:
            for cell in s["damaged_cells"]:
                danger.add(tuple(cell))
                danger.update(neighbours(tuple(cell), size))
    best, best_score = None, None
    for move in moves:
        ship = ships[move["ship"]]
        dr, dc = DIRS[move["direction"]]
        now = [tuple(x) for x in ship["cells"]]
        after = [(r + dr, c + dc) for r, c in now]
        score = 3.0 * (sum(x in danger for x in now) - sum(x in danger for x in after))
        score -= 2.0 * sum(x in danger for x in after)
        sideways = (ship["orientation"] == "H") == (move["direction"] in ("N", "S"))
        score += 1.0 if sideways else 0.0
        score += 0.3 * (6 - ship["length"])
        score += random.random()
        if best_score is None or score > best_score:
            best, best_score = move, score
    return {"ship": best["ship"], "direction": best["direction"]}


# ---------------------------------------------------------------------------------
# Answer validation (mirrors the judge's validator, so we never lose on format)
# ---------------------------------------------------------------------------------
def _valid_cell(cell, size):
    """True if `cell` is a [row, col] pair of integers inside the board."""
    return (isinstance(cell, list) and len(cell) == 2 and all(type(v) is int for v in cell)
            and all(0 <= v < size for v in cell))


def _safe(answer, observation):
    """Check our answer against the judge's rules and repair it if needed.

    An illegal move is dropped, an impossible sonar becomes a shot, and an invalid shot is
    replaced by a cheap one. This way a bug can cost us a good move, but never the game."""
    size = observation["board_size"]
    move = answer.get("move")
    if move is not None and move not in observation["legal_moves"]:
        move = None
    if "sonar" in answer:
        if observation["sonar_remaining"] > 0 and _valid_cell(answer["sonar"], size):
            return {"move": move, "sonar": answer["sonar"]}
        answer = {"shot": list(_cheap_shot(observation))}
    shot = answer.get("shot")
    if not _valid_cell(shot, size):
        shot = [int(v) for v in _cheap_shot(observation)]
    return {"move": move, "shot": shot}


# ---------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------
def act(observation):
    """Entry point: the judge calls this every turn and we return our answer.

    In the placement phase we reset the game state and place our ships.
    After that, every turn goes through _decide(). Two safety measures protect us:
      - If the judge asks again about the same situation (this can happen after the
        rival fails), we give exactly the same answer as before.
      - If anything goes wrong inside _decide(), we fall back to a simple shot instead
        of crashing. Every answer is then checked by _safe(), so the judge never
        receives an invalid one."""
    if observation["phase"] == "placement":
        STATE.update(trackers=None, last_key=None, last_answer=None)
        if DESIGNED_PLACEMENT:
            try:
                return {"placements": _designed_placement(observation)}
            except Exception:
                pass
        return {"placements": None}

    # The judge may ask twice for the same state (after a rival failure): same answer.
    key = (observation["turn"], len(observation["my_shots"]), len(observation["my_sonar"]))
    if key == STATE["last_key"] and STATE["last_answer"] is not None:
        return _safe(dict(STATE["last_answer"]), observation)

    try:
        answer = _decide(observation)
    except Exception:
        answer = {"shot": list(_cheap_shot(observation))}
    answer = _safe(answer, observation)
    STATE["last_key"], STATE["last_answer"] = key, answer
    return answer


def _decide(observation):
    """Choose this turn's action, in this order:

    1. Defence: choose which of our ships to move (_choose_move).
    2. If the clock is almost out, play a cheap shot and stop here.
    3. Update the three beliefs (one per hypothesis about the rival) with the new
       observations.
    4. Target mode: if some hits are not explained by sunk ships, shoot the most likely
       cell according to the CSP.
    5. Otherwise hunt: find the most likely cell over the combined beliefs. If even that
       cell is unlikely (below SONAR_THRESHOLD) and we still have sonar, scan instead
       of shooting, because the information is worth more.
    6. If nothing else works, use the cheap shot."""
    size = observation["board_size"]
    clock = observation.get("time_remaining_s")
    move = _choose_move(observation) if DEFENSIVE_MOVES else None
    if clock is not None and clock < RESERVE_S:
        return {"move": move, "shot": [int(v) for v in _cheap_shot(observation)]}

    trackers = STATE["trackers"]
    if trackers is None:
        lengths = [5, 4, 3, 3, 2]  # standard fleet: carrier, battleship, cruiser, submarine, destroyer
        trackers = [Tracker(size, lengths, (observation["turn"] + 1) % 2, q) for q in MOVE_RATES]
        STATE["trackers"] = trackers
    for tracker in trackers:
        tracker.ingest(observation)
    tracker = trackers[0]  # hits, misses and sunk ships are the same in every filter

    exclude = set(tracker.hits)  # never shoot a damaged segment again
    weights = tracker.target_map()  # target mode (CSP) if some hits are unexplained
    if weights:
        cell = _argmax_cell(weights, exclude)
        if cell is not None:
            return {"move": move, "shot": [int(cell[0]), int(cell[1])]}

    cell, occ = _hunt_shot(trackers, exclude)
    # Value of information [Session 17]: when no cell is promising, a scan is worth more.
    if (USE_SONAR and observation["sonar_remaining"] > 0 and tracker.ships
            and float(occ.max()) < SONAR_THRESHOLD):
        center = _sonar_center(tracker, occ)
        return {"move": move, "sonar": [int(center[0]), int(center[1])]}
    if cell is None:
        cell = _cheap_shot(observation)
    return {"move": move, "shot": [int(cell[0]), int(cell[1])]}
