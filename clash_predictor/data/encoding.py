"""Deck-level storage and batch expansion for unordered card completion."""

import hashlib
from functools import cached_property

import numpy as np

from clash_predictor.data.dataset import distinct_cards, is_deck_record
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.data.task import LabelSpace, check_mode, task_settings
from clash_predictor.vocab import PINNED_VOCAB, strip_evo


def unsupported_tokens(cards, tower, evo_mode, vocabulary):
    if check_mode(evo_mode) == "ignore":
        cards = [strip_evo(c) for c in cards]
    return vocabulary.unsupported(cards, tower)


def validate_partial(cards, tower, *, allow_missing_tower=False):
    if not distinct_cards(cards, 1, 7):
        raise ValueError("Provide 1 to 7 distinct playing cards")
    if tower is None and allow_missing_tower:
        return
    if not isinstance(tower, str) or not tower.strip():
        raise ValueError("Provide one tower troop")


def primary_indices(cards, tower, evo_mode, vocabulary):
    unknown = unsupported_tokens(cards, tower, evo_mode, vocabulary)
    if unknown:
        raise ValueError(f"unsupported inputs for vocabulary {vocabulary.hash}: {', '.join(sorted(unknown))}")
    primary = [strip_evo(c) for c in cards] if evo_mode == "ignore" else cards
    return [vocabulary.indices[card] for card in primary], vocabulary.indices[tower]


def deck_indices(cards, tower, evo_mode, vocabulary):
    primary, tower_id = primary_indices(cards, tower, evo_mode, vocabulary)
    indices = vocabulary.indices
    extras = [indices[strip_evo(card)] if evo_mode == "both" and strip_evo(card) != card else None
              for card in cards]
    return primary, tower_id, extras


def iter_encoded_decks(decks, evo_mode, vocabulary):
    check_mode(evo_mode)
    _check_projection(decks, vocabulary, evo_mode)
    for deck in decks:
        if is_deck_record(deck):
            cards, tower = deck["cards"], deck["tower_troop"]
            if not unsupported_tokens(cards, tower, evo_mode, vocabulary):
                yield deck_indices(cards, tower, evo_mode, vocabulary)


def iter_samples(decks, evo_mode="default", vocabulary=PINNED_VOCAB):
    """Reference iterator of (context IDs, extra base IDs, hidden label ID)."""
    for cards, tower, extras in iter_encoded_decks(decks, evo_mode, vocabulary):
        for i, target in enumerate(cards):
            extra = [c for j, c in enumerate(extras) if j != i and c is not None]
            yield cards[:i] + cards[i + 1:] + [tower], extra, target


def encode_sequences(decks, evo_mode="default", vocabulary=PINNED_VOCAB):
    """Materialize the legacy list of (variable-length context, target) pairs."""
    return [(ctx + extra, y) for ctx, extra, y in iter_samples(decks, evo_mode, vocabulary)]


def pad_contexts(contexts, size):
    if isinstance(contexts, np.ndarray):
        if contexts.ndim != 2 or not np.issubdtype(contexts.dtype, np.integer):
            raise ValueError("expected a matrix of integer context IDs")
        return contexts.astype(np.int64, copy=False)
    if any(not isinstance(row, (list, tuple, np.ndarray)) or np.ndim(row) != 1
           or not np.issubdtype(np.asarray(row).dtype, np.integer) for row in contexts):
        raise ValueError("expected sequences of integer context IDs")
    width = max((len(row) for row in contexts), default=0)
    x = np.full((len(contexts), width), size, dtype=np.int64)
    for i, row in enumerate(contexts):
        x[i, :len(row)] = row
    return x


# Column indices for the eight leave-one-out contexts, including the tower.
_CONTEXT = np.array([[j for j in range(9) if i != j] for i in range(8)])


def game_mode_id(name):
    if name in ("ranked", "pathOfLegend"):
        return 1
    if name in ("ladder", "PvP"):
        return 0
    raise ValueError(f"expected ranked or ladder game mode, got {name!r}")


def game_mode_ids(view):
    codes = view.corpus.data["battle_type"][view.indices]
    unique, inverse = np.unique(codes, return_inverse=True)
    return np.array([game_mode_id(view.corpus.types[i]) for i in unique], dtype=np.int64)[inverse]


def _check_projection(decks, vocab, mode):
    if mode == "ignore" or not isinstance(decks, DeckView):
        return
    trained = vocab.interpretation.get("variant_policy")
    observed = decks.corpus.meta.get("mapping", {}).get("variant_policy")

    # Both legacy and strict merge positive levels. Numeric levels do not.
    def semantics(policy):
        return "merged" if policy in ("strict", "legacy") else policy

    if trained and observed and semantics(trained) != semantics(observed):
        raise ValueError(f"dataset variant policy {observed} differs from checkpoint {trained}")


class PackedDecks:
    """Nine IDs per usable observation. Expand masks only within a batch."""

    def __init__(self, decks, evo_mode, vocabulary, *, allow_empty=False):
        _check_projection(decks, vocabulary, evo_mode)
        self.vocabulary = vocabulary
        self.evo_mode = evo_mode
        self.labels = LabelSpace(vocabulary, evo_mode)
        self.size = vocabulary.size
        self.n_input = self.invalid = 0
        self.unsupported = set()
        self.positions = None
        self._canonical_rows = None
        dtype = np.min_scalar_type(self.size)
        if isinstance(decks, DeckView):
            self.rows = self._encode_view(decks, evo_mode, vocabulary, dtype)
        else:
            # Keep source positions only when holes matter for paired evaluation masks.
            positions = bytearray()

            def records():
                for deck in decks:
                    self.n_input += 1
                    positions.append(0)
                    if not is_deck_record(deck):
                        self.invalid += 1
                        continue
                    cards, tower = deck["cards"], deck["tower_troop"]
                    missing = unsupported_tokens(cards, tower, evo_mode, vocabulary)
                    if missing:
                        self.unsupported.update(missing)
                        continue
                    if evo_mode == "ignore":
                        cards = map(strip_evo, cards)
                    positions[-1] = 1
                    yield (*map(vocabulary.indices.__getitem__, cards), vocabulary.indices[tower])
            self.rows = np.fromiter(records(), dtype=np.dtype((dtype, 9)))
            if len(self.rows) != self.n_input:
                self.positions = np.flatnonzero(np.frombuffer(positions, dtype=np.uint8))
        if not len(self.rows) and not allow_empty:
            detail = ", ".join(sorted(self.unsupported)[:10]) or "empty or invalid input"
            raise ValueError(f"no usable samples for the selected vocabulary {vocabulary.hash} ({detail})")

    def _encode_view(self, view, mode, vocabulary, dtype):
        self.n_input = len(view)
        names = view.corpus.names
        primary = [strip_evo(c) for c in names] if mode == "ignore" else names
        cards = np.array([vocabulary.indices[c] if c in vocabulary.card_tokens else self.size
                          for c in primary], dtype=dtype)
        towers = np.array([vocabulary.indices[c] if c in vocabulary.towers else self.size
                           for c in names], dtype=dtype)
        rows = np.empty((len(view), 9), dtype=dtype)
        for start in range(0, len(view), 8192):
            chunk = slice(start, start + 8192)
            tokens = view.corpus.data["tokens"][view.indices[chunk]]
            rows[chunk, :8] = cards[tokens[:, :8]]
            rows[chunk, 8] = towers[tokens[:, 8]]
            missing = rows[chunk] == self.size
            if missing.any():
                self.unsupported.update(primary[i] for i in np.unique(tokens[:, :8][missing[:, :8]]))
                self.unsupported.update(names[i] for i in np.unique(tokens[missing[:, 8], 8]))
        if self.unsupported:
            self.positions = np.flatnonzero(rows.max(axis=1) < self.size)
            return rows[self.positions]
        return rows

    @cached_property
    def target_ids(self):
        seen = np.zeros(self.size, dtype=bool)
        seen[self.rows[:, :8]] = True
        return np.flatnonzero(seen).tolist()

    def attach_game_modes(self, view):
        # Keep mode on the row through shuffling and repeated mask draws.
        # Append it to contexts only after all card and variant lookups.
        modes = game_mode_ids(view)
        if self.positions is not None:
            modes = modes[self.positions]
        self.rows = np.column_stack((self.rows, modes.astype(self.rows.dtype)))
        self._canonical_rows = None

    def _get_canonical_rows(self):
        if self._canonical_rows is None:
            if not len(self.rows):
                self._canonical_rows = self.rows
            else:
                cards = self.rows[:, :8]
                order = self.labels.order[cards].argsort(axis=1)
                sorted_cards = np.take_along_axis(cards, order, axis=1)
                self._canonical_rows = np.ascontiguousarray(np.column_stack((sorted_cards, self.rows[:, 8:])))
        return self._canonical_rows

    def batches(self, batch, rng=None):
        """Exhaustive single-label LOO, in deck and slot order unless shuffled."""
        if batch < 1:
            raise ValueError("batch must be positive")
        n = len(self.rows) * 8
        order = None
        if rng is not None:
            order = np.arange(n, dtype=np.int32 if n < 2**31 else np.int64)
            rng.shuffle(order)
        for start in range(0, n, batch):
            ids = (np.arange(start, min(start + batch, n)) if order is None
                   else order[start:start + batch])
            row, hidden = np.divmod(ids, 8)
            x = self.rows[row[:, None], _CONTEXT[hidden]].astype(np.int64)
            x = self.labels.add_extras(x)
            if self.rows.shape[1] == 10:
                x = np.column_stack((x, self.rows[row, 9]))
            yield x, self.rows[row, hidden].astype(np.int64)

    def masked_batches(self, batch, rng, *, hidden_weights=None, shuffle=None):
        """One random subset per deck. Targets are padded IDs, never extra base bits."""
        if batch < 1:
            raise ValueError("batch must be positive")
        weights = np.array(task_settings("multilabel", hidden_weights=hidden_weights)["hidden_weights"])
        cdf = np.cumsum(weights / weights.max())
        cdf /= cdf[-1]
        order = None if shuffle is None else shuffle.permutation(len(self.rows))
        source = self._get_canonical_rows()
        for start in range(0, len(source), batch):
            chunk = slice(start, start + batch)
            rows = source[chunk if order is None else order[chunk]]
            # Fixed draws per observation keep masks independent of batch boundaries.
            draws = rng.random((len(rows), 9))
            hidden = 1 + np.searchsorted(cdf, draws[:, 0], side="right")
            yield self.masked(rows, draws[:, 1:], hidden, _canonical=True)

    def masked(self, rows, draws, hidden, *, _canonical=False):
        """Uniformly permute canonical base order, then partition before adding extras."""
        cards = rows[:, :8]
        perm = draws.argsort(axis=1)
        if not _canonical:
            canonical = self.labels.order[cards].argsort(axis=1)
            perm = np.take_along_axis(canonical, perm, axis=1)
        cards = np.take_along_axis(cards, perm, axis=1).astype(np.int64)
        hidden = np.broadcast_to(hidden, (len(rows),))
        if np.any((hidden < 1) | (hidden > 7)):
            raise ValueError("expected 1 to 7 hidden cards")
        n = 8 - hidden
        width = n.max() + 1
        x = np.where(np.arange(width) < n[:, None], cards[:, :width], self.size)
        x[np.arange(len(x)), n] = rows[:, 8]
        # Remaining suffix in reverse order. No revealed token enters the target.
        width = hidden.max()
        y = np.where(np.arange(width) < hidden[:, None], cards[:, ::-1][:, :width], self.size)
        x = self.labels.add_extras(x)
        if rows.shape[1] == 10:
            x = np.column_stack((x, rows[:, 9]))
        return x, y

    def sampled_batches(self, batch, rng, reveals, draws):
        """Fixed evaluation stream, consuming draws even for unsupported decks."""
        source = self._get_canonical_rows()
        for start in range(0, self.n_input, batch):
            end = min(start + batch, self.n_input)
            ranks = rng.random((end - start, draws, 8))
            if self.positions is None:
                rows = source[start:end]
            else:
                lo, hi = self.positions.searchsorted([start, end])
                rows = source[lo:hi]
                ranks = ranks[self.positions[lo:hi] - start]
            if len(rows):
                yield self.masked(np.repeat(rows, draws, axis=0), ranks.reshape(-1, 8), 8 - reveals, _canonical=True)


def view_digest(view):
    """Bind recovery to observation identity and order even for identical compositions."""
    digest = hashlib.sha256(view.corpus.sha256.encode("ascii"))
    digest.update(np.ascontiguousarray(view.indices, dtype="<i8"))
    return digest.hexdigest()


def training_inputs(decks, validation, evo_mode, vocabulary, val_frac, seed, *, game_mode=False):
    if validation is None:
        # Direct model API. The experiment runner supplies its own fixed partitions.
        corpus = Corpus(decks)
        n = len(corpus.data)
        if not 0 < val_frac < 1 or n < 2:
            raise ValueError("need a validation fraction in (0, 1) and at least two valid decks")
        perm = np.random.default_rng(seed).permutation(n)
        cut = max(1, int(n * val_frac))
        decks, validation = DeckView(corpus, perm[cut:]), DeckView(corpus, perm[:cut])
    elif isinstance(decks, DeckView) and isinstance(validation, DeckView):
        if decks.corpus is validation.corpus:
            overlap = np.intersect1d(decks.indices, validation.indices).size
        else:
            def identities(view):
                rows = view.corpus.data[view.indices]
                return rows["identity"][rows["has_id"]]
            overlap = np.intersect1d(identities(decks), identities(validation)).size
        if overlap:
            raise ValueError("training and validation share observations")
    else:
        if isinstance(decks, DeckView) or isinstance(validation, DeckView):
            raise ValueError("use two DeckViews or two collections of original records")
        fit, holdout = Corpus(decks), Corpus(validation)
        if fit.overlap(holdout)["shared_ids"]:
            raise ValueError("training and validation share observations")
        decks = DeckView(fit, np.arange(len(fit.data)))
        validation = DeckView(holdout, np.arange(len(holdout.data)))
    train = PackedDecks(decks, evo_mode, vocabulary)
    val = PackedDecks(validation, evo_mode, vocabulary)
    counts = {"n_train_decks": train.n_input, "n_train_scored_decks": len(train.rows),
              "n_validation_decks": val.n_input, "n_validation_scored_decks": len(val.rows)}
    newest = max((view.corpus.newest_battle_time for view in (decks, validation)
                  if view.corpus.newest_battle_time is not None), default=None)
    counts["newest_battle_time"] = newest.isoformat().replace("+00:00", "Z") if newest else None
    counts["train_unsupported_tokens"] = sorted(train.unsupported)
    counts["validation_unsupported_tokens"] = sorted(val.unsupported)
    counts["train_target_ids"] = train.target_ids
    inputs = np.zeros(vocabulary.size + 1, dtype=bool)
    inputs[train.rows] = True
    if train.labels.extra is not None:
        inputs[train.labels.extra[train.target_ids]] = True
    counts["train_input_ids"] = np.flatnonzero(inputs[:-1]).tolist()
    if game_mode:
        train.attach_game_modes(decks)
        val.attach_game_modes(validation)
    for name, view in (("train", decks), ("validation", validation)):
        counts[f"{name}_sha256"] = view_digest(view)
    return train, val, counts
