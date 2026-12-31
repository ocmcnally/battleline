"""The rules of Battle Line, as functions over a flat state record.

This module is the only place the rules exist: the server, the bots and the training loop all
call it. ``docs/RULES.md`` maps each rule to the published rulebook.

A turn moves through phases::

    PLAY -> (REDEPLOY_TO | TRAITOR_TO | SCOUT_DRAW -> SCOUT_RETURN) -> DRAW -> next player

Every decision is one integer action. ``legal_mask`` lists what the player to move may do and
``apply`` performs it.
"""

from __future__ import annotations

import numpy as np

from ._jit import njit
from .cards import (
    ALEXANDER,
    DARIUS,
    DESERTER,
    FOG,
    MUD,
    N_CARDS,
    N_COLORS,
    N_TROOPS,
    NO_CARD,
    REDEPLOY,
    SCOUT,
    TRAITOR,
)
from .formations import best_strength, fill_pool

N_FLAGS = 9
HAND_SIZE = 7
MAX_SLOTS = 4

PLAY, REDEPLOY_TO, TRAITOR_TO, SCOUT_DRAW, SCOUT_RETURN, DRAW, OVER = range(7)
PHASES = ("play", "redeploy_to", "traitor_to", "scout_draw", "scout_return", "draw", "over")

NOBODY = -1
TIED_GAME = 2

STATE = np.dtype(
    [
        ("phase", "i1"),
        ("turn", "i1"),
        ("winner", "i1"),  # NOBODY while playing, TIED_GAME if neither side can ever win
        ("advanced", "i1"),  # Advanced Rule: Flags are claimed only at the start of a turn
        ("ply", "i2"),
        ("passes", "i1"),  # consecutive turns that changed nothing
        ("scout_left", "i1"),
        ("held", "i1"),  # card lifted by Redeploy or Traitor, waiting for its new slot
        ("held_from", "i1"),
        ("hand", "i1", (2, N_CARDS)),
        ("hand_n", "i1", (2,)),
        ("deck", "i1", (2, N_TROOPS)),  # 0 = Troops, 1 = Tactics; the top card is last
        ("deck_n", "i1", (2,)),
        ("known_top", "i1", (2, 2)),  # [player][deck]: cards on top that player put there
        ("side", "i1", (2, N_FLAGS, MAX_SLOTS)),
        ("side_n", "i1", (2, N_FLAGS)),
        ("fog", "i1", (N_FLAGS,)),  # player whose side the card lies on, or NOBODY
        ("mud", "i1", (N_FLAGS,)),
        ("claimed", "i1", (N_FLAGS,)),
        ("last_card", "i1", (N_FLAGS,)),  # who most recently added a card; loses ties
        ("discard", "i1", (N_CARDS,)),
        ("discard_side", "i1", (N_CARDS,)),
        ("discard_n", "i1"),
        ("tactics_played", "i1", (2,)),
        ("leader_played", "i1", (2,)),
    ],
    align=True,
)

# ── Action numbering ─────────────────────────────────────────────────────────

A_TROOP = 0  # card * 9 + flag
A_TACTIC = A_TROOP + N_TROOPS * N_FLAGS  # (Alexander .. Mud) * 9 + flag
A_SCOUT = A_TACTIC + 6 * N_FLAGS
A_REDEPLOY = A_SCOUT + 1  # flag * 6 + slot; slot 4 is Fog, slot 5 is Mud
A_DESERTER = A_REDEPLOY + N_FLAGS * 6
A_TRAITOR = A_DESERTER + N_FLAGS * 6  # flag * 4 + slot
A_PLACE = A_TRAITOR + N_FLAGS * MAX_SLOTS  # destination flag of a lifted card
A_DISCARD = A_PLACE + N_FLAGS
A_DECK = A_DISCARD + 1  # 0 = Troops, 1 = Tactics
A_RETURN = A_DECK + 2  # card
A_CLAIM = A_RETURN + N_CARDS  # flag
A_END = A_CLAIM + N_FLAGS  # pass, or finish the turn when there is nothing to draw
N_ACTIONS = A_END + 1

SLOT_FOG, SLOT_MUD = 4, 5


# ── Queries ──────────────────────────────────────────────────────────────────


@njit(cache=True)
def slots(s, flag):
    """Cards each side needs at this Flag."""
    return 4 if s.mud[flag] != NOBODY else 3


@njit(cache=True)
def is_open(s, player, flag):
    """Can ``player`` add a card here?"""
    return s.claimed[flag] == NOBODY and s.side_n[player, flag] < slots(s, flag)


@njit(cache=True)
def unseen_troops(s, available):
    """Mark every Troop card that is neither on the table nor discarded face up."""
    for c in range(N_TROOPS):
        available[c] = 1
    for p in range(2):
        for f in range(N_FLAGS):
            for i in range(s.side_n[p, f]):
                if s.side[p, f, i] < N_TROOPS:
                    available[s.side[p, f, i]] = 0
    for i in range(s.discard_n):
        if s.discard[i] < N_TROOPS:
            available[s.discard[i]] = 0
    if s.held >= 0 and s.held < N_TROOPS:
        available[s.held] = 0


@njit(cache=True)
def _proven(s, player, flag, colors, counts):
    size = slots(s, flag)
    other = 1 - player
    if s.claimed[flag] != NOBODY or s.side_n[player, flag] < size:
        return False
    fog = s.fog[flag] != NOBODY
    mine = best_strength(s.side[player, flag], s.side_n[player, flag], size, fog, colors, counts)
    theirs = best_strength(s.side[other, flag], s.side_n[other, flag], size, fog, colors, counts)
    if mine != theirs:
        return mine > theirs
    # Tied: whoever played, or would have to play, the last card loses the Flag.
    return s.side_n[other, flag] < size or s.last_card[flag] == other


@njit(cache=True)
def claimable(s, player, out):
    """Fill ``out[flag]`` with whether ``player`` can prove a claim from open information."""
    available = np.empty(N_TROOPS, dtype=np.int8)
    colors = np.empty(N_COLORS, dtype=np.int64)
    counts = np.empty(10, dtype=np.int64)
    unseen_troops(s, available)
    fill_pool(available, colors, counts)
    found = 0
    for f in range(N_FLAGS):
        out[f] = 1 if _proven(s, player, f, colors, counts) else 0
        found += out[f]
    return found


@njit(cache=True)
def may_play_tactics(s, player):
    return s.tactics_played[player] <= s.tactics_played[1 - player]


@njit(cache=True)
def _claims_allowed(s):
    return s.phase == PLAY or (s.phase == DRAW and not s.advanced)


@njit(cache=True)
def _can_draw(s):
    return s.hand_n[s.turn] < HAND_SIZE and s.deck_n[0] + s.deck_n[1] > 0


@njit(cache=True)
def legal_mask(s, mask):
    """Set ``mask[action]`` to 1 for every legal action, 0 otherwise. Returns how many."""
    mask[:] = 0
    if s.phase == OVER:
        return 0
    me = s.turn
    open_flags = np.empty(N_FLAGS, dtype=np.int8)
    n_open = 0
    for f in range(N_FLAGS):
        open_flags[f] = 1 if is_open(s, me, f) else 0
        n_open += open_flags[f]

    if s.phase == PLAY:
        troop_play = False
        if n_open:
            for c in range(N_TROOPS):
                if s.hand[me, c]:
                    troop_play = True
                    for f in range(N_FLAGS):
                        mask[A_TROOP + c * N_FLAGS + f] = open_flags[f]
        if not troop_play:
            mask[A_END] = 1
        if may_play_tactics(s, me):
            _legal_tactics(s, mask, open_flags, n_open)

    elif s.phase == REDEPLOY_TO:
        mask[A_DISCARD] = 1
        for f in range(N_FLAGS):
            if f != s.held_from:
                if s.held == FOG or s.held == MUD:
                    mask[A_PLACE + f] = 1 if s.claimed[f] == NOBODY else 0
                else:
                    mask[A_PLACE + f] = open_flags[f]

    elif s.phase == TRAITOR_TO:
        for f in range(N_FLAGS):
            mask[A_PLACE + f] = open_flags[f]

    elif s.phase == SCOUT_DRAW:
        for d in range(2):
            mask[A_DECK + d] = 1 if s.deck_n[d] > 0 else 0

    elif s.phase == SCOUT_RETURN:
        for c in range(N_CARDS):
            mask[A_RETURN + c] = s.hand[me, c]

    elif s.phase == DRAW:
        if _can_draw(s):
            for d in range(2):
                mask[A_DECK + d] = 1 if s.deck_n[d] > 0 else 0
        else:
            mask[A_END] = 1

    if _claims_allowed(s):
        claimable(s, me, mask[A_CLAIM : A_CLAIM + N_FLAGS])

    n = 0
    for a in range(N_ACTIONS):
        n += mask[a]
    return n


@njit(cache=True)
def _legal_tactics(s, mask, open_flags, n_open):
    me = s.turn
    opp = 1 - me
    for card in range(ALEXANDER, FOG):
        if not s.hand[me, card]:
            continue
        if card <= DARIUS and s.leader_played[me]:
            continue
        for f in range(N_FLAGS):
            mask[A_TACTIC + (card - N_TROOPS) * N_FLAGS + f] = open_flags[f]
    for card in (FOG, MUD):
        if s.hand[me, card]:
            for f in range(N_FLAGS):
                if s.claimed[f] == NOBODY:
                    mask[A_TACTIC + (card - N_TROOPS) * N_FLAGS + f] = 1
    if s.hand[me, SCOUT] and s.deck_n[0] + s.deck_n[1] >= 3:
        mask[A_SCOUT] = 1
    for f in range(N_FLAGS):
        if s.claimed[f] != NOBODY:
            continue
        if s.hand[me, REDEPLOY]:
            for i in range(s.side_n[me, f]):
                mask[A_REDEPLOY + f * 6 + i] = 1
            mask[A_REDEPLOY + f * 6 + SLOT_FOG] = 1 if s.fog[f] == me else 0
            mask[A_REDEPLOY + f * 6 + SLOT_MUD] = 1 if s.mud[f] == me else 0
        if s.hand[me, DESERTER]:
            for i in range(s.side_n[opp, f]):
                mask[A_DESERTER + f * 6 + i] = 1
            mask[A_DESERTER + f * 6 + SLOT_FOG] = 1 if s.fog[f] == opp else 0
            mask[A_DESERTER + f * 6 + SLOT_MUD] = 1 if s.mud[f] == opp else 0
        if s.hand[me, TRAITOR] and n_open:
            for i in range(s.side_n[opp, f]):
                if s.side[opp, f, i] < N_TROOPS:
                    mask[A_TRAITOR + f * MAX_SLOTS + i] = 1


# ── Transitions ──────────────────────────────────────────────────────────────


@njit(cache=True)
def _add_to_side(s, player, flag, card):
    s.side[player, flag, s.side_n[player, flag]] = card
    s.side_n[player, flag] += 1
    s.last_card[flag] = player


@njit(cache=True)
def _lift(s, player, flag, slot):
    """Take a card off the table and return it."""
    if slot == SLOT_FOG:
        s.fog[flag] = NOBODY
        return FOG
    if slot == SLOT_MUD:
        s.mud[flag] = NOBODY
        return MUD
    card = int(s.side[player, flag, slot])
    for i in range(slot, s.side_n[player, flag] - 1):
        s.side[player, flag, i] = s.side[player, flag, i + 1]
    s.side_n[player, flag] -= 1
    s.side[player, flag, s.side_n[player, flag]] = NO_CARD
    return card


@njit(cache=True)
def _discard(s, player, card):
    s.discard[s.discard_n] = card
    s.discard_side[s.discard_n] = player
    s.discard_n += 1


@njit(cache=True)
def _play_from_hand(s, card):
    me = s.turn
    s.hand[me, card] = 0
    s.hand_n[me] -= 1
    if card >= N_TROOPS:
        s.tactics_played[me] += 1


@njit(cache=True)
def _draw_from(s, deck):
    me = s.turn
    s.deck_n[deck] -= 1
    card = int(s.deck[deck, s.deck_n[deck]])
    s.deck[deck, s.deck_n[deck]] = NO_CARD
    s.hand[me, card] = 1
    s.hand_n[me] += 1
    for p in range(2):
        if s.known_top[p, deck] > 0:
            s.known_top[p, deck] -= 1


@njit(cache=True)
def _next_turn(s):
    s.turn = 1 - s.turn
    s.ply += 1
    s.phase = PLAY


@njit(cache=True)
def _to_draw(s):
    """Enter the end of the turn, skipping it when the player has nothing left to decide."""
    s.phase = DRAW
    if _can_draw(s):
        return
    if not s.advanced:
        found = np.empty(N_FLAGS, dtype=np.int8)
        if claimable(s, s.turn, found):
            return
    _next_turn(s)


@njit(cache=True)
def _has_won(s, player):
    total = 0
    run = 0
    for f in range(N_FLAGS):
        if s.claimed[f] == player:
            total += 1
            run += 1
            if run == 3:
                return True
        else:
            run = 0
    return total >= 5


@njit(cache=True)
def _deadlocked(s):
    """Both players just passed. Is passing all that either of them can ever do?

    Someone who passes while holding a Tactics card they may play has not ended the game.
    """
    mask = np.empty(N_ACTIONS, dtype=np.int8)
    stuck = True
    for _ in range(2):
        if _can_draw(s) or legal_mask(s, mask) > 1:
            stuck = False
        s.turn = 1 - s.turn
    return stuck


@njit(cache=True)
def apply(s, a):
    """Perform a legal action. The caller is responsible for checking legality."""
    me = s.turn
    opp = 1 - me

    if a >= A_CLAIM and a < A_END:
        s.claimed[a - A_CLAIM] = me
        s.passes = 0
        if _has_won(s, me):
            s.winner = me
            s.phase = OVER
        elif s.phase == DRAW and not _can_draw(s):
            _to_draw(s)
        return

    if a == A_END:
        if s.phase == PLAY:
            s.passes += 1
            if s.passes >= 2 and _deadlocked(s):
                s.winner = TIED_GAME
                s.phase = OVER
                return
            _to_draw(s)
        else:
            _next_turn(s)
        return

    s.passes = 0

    if a < A_TACTIC:
        card = a // N_FLAGS
        _play_from_hand(s, card)
        _add_to_side(s, me, a % N_FLAGS, card)
        _to_draw(s)

    elif a < A_SCOUT:
        card = N_TROOPS + (a - A_TACTIC) // N_FLAGS
        flag = (a - A_TACTIC) % N_FLAGS
        _play_from_hand(s, card)
        if card == FOG:
            s.fog[flag] = me
        elif card == MUD:
            s.mud[flag] = me
        else:
            if card <= DARIUS:
                s.leader_played[me] = 1
            _add_to_side(s, me, flag, card)
        _to_draw(s)

    elif a == A_SCOUT:
        _play_from_hand(s, SCOUT)
        _discard(s, me, SCOUT)
        s.scout_left = 3
        s.phase = SCOUT_DRAW

    elif a < A_DESERTER:
        _play_from_hand(s, REDEPLOY)
        _discard(s, me, REDEPLOY)
        s.held_from = (a - A_REDEPLOY) // 6
        s.held = _lift(s, me, s.held_from, (a - A_REDEPLOY) % 6)
        s.phase = REDEPLOY_TO

    elif a < A_TRAITOR:
        _play_from_hand(s, DESERTER)
        _discard(s, me, DESERTER)
        _discard(s, opp, _lift(s, opp, (a - A_DESERTER) // 6, (a - A_DESERTER) % 6))
        _to_draw(s)

    elif a < A_PLACE:
        _play_from_hand(s, TRAITOR)
        _discard(s, me, TRAITOR)
        s.held_from = (a - A_TRAITOR) // MAX_SLOTS
        s.held = _lift(s, opp, s.held_from, (a - A_TRAITOR) % MAX_SLOTS)
        s.phase = TRAITOR_TO

    elif a < A_DECK:
        card = int(s.held)
        flag = a - A_PLACE
        s.held = NO_CARD
        if a == A_DISCARD:
            _discard(s, me, card)
        elif card == FOG:
            s.fog[flag] = me
        elif card == MUD:
            s.mud[flag] = me
        else:
            _add_to_side(s, me, flag, card)
        _to_draw(s)

    elif a < A_RETURN:
        _draw_from(s, a - A_DECK)
        if s.phase == SCOUT_DRAW:
            s.scout_left -= 1
            if s.scout_left == 0:
                s.scout_left = 2
                s.phase = SCOUT_RETURN
        else:
            _next_turn(s)

    else:
        card = a - A_RETURN
        deck = 0 if card < N_TROOPS else 1
        s.hand[me, card] = 0
        s.hand_n[me] -= 1
        s.deck[deck, s.deck_n[deck]] = card
        s.deck_n[deck] += 1
        s.known_top[me, deck] += 1
        s.known_top[opp, deck] = 0
        s.scout_left -= 1
        if s.scout_left == 0:
            _to_draw(s)


@njit(cache=True)
def deal(s, order, first, advanced):
    """Set up a game. ``order`` is a shuffled 0-69 permutation; ``first`` plays first."""
    s.phase = PLAY
    s.turn = first
    s.winner = NOBODY
    s.advanced = advanced
    s.ply = 0
    s.passes = 0
    s.scout_left = 0
    s.held = NO_CARD
    s.held_from = -1
    s.hand[:] = 0
    s.hand_n[:] = HAND_SIZE
    s.deck[:] = NO_CARD
    s.deck_n[:] = 0
    s.known_top[:] = 0
    s.side[:] = NO_CARD
    s.side_n[:] = 0
    s.fog[:] = NOBODY
    s.mud[:] = NOBODY
    s.claimed[:] = NOBODY
    s.last_card[:] = NOBODY
    s.discard[:] = NO_CARD
    s.discard_side[:] = NOBODY
    s.discard_n = 0
    s.tactics_played[:] = 0
    s.leader_played[:] = 0
    dealt = 0
    for card in order:
        if card >= N_TROOPS:
            s.deck[1, s.deck_n[1]] = card
            s.deck_n[1] += 1
        elif dealt < 2 * HAND_SIZE:
            s.hand[dealt % 2, card] = 1
            dealt += 1
        else:
            s.deck[0, s.deck_n[0]] = card
            s.deck_n[0] += 1


def new_states(n: int) -> np.recarray:
    """``n`` blank state records. Call ``deal`` on each before use."""
    return np.zeros(n, dtype=STATE).view(np.recarray)
