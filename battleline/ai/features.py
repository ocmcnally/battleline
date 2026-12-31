"""What the policy network sees.

The encoding is built around two symmetries of the game. Colors are interchangeable, so nothing
here names a color: cards are described by how they fit with the hand, the table and the unseen
cards. Flags are interchangeable apart from adjacency, so every Flag gets the same description
and the network reuses one encoder for all nine.

Each legal action is described by the Flag as it would look *after* the action. The network
therefore compares outcomes, and never has to learn how formations work from raw card ids.

Only information available to ``me`` is used.
"""

from __future__ import annotations

import numpy as np

from .. import engine as e
from .._jit import njit
from ..cards import CAVALRY, FOG, MUD, N_CARDS, N_TACTICS, N_TROOPS, SHIELD
from ..formations import _run_missing, best_strength, popcount

N_FLAG = 53
N_GLOBAL = 50
N_CARD = 17
N_KINDS = 16
N_ACTION = N_KINDS + N_CARD + N_FLAG
MAX_ACTIONS = 220

PATIENCE = 4  # passes in a row, both players counted, before a bot must do something else

OPEN, UNSEEN, HAND = 0, 1, 2  # card pools: not on the table / not visible to me / my hand

(
    K_TROOP, K_LEADER, K_CAVALRY, K_SHIELD, K_FOG, K_MUD, K_SCOUT, K_REDEPLOY,
    K_DESERTER, K_TRAITOR, K_PLACE, K_DISCARD, K_DRAW_TROOP, K_DRAW_TACTIC, K_RETURN, K_END,
) = range(N_KINDS)  # fmt: skip


@njit(cache=True)
def fill_pools(s, me, colors, counts):
    available = np.empty(N_TROOPS, dtype=np.int8)
    e.unseen_troops(s, available)
    colors[:] = 0
    counts[:] = 0
    for card in range(N_TROOPS):
        if not available[card]:
            continue
        c, v = card // 10, card % 10
        colors[OPEN, c] |= 1 << v
        counts[OPEN, v] += 1
        pool = HAND if s.hand[me, card] else UNSEEN
        colors[pool, c] |= 1 << v
        counts[pool, v] += 1


@njit(cache=True)
def _put_strength(out, at, value):
    """One-hot category (0 = cannot be completed) and the total."""
    if value < 0:
        out[at] = 1.0
    else:
        out[at + value // 64] = 1.0
        out[at + 6] = (value % 64) / 30.0


@njit(cache=True)
def _paths(cards, n, size, colors, counts, hand_colors, hand_counts, out, at):
    """For each scoring category: how much of it the hand covers, and how many outs remain."""
    values = 0
    color = -1
    same = 0
    repeated = False
    leader = cavalry = shield = False
    for i in range(n):
        card = int(cards[i])
        if card < N_TROOPS:
            v = card % 10
            c = card // 10
            if values >> v & 1:
                repeated = True
            values |= 1 << v
            color = c if color == -1 or color == c else -2
            same = v + 1 if same == 0 or same == v + 1 else -1
        elif card == CAVALRY:
            cavalry = True
        elif card == SHIELD:
            shield = True
        else:
            leader = True
    need = size - n

    any_value = 0
    any_hand = 0
    for v in range(10):
        if counts[v] > 0:
            any_value |= 1 << v
        if hand_counts[v] > 0:
            any_hand |= 1 << v

    wedge_cover = wedge_outs = line_cover = line_outs = 0
    if not repeated:
        for c in range(6):
            if color == -2 or (color >= 0 and c != color):
                continue
            union = 0
            for lo in range(11 - size):
                run = ((1 << size) - 1) << lo
                missing = _run_missing(values, run, colors[c], leader, cavalry, shield)
                if missing > 0:
                    union |= missing
                    wedge_cover = max(wedge_cover, popcount(missing & hand_colors[c]))
            wedge_outs = max(wedge_outs, popcount(union))
        union = 0
        for lo in range(11 - size):
            run = ((1 << size) - 1) << lo
            missing = _run_missing(values, run, any_value, leader, cavalry, shield)
            if missing > 0:
                union |= missing
                line_cover = max(line_cover, popcount(missing & any_hand))
        for v in range(10):
            if union >> v & 1:
                line_outs += counts[v]

    phalanx_cover = phalanx_outs = 0
    if same >= 0:
        for v in range(1, 11):
            if (same > 0 and v != same) or (cavalry and v != 8) or (shield and v > 3):
                continue
            if counts[v - 1] >= need:
                phalanx_cover = max(phalanx_cover, min(need, hand_counts[v - 1]))
                phalanx_outs = max(phalanx_outs, counts[v - 1])

    color_cover = color_outs = 0
    if color != -2:
        for c in range(6):
            if color >= 0 and c != color:
                continue
            outs = popcount(colors[c])
            if outs >= need:
                color_outs = max(color_outs, outs)
                color_cover = max(color_cover, min(need, popcount(hand_colors[c])))

    out[at] = wedge_cover / need
    out[at + 1] = phalanx_cover / need
    out[at + 2] = color_cover / need
    out[at + 3] = line_cover / need
    out[at + 4] = wedge_outs / 6.0
    out[at + 5] = phalanx_outs / 6.0
    out[at + 6] = color_outs / 10.0
    out[at + 7] = line_outs / 20.0


@njit(cache=True)
def _completes_line(s, player, f):
    """Would claiming ``f`` give ``player`` three adjacent Flags? Counts the run it would make."""
    run = 1
    i = f - 1
    while i >= 0 and s.claimed[i] == player:
        run += 1
        i -= 1
    i = f + 1
    while i < e.N_FLAGS and s.claimed[i] == player:
        run += 1
        i += 1
    return run


@njit(cache=True)
def flag_features(s, me, f, colors, counts, out):
    out[:] = 0.0
    opp = 1 - me
    out[52] = abs(f - 4) / 4.0
    if s.claimed[f] != e.NOBODY:
        out[1 if s.claimed[f] == me else 2] = 1.0
        return
    out[0] = 1.0
    size = e.slots(s, f)
    fog = s.fog[f] != e.NOBODY
    out[3] = 1.0 if fog else 0.0
    out[4] = size - 3.0
    mine, theirs = s.side[me, f], s.side[opp, f]
    n, m = s.side_n[me, f], s.side_n[opp, f]

    best = best_strength(mine, n, size, fog, colors[OPEN], counts[OPEN])
    ready = best_strength(mine, n, size, fog, colors[HAND], counts[HAND])
    threat = best_strength(theirs, m, size, fog, colors[UNSEEN], counts[UNSEEN])
    proof = best_strength(theirs, m, size, fog, colors[OPEN], counts[OPEN])

    out[5] = n / 4.0
    out[6] = max(size - n, 0) / 4.0
    _put_strength(out, 7, best)
    _put_strength(out, 14, ready)
    if not fog and n < size:
        _paths(mine, n, size, colors[OPEN], counts[OPEN], colors[HAND], counts[HAND], out, 21)
    out[29] = m / 4.0
    out[30] = max(size - m, 0) / 4.0
    _put_strength(out, 31, threat)
    if not fog and m < size:
        # Here "cover" means that my hand is holding cards they need.
        _paths(theirs, m, size, colors[OPEN], counts[OPEN], colors[HAND], counts[HAND], out, 38)

    first = n >= size and (m < size or s.last_card[f] == opp)
    second = m >= size and (n < size or s.last_card[f] == me)
    if n >= size and (best > proof or (best == proof and first)):
        out[46] = 1.0
    if m >= size and (threat > best or (threat == best and second)):
        out[47] = 1.0
    out[48] = 1.0 if best > threat or (best == threat and first) else 0.0
    out[49] = 1.0 if ready > threat or (ready == threat and ready >= 0 and not second) else 0.0
    out[50] = min(_completes_line(s, me, f), 3) / 3.0
    out[51] = min(_completes_line(s, opp, f), 3) / 3.0


@njit(cache=True)
def global_features(s, me, out):
    out[:] = 0.0
    opp = 1 - me
    out[s.phase] = 1.0
    out[6] = s.advanced
    out[7] = s.deck_n[0] / 46.0
    out[8] = s.deck_n[1] / 10.0
    out[9] = s.scout_left / 3.0
    held_tactics = 0
    for t in range(N_TACTICS):
        out[10 + t] = s.hand[me, N_TROOPS + t]
        held_tactics += s.hand[me, N_TROOPS + t]
    for i in range(s.discard_n):
        if s.discard[i] >= N_TROOPS:
            out[20 + s.discard[i] - N_TROOPS] = 1.0
    mine = theirs = 0
    for f in range(e.N_FLAGS):
        for p in range(2):
            for i in range(s.side_n[p, f]):
                if s.side[p, f, i] >= N_TROOPS:
                    out[20 + s.side[p, f, i] - N_TROOPS] = 1.0
        if s.fog[f] != e.NOBODY:
            out[20 + FOG - N_TROOPS] = 1.0
        if s.mud[f] != e.NOBODY:
            out[20 + MUD - N_TROOPS] = 1.0
        mine += s.claimed[f] == me
        theirs += s.claimed[f] == opp
    opp_tactics = 0
    for t in range(N_TACTICS):
        opp_tactics += s.hand[opp, N_TROOPS + t]  # public: the two card backs differ
    out[30] = held_tactics / 4.0
    out[31] = opp_tactics / 4.0
    out[32] = s.hand_n[me] / 9.0
    out[33] = s.hand_n[opp] / 7.0
    out[34] = s.tactics_played[me] / 5.0
    out[35] = s.tactics_played[opp] / 5.0
    out[36] = 1.0 if e.may_play_tactics(s, me) else 0.0
    out[37] = 1.0 if e.may_play_tactics(s, opp) else 0.0
    out[38] = s.leader_played[me]
    out[39] = s.leader_played[opp]
    out[40] = mine / 5.0
    out[41] = theirs / 5.0
    for d in range(2):
        out[42 + d] = min(s.known_top[me, d], 2) / 2.0
        out[44 + d] = min(s.known_top[opp, d], 2) / 2.0
    total = 0
    for c in range(N_TROOPS):
        if s.hand[me, c]:
            total += c % 10 + 1
    out[46] = total / 50.0
    out[47] = min(s.ply, 60) / 60.0
    out[48] = 1.0 if s.held >= N_TROOPS else 0.0
    out[49] = (s.held % 10 + 1) / 10.0 if s.held >= 0 and s.held < N_TROOPS else 0.0


@njit(cache=True)
def card_features(card, colors, counts, out):
    """How a card relates to my hand and to the cards I have not seen."""
    if card >= N_TROOPS:
        out[card - N_TROOPS] = 1.0
        return
    c, v = card // 10, card % 10
    near = 0
    for d in (-2, -1, 1, 2):
        if 0 <= v + d < 10:
            near |= 1 << (v + d)
    out[10] = 1.0
    out[11] = (v + 1) / 10.0
    out[12] = counts[HAND, v] / 3.0
    out[13] = popcount(colors[HAND, c]) / 5.0
    out[14] = popcount(colors[HAND, c] & near) / 4.0
    out[15] = counts[UNSEEN, v] / 6.0
    out[16] = popcount(colors[UNSEEN, c] & near) / 4.0


@njit(cache=True)
def decode(s, a):
    """``(kind, card, flag)`` for an action; -1 where the action has none."""
    me, opp = s.turn, 1 - s.turn
    if a < e.A_TACTIC:
        return K_TROOP, a // 9, a % 9
    if a < e.A_SCOUT:
        t = (a - e.A_TACTIC) // 9
        return max(t, 1), N_TROOPS + t, (a - e.A_TACTIC) % 9
    if a == e.A_SCOUT:
        return K_SCOUT, -1, -1
    if a < e.A_TRAITOR:
        mine = a < e.A_DESERTER
        base = e.A_REDEPLOY if mine else e.A_DESERTER
        flag, slot = (a - base) // 6, (a - base) % 6
        if slot >= 4:
            card = FOG if slot == e.SLOT_FOG else MUD
        else:
            card = s.side[me if mine else opp, flag, slot]
        return (K_REDEPLOY if mine else K_DESERTER), int(card), flag
    if a < e.A_PLACE:
        flag, slot = (a - e.A_TRAITOR) // 4, (a - e.A_TRAITOR) % 4
        return K_TRAITOR, int(s.side[opp, flag, slot]), flag
    if a < e.A_DISCARD:
        return K_PLACE, int(s.held), a - e.A_PLACE
    if a == e.A_DISCARD:
        return K_DISCARD, int(s.held), int(s.held_from)
    if a < e.A_RETURN:
        deck = a - e.A_DECK
        # A card I put back with Scout is still known to me when I draw it.
        known = s.known_top[me, deck] > 0
        card = int(s.deck[deck, s.deck_n[deck] - 1]) if known else -1
        return K_DRAW_TROOP + deck, card, -1
    if a < e.A_CLAIM:
        return K_RETURN, a - e.A_RETURN, -1
    return K_END, -1, -1


@njit(cache=True)
def observe(s, me, globals_out, flags_out):
    """Encode the table from ``me``'s side."""
    colors = np.empty((3, 6), dtype=np.int64)
    counts = np.empty((3, 10), dtype=np.int64)
    fill_pools(s, me, colors, counts)
    global_features(s, me, globals_out)
    for f in range(e.N_FLAGS):
        flag_features(s, me, f, colors, counts, flags_out[f])


@njit(cache=True)
def encode_actions(s, scratch, ids, feats, flags, cards):
    """Describe the legal actions a bot may choose from. Returns the count.

    Two kinds are left out. Claims, because bots always make them. And passing, once both players
    have done so twice in a row and something else is possible: two players who keep passing by
    choice would never finish.

    ``scratch`` is a one-element state array used to look one step ahead.
    """
    me = s.turn
    mask = np.empty(e.N_ACTIONS, dtype=np.int8)
    e.legal_mask(s, mask)
    colors = np.empty((3, 6), dtype=np.int64)
    counts = np.empty((3, 10), dtype=np.int64)
    after_colors = np.empty((3, 6), dtype=np.int64)
    after_counts = np.empty((3, 10), dtype=np.int64)
    fill_pools(s, me, colors, counts)
    mask[e.A_CLAIM : e.A_END] = 0
    if s.phase == e.PLAY and s.passes >= PATIENCE and mask.sum() > 1:
        mask[e.A_END] = 0
    n = 0
    for a in range(e.N_ACTIONS):
        if not mask[a] or n == MAX_ACTIONS:
            continue
        kind, card, flag = decode(s, a)
        row = feats[n]
        row[:] = 0.0
        row[kind] = 1.0
        if card >= 0:
            card_features(card, colors, counts, row[N_KINDS : N_KINDS + N_CARD])
        if flag >= 0:
            scratch[0] = s
            t = scratch[0]
            e.apply(t, a)
            fill_pools(t, me, after_colors, after_counts)
            flag_features(t, me, flag, after_colors, after_counts, row[N_KINDS + N_CARD :])
        ids[n] = a
        flags[n] = flag
        cards[n] = card if card >= 0 else N_CARDS
        n += 1
    return n


@njit(cache=True)
def auto_claim(s):
    """Claim everything provable. Holding back a claim only gives the opponent chances."""
    found = np.empty(e.N_FLAGS, dtype=np.int8)
    while s.phase == e.PLAY or (s.phase == e.DRAW and not s.advanced):
        if not e.claimable(s, s.turn, found):
            return
        for f in range(e.N_FLAGS):
            if found[f]:
                e.apply(s, e.A_CLAIM + f)
                break
