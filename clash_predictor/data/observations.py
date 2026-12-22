"""Source observations and their projection into training rows."""

import json
from collections import Counter

from clash_predictor.data.catalogue import valid_id
from clash_predictor.vocab import PINNED_MAPPING, strip_evo, variant_token


SOURCE_SCHEMA = "clash-royale-observation-v1"


def canonical_source_line(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True).encode("ascii") + b"\n"


def _items(payload, reason):
    if not isinstance(payload, list):
        raise ValueError(reason)
    items = []
    for entry in payload:
        if not isinstance(entry, dict):
            raise ValueError(reason)
        item = {**dict.fromkeys(("id", "name", "level", "evolutionLevel")), **entry}
        identity, name = item["id"], item["name"]
        if ((identity is not None and not valid_id(identity))
                or (name is not None and (not isinstance(name, str) or not name.strip()))
                or (identity is None and name is None)):
            raise ValueError(reason)
        items.append(item)
    return items


def _optional_object(value, reason):
    if value is not None and not isinstance(value, dict):
        raise ValueError(reason)
    return {**dict.fromkeys(("id", "name")), **(value or {})}


def _participant(payload, tag):
    fields = ("name", "startingTrophies", "trophyChange", "league", "leagueNumber", "crowns")
    clan = payload.get("clan")
    clan = {"tag": clan.get("tag"), "name": clan.get("name")} if isinstance(clan, dict) else None
    return {"tag": tag, **{field: payload.get(field) for field in fields}, "clan": clan}


def _result(player, opponent):
    crowns, opposing_crowns = player.get("crowns"), opponent.get("crowns")
    if type(crowns) is not int or type(opposing_crowns) is not int:
        return None
    if crowns == opposing_crowns:
        return "draw"
    return "win" if crowns > opposing_crowns else "loss"


def build_observation(battle, observation_id, player_tag, opponent_tag, battle_time, collected_at,
                      log=None, side="opponent"):
    """One player's deck in a battle; ``side`` says whether they own the fetched log."""
    player, opponent = battle["opponent"][0], battle["team"][0]
    if side == "owner":
        player, opponent = opponent, player
    arena = _optional_object(battle.get("arena"), "malformed_arena")
    if arena["name"] is not None and not isinstance(arena["name"], str):
        raise ValueError("malformed_arena")
    cards = _items(player.get("cards"), "malformed_cards")
    if len(cards) != 8:
        raise ValueError("malformed_cards")
    support = player.get("supportCards")
    return {
        "id": observation_id,
        "battle_time": battle_time,
        "collected_at": collected_at,
        "battle_type": battle["type"],
        "game_mode": _optional_object(battle.get("gameMode"), "malformed_game_mode"),
        "deck_selection": battle["deckSelection"],
        "arena": arena,
        "player": _participant(player, player_tag),
        "opponent": _participant(opponent, opponent_tag),
        "league": battle.get("league"),
        "league_number": battle.get("leagueNumber"),
        "result": _result(player, opponent),
        "reported_result": battle.get("result"),
        "cards": cards,
        "support_cards": _items(support, "malformed_support") if support is not None else None,
        # The fetched log this battle came from: how many battles it held and the
        # times they spanned, so inclusion in a log can be modelled later. ``side``
        # is "owner" for the log owner's own deck, else "opponent".
        **({"log": {**log, "side": side}} if log is not None else {}),
    }


def _unfamiliar_variant(item, catalogue_entry):
    level = item["evolutionLevel"]
    if level is not None:
        if type(level) is not int or level < 0:
            return True
        if level > 0 and catalogue_entry and level > catalogue_entry.get("maxEvolutionLevel", 0):
            return True
    # Keep all item fields and flag variant types the projection cannot interpret.
    return any(
        value not in (None, False, 0, "", [], {})
        for field, value in item.items()
        if field not in {"evolutionLevel", "maxEvolutionLevel"}
        and any(part in field.lower() for part in ("variant", "evolution", "hero"))
    )


def legacy_deck(identity, arena, mode, cards, support):
    tokens = []
    for item in cards:
        name, level = item.get("name"), item.get("evolutionLevel")
        if level is not None and (type(level) is not int or level < 0):
            raise ValueError("unsupported evolution level")
        tokens.append(f"Evo {name}" if level and name else name)
    return {"id": identity, "arena": arena, "mode": mode, "cards": tokens,
            "tower_troop": support[0].get("name") if support else None}


def project_observations(observations, snapshot, mapping=PINNED_MAPPING, *, variant_policy="legacy",
                         names="observed", unsupported=None, ignore_levels=False):
    """Return projected rows, one exclusion per omitted row, and item-level counts."""
    decks, excluded, coverage = [], Counter(), Counter()
    entries = snapshot["entries"] if snapshot else {}
    legal = {"cards": set(mapping["playable_tokens"]), "towers": set(mapping["tower_troops"])}
    for observation in observations:
        try:
            cards = _items(observation["cards"], "malformed_cards")
            support = observation["support_cards"]
            towers = [] if support is None else _items(support, "malformed_support")
            identity = observation["id"]
            arena = observation["arena"]["name"]
            mode = observation["game_mode"]["name"]
            if (not isinstance(identity, str) or not identity.strip()
                    or any(name is not None and not isinstance(name, str) for name in (arena, mode))):
                raise ValueError("invalid observation metadata")
        except (KeyError, TypeError, ValueError):
            excluded["malformed_observation"] += 1
            continue

        tokens = {"cards": [], "towers": []}
        invalid_role = unsupported_variant = False
        for role, other, items in (("cards", "towers", cards), ("towers", "cards", towers)):
            for item in items:
                card_id = item["id"]
                entry = entries.get(role, {}).get(str(card_id))
                if card_id is None:
                    coverage["missing_ids"] += 1
                elif not snapshot:
                    coverage["unchecked_ids"] += 1
                elif entry is None:
                    coverage[f"unknown_{role}"] += 1
                name = item["name"]
                if entry and (names == "catalogue" or name is None):
                    name = entry["name"]
                if name is None:
                    coverage[f"unresolved_{role}"] += 1
                invalid_role |= (name in legal[other]
                                 or (entry is None and str(card_id) in entries.get(other, {})))
                level = item["evolutionLevel"]
                evolved = type(level) is int and level > 0
                unfamiliar = _unfamiliar_variant(item, entry) or (role == "towers" and evolved)
                if unfamiliar:
                    coverage["unfamiliar_variants"] += 1
                unsupported_variant |= (
                    (level is not None and (type(level) is not int or level < 0))
                    or (role == "towers" and evolved)
                    or (variant_policy != "legacy" and unfamiliar)
                )
                if role == "cards" and evolved and name and variant_policy != "base" and not ignore_levels:
                    name = variant_token(name, level if variant_policy == "levels" else 1)
                tokens[role].append(name)

        if not towers:
            excluded["missing_support"] += 1
        elif len(towers) != 1:
            excluded["invalid_support"] += 1
        elif invalid_role:
            excluded["invalid_role"] += 1
        elif unsupported_variant:
            excluded["unsupported_variant"] += 1
        elif any(token is None for group in tokens.values() for token in group):
            excluded["unresolved_entry"] += 1
        elif any(not set(group) <= legal[role] for role, group in tokens.items()):
            excluded["unsupported_tokens"] += 1
            if unsupported is not None:
                for role, group in tokens.items():
                    unsupported.update(set(group) - legal[role])
        else:
            card_ids = [card["id"] for card in cards if card["id"] is not None]
            if (len(cards) != 8 or len({strip_evo(token) for token in tokens["cards"]}) != 8
                    or len(set(card_ids)) != len(card_ids)):
                excluded["invalid_deck"] += 1
            else:
                decks.append({"id": identity, "arena": arena, "mode": mode,
                              "type": observation.get("battle_type"),
                              "cards": tokens["cards"], "tower_troop": tokens["towers"][0]})
    return decks, dict(excluded), dict(coverage)
