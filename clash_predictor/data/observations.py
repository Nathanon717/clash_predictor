"""Source observations and their projection into the pinned training vocabulary."""

from collections import Counter

from clash_predictor.data.catalogue import valid_id
from clash_predictor.data.dataset import is_valid_deck
from clash_predictor.vocab import all_tower_troops, playable_tokens


SOURCE_SCHEMA = "clash-royale-observation-v1"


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
    fields = ("startingTrophies", "trophyChange", "league", "leagueNumber", "crowns")
    return {"tag": tag, **{field: payload.get(field) for field in fields}}


def _result(player, opponent):
    crowns, opposing_crowns = player.get("crowns"), opponent.get("crowns")
    if type(crowns) is not int or type(opposing_crowns) is not int:
        return None
    if crowns == opposing_crowns:
        return "draw"
    return "win" if crowns > opposing_crowns else "loss"


def build_observation(battle, observation_id, player_tag, opponent_tag, battle_time, collected_at):
    player, opponent = battle["opponent"][0], battle["team"][0]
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


def project_observations(observations, snapshot):
    """Return compatible rows, projection exclusions and item-level coverage counts."""
    decks, excluded, coverage = [], Counter(), Counter()
    entries = snapshot["entries"] if snapshot else {}
    for observation in observations:
        for role, items in (("cards", observation["cards"]),
                            ("towers", observation["support_cards"] or [])):
            for item in items:
                identity = item["id"]
                entry = entries.get(role, {}).get(str(identity))
                if identity is None:
                    coverage["missing_ids"] += 1
                elif not snapshot:
                    coverage["unchecked_ids"] += 1
                elif entry is None:
                    coverage[f"unknown_{role}"] += 1
                if _unfamiliar_variant(item, entry):
                    coverage["unfamiliar_variants"] += 1

        support = observation["support_cards"]
        if not support:
            excluded["missing_support"] += 1
            continue
        try:
            deck = legacy_deck(observation["id"], observation["arena"]["name"],
                               observation["game_mode"]["name"], observation["cards"], support)
        except ValueError:
            excluded["unsupported_variant"] += 1
            continue
        if (deck["tower_troop"] not in all_tower_troops
                or any(card not in playable_tokens for card in deck["cards"])):
            excluded["unsupported_tokens"] += 1
        elif not is_valid_deck(deck):
            excluded["invalid_deck"] += 1
        else:
            decks.append(deck)
    return decks, dict(excluded), dict(coverage)
