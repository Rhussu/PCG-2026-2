import copy
import json
import re

import pytest
import textworld
from textworld import EnvInfos
from textworld.challenges import coin_collector, treasure_hunter

from abm.model import OPPOSITE, ABMError, ABMModel, normalize_name


def explored() -> ABMModel:
    """Kitchen --east--> Bedchamber --south--> Bar, con el jugador en Bedchamber."""
    model = ABMModel()
    model.move_player("Kitchen")
    model.move_player("Bedchamber", "east")
    model.move_player("Bar", "south")
    model.move_player("Bedchamber", "north")
    return model


def rejected(model: ABMModel, call, *args, match: str, **kwargs) -> None:
    """La escritura se rechaza con ese mensaje y no cambia nada del modelo."""
    before = copy.deepcopy(model.to_dict())
    with pytest.raises(ABMError, match=match):
        call(*args, **kwargs)
    assert model.to_dict() == before


@pytest.mark.parametrize("raw, key", [
    ("Kitchen", "kitchen"), ("  the   Brass Key ", "brass key"), ("a safe", "safe"), ("The", "the"), ("", ""),
])
def test_normalize_name(raw, key):
    assert normalize_name(raw) == key


# ---------- Jugador y salas (R7) ----------

def test_first_move_sets_the_initial_position_without_direction():
    model = ABMModel()
    model.move_player("Kitchen")
    assert model.to_dict()["player_room"] == "Kitchen"


def test_without_a_known_position_a_move_only_sets_it():
    model = ABMModel()
    model.move_player("Kitchen", "north")
    assert model.to_dict()["player_room"] == "Kitchen"
    assert model.stats()["exits"] == 0


def test_without_a_known_position_set_exit_creates_the_room():
    model = ABMModel()
    model.set_exit("Shower", "north")
    model.set_exit("Bar", "west", "Attic")
    assert model.stats()["rooms"] == 3
    assert model.to_dict()["player_room"] is None
    model.move_player("Shower")
    assert model.to_dict()["player_room"] == "Shower"


def test_rejected_exit_without_a_known_position_creates_nothing():
    model = ABMModel()
    model.set_exit("Bar", "west", "Attic")
    rejected(model, model.set_exit, "Shower", "west", "Attic", match="already leads east to Bar")
    assert model.stats()["rooms"] == 2


def test_changing_rooms_without_direction_is_rejected():
    model = explored()
    rejected(model, model.move_player, "Kitchen", match="which direction")


def test_declaring_the_current_room_again_changes_nothing():
    model = explored()
    assert "Nothing changed" in model.move_player("bedchamber")


def test_moving_to_the_current_room_with_direction_is_rejected():
    model = explored()
    rejected(model, model.move_player, "Bedchamber", "north", match="already in")


def test_room_names_ignore_case_and_articles():
    model = ABMModel()
    model.move_player("Kitchen")
    model.move_player("the kitchen")
    assert model.stats()["rooms"] == 1
    assert model.to_dict()["rooms"][0]["name"] == "Kitchen"


@pytest.mark.parametrize("call, args", [
    ("move_player", ("",)),
    ("place_object", ("  ", "Bar")),
])
def test_empty_names_are_rejected(call, args):
    model = explored()
    rejected(model, getattr(model, call), *args, match="empty")


def test_unknown_direction_is_rejected():
    model = explored()
    rejected(model, model.move_player, "Attic", "up", match="Unknown direction")
    rejected(model, model.set_exit, "Bar", "northeast", match="Unknown direction")


# ---------- Salidas bidireccionales (R1) ----------

def test_a_move_connects_both_ways():
    model = ABMModel()
    model.move_player("Kitchen")
    model.move_player("Bar", "south")
    rooms = {room["name"]: room["exits"] for room in model.to_dict()["rooms"]}
    assert rooms == {"Kitchen": {"south": "Bar"}, "Bar": {"north": "Kitchen"}}


def test_register_exit_connects_both_ways_and_creates_the_target():
    model = explored()
    model.set_exit("Bar", "east", "Attic")
    rooms = {room["name"]: room["exits"] for room in model.to_dict()["rooms"]}
    assert rooms["Attic"] == {"west": "Bar"}


def test_exit_already_leading_elsewhere_is_rejected():
    model = explored()
    rejected(model, model.set_exit, "Kitchen", "east", "Attic", match="already leads east to Bedchamber")
    rejected(model, model.move_player, "Attic", "south", match="already leads south to Bar")


def test_way_back_already_leading_elsewhere_is_rejected():
    model = explored()
    # Bar ya tiene al norte a Bedchamber, así que no puede estar al sur de Kitchen
    rejected(model, model.set_exit, "Kitchen", "south", "Bar", match="already leads north to Bedchamber")


def test_room_cannot_lead_to_itself():
    model = explored()
    rejected(model, model.set_exit, "Bar", "east", "bar", match="itself")


def test_registering_a_known_connection_again_is_harmless():
    model = explored()
    before = model.stats()
    model.set_exit("Kitchen", "east", "Bedchamber")
    assert model.stats() == before


def test_register_exit_needs_a_known_room():
    model = explored()
    rejected(model, model.set_exit, "Attic", "east", match="Unknown room")


def test_unexplored_exit_is_replaced_on_arrival():
    model = ABMModel()
    model.move_player("Kitchen")
    model.set_exit("Kitchen", "north")
    assert "Kitchen: north" in model.lookup()
    model.move_player("Attic", "north")
    assert model.lookup() == "No unexplored exits known."


def test_reverse_unexplored_exit_is_also_resolved():
    model = ABMModel()
    model.move_player("Kitchen")
    model.set_exit("Kitchen", "north", "Attic")
    model.set_exit("Attic", "south")
    assert model.lookup() == "No unexplored exits known."


def test_unexplored_exit_does_not_erase_a_known_target():
    model = explored()
    assert "Nothing changed" in model.set_exit("Kitchen", "east")
    assert model.lookup() == "No unexplored exits known."


def test_remove_exit_allows_correcting_a_mistake():
    model = explored()
    model.set_exit("Kitchen", "east", remove=True)
    rooms = {room["name"]: room["exits"] for room in model.to_dict()["rooms"]}
    assert "east" not in rooms["Kitchen"] and "west" not in rooms["Bedchamber"]
    model.set_exit("Kitchen", "east", "Attic")
    rooms = {room["name"]: room["exits"] for room in model.to_dict()["rooms"]}
    assert rooms["Kitchen"]["east"] == "Attic"


def test_remove_exit_also_removes_an_unexplored_mark():
    model = explored()
    model.set_exit("Bar", "east")
    model.set_exit("Bar", "east", remove=True)
    assert model.lookup() == "No unexplored exits known."


def test_remove_exit_that_does_not_exist_is_rejected():
    model = explored()
    rejected(model, model.set_exit, "Bar", "east", remove=True, match="no exit east")


# ---------- Objetos (R2, R3, R4) ----------

def test_object_has_one_location_only():
    model = explored()
    model.place_object("safe", "Bar", kind="container")
    assert "moved" in model.place_object("Safe", "Kitchen")
    assert model.stats()["objects"] == 1
    assert "safe" in model.lookup("Kitchen") and "safe" not in model.lookup("Bar")


def test_registering_the_same_object_again_is_harmless():
    model = explored()
    model.place_object("safe", "Bar")
    assert "Nothing changed" in model.place_object("the safe", "bar")


def test_kind_can_be_corrected_unless_it_holds_objects():
    model = explored()
    model.place_object("safe", "Bar")
    model.place_object("safe", "Bar", kind="container")
    model.place_object("key", "safe")
    rejected(model, model.place_object, "safe", "Bar", kind="item", match="holds objects")


def test_unknown_kind_and_location_are_rejected():
    model = explored()
    rejected(model, model.place_object, "safe", "Bar", kind="furniture", match="Unknown kind")
    rejected(model, model.place_object, "safe", "floor", match="Unknown location")


def test_inventory_is_a_reserved_name():
    model = explored()
    rejected(model, model.place_object, "Inventory", "Bar", match="reserved")


def test_carried_object_travels_with_the_player():
    model = explored()
    model.place_object("key", "Bedchamber")
    model.place_object("key", "inventory")
    assert model.lookup("key") == "key -> your inventory -> you are in Bedchamber"
    model.move_player("Kitchen", "west")
    assert model.lookup("key") == "key -> your inventory -> you are in Kitchen"
    assert "key" not in model.lookup("Bedchamber")
    model.place_object("key", "Kitchen")
    assert model.lookup("key") == "key -> Kitchen"


def test_objects_only_go_in_containers_or_supporters():
    model = explored()
    model.place_object("apple", "Bar")
    rejected(model, model.place_object, "key", "apple", match="is an item")
    model.place_object("key", "Bar")
    rejected(model, model.place_object, "key", "apple", match="is an item")


def test_containment_has_no_cycles():
    model = explored()
    model.place_object("box", "Bar", kind="container")
    model.place_object("chest", "box", kind="container")
    rejected(model, model.place_object, "box", "chest", match="inside itself")
    rejected(model, model.place_object, "box", "box", match="inside itself")


def test_where_is_follows_the_chain():
    model = explored()
    model.place_object("table", "Bar", kind="supporter")
    model.place_object("box", "table", kind="container")
    model.place_object("key", "box")
    assert model.lookup("the key") == "key -> in box -> on table -> Bar"


def test_lookup_of_what_is_not_in_the_map():
    model = explored()
    assert model.lookup("unicorn") == "unknown"
    assert model.lookup("") == "No unexplored exits known."


# ---------- Objetivo ----------

def test_goal_is_saved_and_can_be_replaced():
    model = explored()
    model.set_goal("find the worm")
    model.set_goal("  lift the   worm ")
    assert model.goal == "lift the worm"
    rejected(model, model.set_goal, "  ", match="empty")


# ---------- Consultas ----------

def test_path_to_gives_the_shortest_route_from_the_current_room():
    model = explored()
    model.move_player("Bar", "south")
    assert model.path_to("Kitchen") == "From Bar to Kitchen: go north, go west"
    assert model.path_to("bar") == "You are already in Bar."


def test_path_to_unknown_cases():
    assert ABMModel().path_to("Bar") == "Unknown room 'Bar'."
    model = explored()
    assert model.path_to("Attic") == "Unknown room 'Attic'."
    model.set_exit("Kitchen", "east", remove=True)
    assert model.path_to("Kitchen") == "No known path from Bedchamber to Kitchen."


def test_path_to_never_crosses_objects():
    # Los objetos también son aristas del grafo: la ruta debe usar solo salidas
    model = ABMModel()
    model.move_player("Kitchen")
    model.place_object("box", "Kitchen", kind="container")
    assert model.path_to("Kitchen") == "You are already in Kitchen."
    model.move_player("Attic", "north")
    model.place_object("box", "inventory")
    assert model.path_to("Kitchen") == "From Attic to Kitchen: go south"


def test_describe_room_shows_any_known_room():
    model = explored()
    model.set_exit("Bar", "east")
    model.place_object("safe", "Bar", kind="container")
    model.place_object("key", "safe")
    text = model.lookup("bar")
    assert "north -> Bedchamber" in text and "east -> (unexplored)" in text
    assert "safe (container) [inside: key]" in text
    assert model.lookup("Attic") == "unknown"


def test_summary_is_empty_until_something_is_written():
    assert ABMModel().summary() == ""


def test_summary_only_shows_the_current_room_and_its_neighbours():
    model = ABMModel()
    model.move_player("Kitchen")
    model.place_object("freezer", "Kitchen", kind="container")
    model.move_player("Bedchamber", "east")
    model.set_exit("Bedchamber", "south")
    model.move_player("Attic", "north")
    model.place_object("lamp", "Attic")
    model.place_object("lamp", "inventory")
    model.set_goal("lift the worm")
    model.move_player("Bedchamber", "south")

    summary = model.summary()
    assert summary.splitlines()[:3] == ["Goal: lift the worm", "Carrying: lamp", "Current room: Bedchamber"]
    assert "south -> (unexplored)" in summary
    assert "Kitchen (west): exits east -> Bedchamber; objects freezer (container)" in summary

    # Lejos del jugador la sala ya no aparece, pero sigue en el modelo
    model.move_player("Attic", "north")
    model.move_player("Roof", "north")
    summary = model.summary()
    assert "Kitchen" not in summary
    assert "Bedchamber (" not in summary  # Se nombra como salida de Attic, pero no se describe
    assert "Attic (south): exits north -> Roof; south -> Bedchamber" in summary
    assert model.path_to("Kitchen") == "From Roof to Kitchen: go south, go south, go west"


def test_summary_before_registering_a_room():
    model = ABMModel()
    model.set_goal("find the coin")
    assert model.summary() == "Goal: find the coin\nCarrying: nothing\nCurrent room: (not registered)"


def test_state_is_serializable():
    model = explored()
    model.place_object("key", "Bar")
    model.set_exit("Bar", "east")
    state = json.loads(json.dumps(model.to_dict()))
    assert state["player_room"] == "Bedchamber"
    assert state["objects"] == [{"name": "key", "kind": "item", "location": "Bar"}]
    assert model.stats() == {"rooms": 3, "exits": 4, "unexplored_exits": 1, "objects": 1, "carried": 0}


# ---------- Mapas reales de TextWorld ----------
# Los facts se usan solo para verificar que las reglas no impiden representar un mapa real: en el agente,
# el ABM nunca los ve.

DIRECTION_PREDICATES = {"north_of": "north", "south_of": "south", "east_of": "east", "west_of": "west"}


def real_map(challenge, level, seed, tmp_path):
    options = textworld.GameOptions()
    options.seeds = seed
    options.path = str(tmp_path / f"game_{level}_{seed}.z8")
    options.file_ext = ".z8"
    game = challenge.make({"level": level}, options)
    env = textworld.start(textworld.generator.compile_game(game, options), EnvInfos(facts=True))
    state = env.reset()
    connections = {}
    start = None
    for fact in state.facts:
        names = [arg.name for arg in fact.arguments]
        if fact.name == "at" and names[0] == "P":
            start = names[1]
        elif fact.name in DIRECTION_PREDICATES:
            # north_of(a, b): a está al norte de b, así que desde b se llega a a yendo al norte
            connections.setdefault(names[1], {})[DIRECTION_PREDICATES[fact.name]] = names[0]
    env.close()
    return start, connections


@pytest.mark.parametrize("challenge, level, seed", [
    (coin_collector, 150, 1), (coin_collector, 150, 2), (treasure_hunter, 28, 8), (treasure_hunter, 15, 1),
])
def test_rules_accept_a_full_exploration_of_a_real_map(challenge, level, seed, tmp_path):
    start, connections = real_map(challenge, level, seed, tmp_path)
    model = ABMModel()
    model.move_player(start)

    # Recorrido en profundidad que cruza cada salida, también las de los ciclos, y vuelve por la inversa:
    # ninguna escritura debe rechazarse
    visited = {start}

    def explore(room):
        for way in connections.get(room, {}):
            model.set_exit(room, way)
        for way, target in connections.get(room, {}).items():
            model.move_player(target, way)
            if target not in visited:
                visited.add(target)
                explore(target)
            model.move_player(room, OPPOSITE[way])

    explore(start)

    assert model.stats()["rooms"] == len(connections)
    assert model.stats()["unexplored_exits"] == 0
    assert model.stats()["exits"] == sum(len(exits) for exits in connections.values())

    # Cada ruta del modelo lleva a su destino en el mapa real
    for target in connections:
        answer = model.path_to(target)
        room = start
        for way in re.findall(r"go (\w+)", answer):
            room = connections[room][way]
        assert room == target
