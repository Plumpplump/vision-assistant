# Author: David Li, SISHK

"""Route phrasing and destination extraction.

The routing engine does not exist yet; this fixes what the assistant must
understand before it can be wired in. A wrong destination is worse than an
unknown intent, so the negative cases matter as much as the positive ones.
"""

from pathlib import Path

import pytest

from app.assistant import Assistant
from domain import ConversationMemory, Intent, Referent, Request
from domain.intents import hands_free_intent, parse, strip_wake_word
from domain.navigation import NavigationSession

NAV_DATA = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "assets"
    / "navigation"
    / "hk_central.json"
)


@pytest.mark.parametrize(
    ("text", "destination"),
    [
        ("take me to Central", "central"),
        ("Take me to the MTR station", "mtr station"),
        ("I want to go to Hong Kong Park", "hong kong park"),
        ("I wanna go home", "home"),
        ("I want to go home", "home"),
        ("I would like to go to the airport", "airport"),
        ("I'd like to go to the nearest bus stop", "nearest bus stop"),
        ("How do I go to Exit B", "exit b"),
        ("How do I get to Causeway Bay", "causeway bay"),
        ("how can i reach central", "central"),
        ("Can you guide me to the station", "station"),
        ("Give me directions to the museum", "museum"),
        ("Show me the way to the ferry pier", "ferry pier"),
        ("which bus goes to central", "central"),
        ("please take me to the toilet", "toilet"),
        ("navigate to the airport", "airport"),
        ("let's go to the park", "park"),
        ("I need to get to the hospital", "hospital"),
        ("I need directions to the airport", "airport"),
        ("What's the best way to get to Central", "central"),
        ("What is the quickest way to Central", "central"),
        ("I'm trying to get to Central", "central"),
        ("I'm trying to reach Central", "central"),
        ("I am trying to find my way to Central", "central"),
        ("What's the best way to Central", "central"),
        ("Point me to Central", "central"),
        ("I'm going to Central", "central"),
        ("Which way do I go to get to Central", "central"),
        ("how do i get from here to central station", "central station"),
        ("how do i get to central from here", "central"),
        # One ASR edit in the paraphrase itself.
        ("how do i git to central", "central"),
        ("take me too central", "central"),
        ("help me git to central", "central"),
    ],
)
def test_route_paraphrases(text, destination):
    request = parse(text)
    assert request.intent is Intent.ROUTE
    assert request.destination == destination


@pytest.mark.parametrize("text", ["take me to", "how do i get to"])
def test_route_without_a_destination_asks_for_one(text):
    request = parse(text)
    assert request.intent is Intent.ROUTE
    assert request.destination is None


def test_route_pronoun_is_kept_for_memory():
    request = parse("take me there")
    assert request.intent is Intent.ROUTE
    assert request.destination is None
    assert request.reference == "there"


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        # Exist/locate questions must not be stolen by the route parser.
        ("where is the cup", Intent.LOCATE),
        ("how far is the cup", Intent.DESCRIBE),
        ("how far is it to the station", Intent.DESCRIBE),
        ("what is this place", Intent.DESCRIBE),
        ("is this a bus stop", Intent.PLACE),
        ("where is the bus stop", Intent.PLACE),
        ("where is exit B", Intent.SIGN),
        ("which way is the exit", Intent.SIGN),
        ("what does the sign say", Intent.SIGN),
        ("how do i get out", Intent.SIGN),
        ("I want to find my keys", Intent.FIND),
        ("how do i get the cup", Intent.HELP),
        ("the weather is nice", Intent.UNKNOWN),
        ("I want to go now", Intent.UNKNOWN),
        ("I want to go see a film", Intent.UNKNOWN),
        ("I'm going to be late", Intent.UNKNOWN),
        ("I'm going to take a taxi", Intent.UNKNOWN),
        ("I'm going to sleep", Intent.UNKNOWN),
        # "way to" is not automatically a route: the destination must be a
        # place, not an activity.
        ("What's the best way to cook rice", Intent.UNKNOWN),
        ("What is the quickest way to fix this", Intent.UNKNOWN),
        ("How's the traffic in Central", Intent.UNKNOWN),
    ],
)
def test_route_paraphrases_do_not_steal_existing_intents(text, intent):
    assert parse(text).intent is intent


def test_route_is_hands_free_and_works_after_the_wake_word():
    assert hands_free_intent("take me to central") is True
    assert strip_wake_word("Vision, I want to go to Central", "hey vision") == (
        "i want to go to central"
    )


def _bare_assistant() -> Assistant:
    # _route_reply needs memory and status only; constructing the full
    # Assistant would load detectors and speech models.
    assistant = Assistant.__new__(Assistant)
    assistant.memory = ConversationMemory()
    assistant.status = ""
    assistant.navigation = NavigationSession.from_file(NAV_DATA)
    return assistant


def test_route_reply_names_the_destination():
    assistant = _bare_assistant()
    reply = assistant._route_reply(Request(Intent.ROUTE, destination="central"))
    assert "central" in reply.lower()


def test_route_reply_asks_where_without_a_destination():
    assistant = _bare_assistant()
    reply = assistant._route_reply(Request(Intent.ROUTE))
    assert "where" in reply.lower()


def test_route_reply_resolves_there_from_memory():
    assistant = _bare_assistant()
    assistant.memory.remember(
        Referent(kind="place", label="Central", detail="MTR station")
    )
    reply = assistant._route_reply(Request(Intent.ROUTE, reference="there"))
    assert "central" in reply.lower()


def test_route_reply_does_not_treat_a_cup_as_a_destination():
    assistant = _bare_assistant()
    assistant.memory.remember(Referent(kind="object", label="cup"))
    reply = assistant._route_reply(Request(Intent.ROUTE, reference="there"))
    assert "cup" not in reply.lower()
    assert "where" in reply.lower()
