# Author: David Li, SISHK

import pytest

from domain.intents import Intent, parse, strip_wake_word


@pytest.mark.parametrize(
    "text",
    [
        "what is in front of me",
        "What's in front of me?",
        "what do you see",
        "what is around me",
        "scan",
        "describe the scene",
        "tell me what you see",
        "what's around me",
    ],
)
def test_scene_phrases(text):
    assert parse(text).intent is Intent.SCENE


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("I am looking for a cup", "cup"),
        ("I'm looking for my keys", "keys"),
        ("find the bottle", "bottle"),
        ("can you find my backpack", "backpack"),
    ],
)
def test_find_targets(text, target):
    request = parse(text)
    assert request.intent is Intent.FIND
    assert request.target == target


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("Is there a cup in front of me?", "cup"),
        ("is there a cup", "cup"),
        ("do you see my keys", "keys"),
        ("can you see the bottle", "bottle"),
        ("are there any chairs", "chairs"),
        ("is my bag here", "bag"),
    ],
)
def test_exists_questions(text, target):
    request = parse(text)
    assert request.intent is Intent.CHECK
    assert request.target == target


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("where is the cup", "cup"),
        ("where's my bottle", "bottle"),
        ("where are the chairs", "chairs"),
    ],
)
def test_location_questions(text, target):
    request = parse(text)
    assert request.intent is Intent.LOCATE
    assert request.target == target


def test_generic_exists_question_is_a_scene_summary():
    assert parse("Is there anything in front of me?").intent is Intent.SCENE


@pytest.mark.parametrize(
    "text",
    [
        "anything in front of me",
        "what is obstructing me",
        "is anything in my way",
        "obstructions in front of me",
        "anything ahead",
    ],
)
def test_obstruction_phrases_are_scene_summaries(text):
    assert parse(text).intent is Intent.SCENE


@pytest.mark.parametrize(
    "text",
    [
        "what city is this",
        "describe the skyline",
        "what building is that",
        "what street is this",
        "am i in hong kong",
    ],
)
def test_cityscape_questions_are_city_intent(text):
    assert parse(text).intent is Intent.CITY


@pytest.mark.parametrize(
    "text",
    [
        "is this a road",
        "am i on a promenade",
        "is this a road or a promenade",
        "what am i walking on",
    ],
)
def test_surface_questions_are_surface_intent(text):
    assert parse(text).intent is Intent.SURFACE


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("describe it", None),
        ("describe this", None),
        ("describe the cup", "cup"),
        ("tell me about the chair", "chair"),
        ("what is this", None),
        ("what colour is the cup", "cup"),
        ("how big is the table", "table"),
    ],
)
def test_describe_targets(text, target):
    request = parse(text)
    assert request.intent is Intent.DESCRIBE
    assert request.target == target


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("stop", Intent.STOP),
        ("stop talking", Intent.STOP),
        ("quiet", Intent.STOP),
        ("mute", Intent.MUTE),
        ("be quiet", Intent.MUTE),
        ("pause alerts", Intent.MUTE),
        ("help", Intent.HELP),
        ("what can you do", Intent.HELP),
    ],
)
def test_controls(text, intent):
    assert parse(text).intent is intent


@pytest.mark.parametrize("text", ["", "   ", "banana", "the weather is nice"])
def test_unknown(text):
    assert parse(text).intent is Intent.UNKNOWN


def test_punctuation_and_case_do_not_matter():
    assert parse("WHAT IS IN FRONT OF ME???").intent is Intent.SCENE
    assert parse("Find, the! bottle").target == "bottle"


@pytest.mark.parametrize(
    ("text", "command"),
    [
        ("Hey Vision, is there a cup?", "is there a cup"),
        ("hey, vision! what is in front of me", "what is in front of me"),
        ("Hey Vision", ""),
        ("Hi Vision", ""),
        ("Okay Vision where is the cup", "where is the cup"),
        ("Hello there", None),
        ("Does David have a cup?", None),
    ],
)
def test_wake_phrase_stripping(text, command):
    assert strip_wake_word(text, "hey vision") == command


def test_custom_wake_phrase_is_honoured():
    assert strip_wake_word("Hi Nova, what is in front", "hi nova") == (
        "what is in front"
    )


@pytest.mark.parametrize(
    ("text", "command"),
    [
        ("Vision, what is in front of me?", "what is in front of me"),
        ("vision where is the cup", "where is the cup"),
        ("visions describe it", "describe it"),
        ("Vision?", ""),
        ("Vision is important", ""),
        ("Day vision, where is the cup", "where is the cup"),
        ("A vision what is in front of me", "what is in front of me"),
        ("Television is on", None),
    ],
)
def test_name_first_utterances_are_accepted(text, command):
    assert strip_wake_word(text, "hey vision") == command


@pytest.mark.parametrize(
    ("text", "command"),
    [
        ("Vision what colour is the cup", "what colour is the cup"),
        ("vision how many people are here", "how many people are here"),
        ("Vision is important", ""),
        ("vision is there a cup", "is there a cup"),
    ],
)
def test_questions_after_the_name_are_kept(text, command):
    assert strip_wake_word(text, "hey vision") == command


@pytest.mark.parametrize(
    ("text", "command"),
    [
        # ASR often clips or inserts a syllable in the uncommon name.
        ("Hey shin, what is in front of me", "what is in front of me"),
        ("Hey sion", ""),
        ("Hey revision, where is the cup", "where is the cup"),
        ("shin, is there a cup", "is there a cup"),
    ],
)
def test_mangled_wake_names_are_accepted(text, command):
    assert strip_wake_word(text, "hey vision") == command


@pytest.mark.parametrize(
    "text",
    ["the shin hurt", "the shin is there", "I hurt my shin", "Television is on", "supervision"],
)
def test_incidental_name_fragments_do_not_wake(text):
    assert strip_wake_word(text, "hey vision") is None


@pytest.mark.parametrize(
    "text",
    [
        "what is in front of me",
        "is there a cup",
        "where is the cup",
        "describe it",
        "find my keys",
    ],
)
def test_hands_free_accepts_scene_commands(text):
    from domain.intents import hands_free_intent

    assert hands_free_intent(text) is True


@pytest.mark.parametrize(
    "text",
    ["stop", "mute", "help", "the weather is nice", "banana"],
)
def test_hands_free_rejects_controls_and_chatter(text):
    from domain.intents import hands_free_intent

    assert hands_free_intent(text) is False


@pytest.mark.parametrize(
    ("text", "intent", "target"),
    [
        # One-phoneme ASR slips in the command, not in the noun.
        ("can you fine the cup", Intent.FIND, "cup"),
        ("do you sea my keys", Intent.CHECK, "keys"),
        ("were is the cup", Intent.LOCATE, "cup"),
        ("descrive the cup", Intent.DESCRIBE, "cup"),
        ("cancel that", Intent.STOP, None),
    ],
)
def test_one_word_asr_slips_still_parse(text, intent, target):
    request = parse(text)
    assert request.intent is intent
    assert request.target == target


@pytest.mark.parametrize(
    ("text", "target", "exit_code"),
    [
        ("where is the exit", "exit", None),
        ("where's exit B", "exit", "B"),
        ("which direction is this exit", "exit", None),
        ("which direction is this sign", "direction", None),
        ("where is the sign", "sign", None),
        ("is there an exit", "exit", None),
    ],
)
def test_sign_requests(text, target, exit_code):
    request = parse(text)
    assert request.intent is Intent.SIGN
    assert request.target == target
    assert request.exit_code == exit_code


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ("is this a bus stop", "bus stop"),
        ("is there a bus stop", "bus stop"),
        ("is this an mtr station", "mtr station"),
        ("which station is this", "mtr station"),
        ("is this the entrance", "mtr entrance"),
        ("where is the bus stop", "bus stop"),
        ("where is the mtr station", "mtr station"),
    ],
)
def test_place_requests(text, place):
    request = parse(text)
    assert request.intent is Intent.PLACE
    assert request.target == place


@pytest.mark.parametrize(
    "text",
    [
        "what place is this",
        "where am i",
        "where are we",
        "what room is this",
        "which room is this",
        "what room am i in",
        "describe this room",
        "describe this place",
        "describe environment",
        "tell me about the surroundings",
        "what is this place",
        "what is in this room",
    ],
)
def test_room_questions_describe_the_current_view(text):
    request = parse(text)
    assert request.intent is Intent.DESCRIBE
    assert request.target is None


@pytest.mark.parametrize(
    "text",
    [
        "what does the sign say",
        "what does this read",
        "read the sign",
        "what type of sign is this",
        "is this a direction sign",
    ],
)
def test_sign_reading_and_type_questions(text):
    assert parse(text).intent is Intent.SIGN


@pytest.mark.parametrize(
    ("text", "reference"),
    [
        ("describe it", "it"),
        ("where is it", "it"),
        ("is it here", "it"),
        ("find it", "it"),
        ("what is this", "this"),
    ],
)
def test_pronouns_are_kept_for_memory(text, reference):
    request = parse(text)
    assert request.reference == reference


def test_picture_means_the_whole_view_not_an_object_called_picture():
    request = parse("what is this picture")
    assert request.intent is Intent.DESCRIBE
    assert request.target is None


def test_curly_apostrophe_is_treated_like_a_straight_one():
    request = parse("what’s this")
    assert request.intent is Intent.DESCRIBE
    assert request.reference == "this"


def test_what_does_the_cup_look_like_keeps_the_noun():
    request = parse("what does the cup look like")
    assert request.intent is Intent.DESCRIBE
    assert request.target == "cup"


def test_what_does_it_look_like_keeps_the_pronoun():
    request = parse("what does it look like")
    assert request.intent is Intent.DESCRIBE
    assert request.reference == "it"


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("is that car moving", "car"),
        ("is the bus moving", "bus"),
        ("is anything moving", None),
        ("what is moving", None),
        ("is the car stopped", "car"),
    ],
)
def test_motion_questions_are_not_locate_questions(text, target):
    request = parse(text)
    assert request.intent is Intent.MOTION
    assert request.target == target


@pytest.mark.parametrize(
    "text",
    [
        "what is that person doing",
        "what is the person doing",
        "is anyone falling",
        "is the person walking",
        "what is happening",
    ],
)
def test_person_activity_questions(text):
    request = parse(text)
    assert request.intent is Intent.ACTIVITY
    assert request.target == "person"


@pytest.mark.parametrize(
    "text",
    [
        "is the light green",
        "is the pedestrian light red",
        "what colour is the traffic light",
        "can i cross",
        "is it safe to cross the road",
    ],
)
def test_traffic_light_questions(text):
    assert parse(text).intent is Intent.LIGHT


@pytest.mark.parametrize(
    "text",
    [
        "is there a step ahead",
        "are there steps",
        "is there a kerb",
        "is the ground flat",
        "is there a drop ahead",
    ],
)
def test_ground_questions(text):
    assert parse(text).intent is Intent.GROUND


@pytest.mark.parametrize(
    "text",
    ["is the light green", "can i cross", "is there a step ahead"],
)
def test_hands_free_accepts_light_and_ground(text):
    from domain.intents import hands_free_intent

    assert hands_free_intent(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "what does the sign say",
        "is this a bus stop",
        "where is exit B",
        "which direction is this exit",
    ],
)
def test_hands_free_accepts_sign_and_place_questions(text):
    from domain.intents import hands_free_intent

    assert hands_free_intent(text) is True


@pytest.mark.parametrize(
    "text",
    ["is that car moving", "what is that person doing", "is anyone falling"],
)
def test_hands_free_accepts_motion_and_activity(text):
    from domain.intents import hands_free_intent

    assert hands_free_intent(text) is True


@pytest.mark.parametrize(
    "text",
    ["how many people are here", "banana", "the weather is nice", "step aside"],
)
def test_tolerant_parsing_does_not_invent_intents(text):
    assert parse(text).intent is Intent.UNKNOWN


@pytest.mark.parametrize(
    "text",
    [
        "can you tell me where am i",
        "am i can you tell me where am i",
        "do you know what this place is",
        "can you tell me about the room",
        "what environment is this",
        "describe my surroundings",
        "what am i looking at",
        "what's in front of us",
    ],
)
def test_conversational_room_wording_is_understood(text):
    request = parse(text)
    assert request.intent is Intent.DESCRIBE
    assert request.target is None


@pytest.mark.parametrize(
    ("text", "intent", "target"),
    [
        ("can you tell me where the cup is", Intent.LOCATE, "cup"),
        ("where my keys are", Intent.LOCATE, "keys"),
        ("do you know where the exit is", Intent.SIGN, "exit"),
        ("can you tell me where the exit is", Intent.SIGN, "exit"),
        ("what does the sign say", Intent.SIGN, "sign"),
    ],
)
def test_conversational_leadins_do_not_hide_the_command(text, intent, target):
    request = parse(text)
    assert request.intent is intent
    assert request.target == target


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("where is the toilet", "toilet"),
        ("where's the bathroom", "toilet"),
        ("is this a toilet", "toilet"),
    ],
)
def test_toilet_sign_questions(text, target):
    request = parse(text)
    assert request.intent is Intent.SIGN
    assert request.target == target
