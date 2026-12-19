# Author: David Li, SISHK

"""SmolVLM2-500M adapter: prompt policy, cleaning and optional live check."""

import numpy as np
import pytest
from tokenizers import Tokenizer

from adapters.models import create_describer
from adapters.models.base import DescribeRequest
from adapters.models.smolvlm_runner import (
    bundle_available,
    build_prompt,
    clean_description,
    find_model_dir,
    prepare_image,
)

pytestmark = []


def test_auto_backend_uses_smolvlm2_when_the_bundle_exists():
    describer = create_describer("auto")
    expected = "smolvlm2-500m" if bundle_available() else "fake"
    assert describer.name == expected


def test_legacy_qwen_setting_migrates_to_smolvlm2():
    describer = create_describer("qwen3.5-0.8b")
    assert describer.name in {"smolvlm2-500m", "unavailable", "fake"}
    if bundle_available():
        assert describer.name == "smolvlm2-500m"


def test_prompt_uses_smolvlm_chat_template_and_image_tokens():
    if not bundle_available():
        pytest.skip("SmolVLM2 bundle not installed")
    model_dir = find_model_dir()
    assert model_dir is not None
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    prompt = build_prompt(tokenizer, "What is this?", image_tokens=64)
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    assert ids.count(tokenizer.token_to_id("<image>")) == 64
    assert prompt.rstrip().endswith("Assistant:")
    assert "<fake_token_around_image><global-img>" in prompt
    assert tokenizer.token_to_id("<end_of_utterance>") in ids


def test_prepare_image_returns_square_tensor_and_mask():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    pixels, mask = prepare_image(image, 512)
    assert pixels.shape == (1, 1, 3, 512, 512)
    assert mask.shape == (1, 1, 512, 512)
    assert mask.dtype == bool
    # 320x240 scales to 512x384, so the bottom 128 rows are padding.
    assert mask[0, 0, :384].all()
    assert not mask[0, 0, 384:].any()


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("The image shows a white cup on a table. It is empty.", "A white cup on a table."),
        ("a red chair", "A red chair."),
        ("  Cold metal    surface  ", "Cold metal surface."),
        (
            "one two three four five six seven eight nine ten eleven twelve "
            "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
            "twentyone twentytwo",
            "One two three four five six seven eight nine ten eleven twelve thirteen "
            "fourteen fifteen sixteen seventeen eighteen nineteen twenty.",
        ),
    ],
)
def test_clean_description(raw, cleaned):
    assert clean_description(raw) == cleaned


@pytest.mark.skipif(not bundle_available(), reason="SmolVLM2 bundle not installed")
def test_smolvlm2_describes_an_image_briefly():
    describer = create_describer("auto")
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:] = (60, 90, 140)
    text = describer.describe(
        DescribeRequest(image=image, question="describe", hint=None)
    )
    assert text
    assert len(text.split()) <= 22
    assert text[0].isupper()
