"""Unit tests for how groundedness splits text that ends sentences in a danda.

Hindi, Marathi, Nepali, Bengali and other Indian languages end a sentence with
`।` or `॥`. Punkt does not split there, so a whole answer was judged as one
sentence.

No external service is contacted and NLTK data is not downloaded: Punkt is
replaced by a stand-in that returns the whole text as one sentence, as Punkt
does for these statements.
"""

import json
import re
from typing import ClassVar

import pytest
from trulens.core.feedback import feedback as core_feedback
from trulens.feedback import llm_provider

_STATEMENT_LINE = re.compile(r"^STATEMENT: (.*)$", re.MULTILINE)


@pytest.fixture
def punkt_keeps_text_whole(monkeypatch):
    monkeypatch.setattr(llm_provider.nltk, "download", lambda *a, **k: True)
    monkeypatch.setattr(
        llm_provider, "sent_tokenize", lambda text: [text] if text else []
    )


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        pytest.param(
            "(एक (दो) तीन। चार) पाँच। छह।",
            ["(एक (दो) तीन। चार) पाँच।", "छह।"],
            id="nested parentheses",
        ),
        pytest.param(
            "[एक। दो] तीन। चार।",
            ["[एक। दो] तीन।", "चार।"],
            id="square brackets",
        ),
        pytest.param(
            "(एक। दो।",
            ["(एक।", "दो।"],
            id="unclosed parenthesis",
        ),
        pytest.param(
            "दिल्ली भारत की राजधानी है। मुंबई सबसे बड़ा शहर है।",
            ["दिल्ली भारत की राजधानी है।", "मुंबई सबसे बड़ा शहर है।"],
            id="Hindi",
        ),
        pytest.param(
            "ঢাকা বাংলাদেশের রাজধানী।চট্টগ্রাম একটি বন্দর শহর",
            ["ঢাকা বাংলাদেশের রাজধানী।", "চট্টগ্রাম একটি বন্দর শহর"],
            id="Bengali, no space and no final danda",
        ),
        pytest.param(
            "उसने कहा, “मैं आऊँगा। तुम रुको।” फिर वह चला गया। बारिश हुई।",
            [
                "उसने कहा, “मैं आऊँगा। तुम रुको।” फिर वह चला गया।",
                "बारिश हुई।",
            ],
            id="quoted speech stays in its sentence",
        ),
        pytest.param(
            '"मैं आऊँगा।" उसने कहा। (वह देर से आया।) बारिश हुई।',
            ['"मैं आऊँगा।" उसने कहा।', "(वह देर से आया।) बारिश हुई।"],
            id="straight quotes and brackets",
        ),
        pytest.param(
            "उसने “शुरू किया। फिर रुका।",
            ["उसने “शुरू किया।", "फिर रुका।"],
            id="unclosed quote",
        ),
        pytest.param(
            "पहला चरण। दूसरा चरण ॥ १२ ॥ नया श्लोक ॥",
            ["पहला चरण।", "दूसरा चरण ॥ १२ ॥", "नया श्लोक ॥"],
            id="verse number stays with its verse",
        ),
        pytest.param(
            "The sky is blue (mostly).",
            ["The sky is blue (mostly)."],
            id="no danda",
        ),
        pytest.param("", [], id="empty"),
    ],
)
def test_split_sentences_ends_at_danda(
    punkt_keeps_text_whole, statement, expected
):
    assert llm_provider._split_sentences(statement) == expected


class _MockEndpoint:
    def run_in_pace(self, func, *args, **kwargs):
        return func(*args, **kwargs)


class _DelhiJudge(llm_provider.LLMProvider):
    """Supports statements about Delhi and rejects all others."""

    model_config: ClassVar[dict[str, str]] = {"extra": "allow"}

    def __init__(self):
        super().__init__(endpoint=None, model_engine="mock-model")
        object.__setattr__(self, "endpoint", _MockEndpoint())

    def _is_reasoning_model(self) -> bool:
        return False

    def _create_chat_completion(
        self, prompt=None, messages=None, response_format=None, **kwargs
    ):
        statement = _STATEMENT_LINE.search(messages[-1]["content"])
        supported = statement is not None and "दिल्ली" in statement.group(1)
        return json.dumps({
            "criteria": "c",
            "supporting_evidence": "e",
            "score": 3 if supported else 0,
        })


@pytest.mark.parametrize("consider_answerability", [False, True])
def test_unsupported_hindi_sentence_lowers_groundedness(
    punkt_keeps_text_whole, consider_answerability
):
    provider = _DelhiJudge()
    kwargs = dict(
        source="दिल्ली भारत की राजधानी है।",
        statement="दिल्ली भारत की राजधानी है। चाँद पनीर से बना है।",
        groundedness_configs=core_feedback.GroundednessConfigs(
            use_sent_tokenize=True, filter_trivial_statements=False
        ),
    )
    if consider_answerability:
        score, _ = (
            provider.groundedness_measure_with_cot_reasons_consider_answerability(
                question="भारत की राजधानी क्या है?", **kwargs
            )
        )
    else:
        score, _ = provider.groundedness_measure_with_cot_reasons(**kwargs)

    assert score == 0.5
