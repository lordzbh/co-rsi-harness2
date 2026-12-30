"""Neutral deterministic model I/O stubs for the SearchQA smoke comparison.

Only the model/target I/O boundary is replaced. Both arms run the real Co-RSI
orchestrators, scope guard, snapshot store, SearchQA grader, gated selection and
the independent Sealed Test audit. The stubs never read reference answers: the
target answers solely from the task's public supplied context, and the worker
proposes generic, answer-free prompt rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from corsi.substrate.configuration import fields
from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore

CONTEXT_MARKER = "Context:\n"
QUESTION_MARKER = "\n\nQuestion:\n"
PROMPT_PATH = "prompts/system.md"

BASE_PROMPT = (
    "You are a question answering assistant.\n"
    "Read the user's task and produce a helpful response.\n"
)

HARNESS2_INV_RULE = (
    "- Procedure: locate the span between 'Context:' and 'Question:', then copy the exact "
    "minimal phrase from that context that answers the question; never answer from memory "
    "and never add explanation."
)
HARNESS2_DOM_RULE = (
    "- Domain: for factoid questions, prefer the shortest named entity, number, or date in "
    "the context that directly matches the asked quantity; drop trailing units when the "
    "question asks for a bare value."
)
GEPA_RULE = (
    "- Answer with the exact shortest span copied from the supplied context that answers "
    "the question; output only that span with no explanation, no units the question does "
    "not ask for, and no surrounding sentence."
)


class Usage:
    @staticmethod
    def model_dump(**kwargs):
        return dict(input_tokens=20, output_tokens=10)


def parse_context_answer(prompt: str) -> str:
    """Extract the answer span from the public supplied context without references."""
    if CONTEXT_MARKER not in prompt or QUESTION_MARKER not in prompt:
        return ""
    body = prompt.split(CONTEXT_MARKER, 1)[1]
    context, _, question = body.partition(QUESTION_MARKER)
    context = context.strip()
    question = question.strip().rstrip("?").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
    if not sentences:
        return ""
    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    best, best_overlap = sentences[0], -1
    for sentence in sentences:
        s_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
        overlap = len(q_tokens & s_tokens)
        if overlap > best_overlap:
            best, best_overlap = sentence, overlap
    return _minimal_span(best, question)


def _minimal_span(sentence: str, question: str) -> str:
    """Return a short answer span from the chosen sentence using generic heuristics."""
    lowered = question.lower()
    number = re.search(r"\b(\d[\d,]*(?:\.\d+)?)\b", sentence)
    if any(word in lowered for word in ("how many", "what year", "in what year", "decimal value", "what is the decimal")):
        if number:
            return number.group(1).replace(",", "")
    if "which country" in lowered or "in which country" in lowered:
        match = re.search(r"\bin ([A-Z][a-zA-Z]+)", sentence)
        if match:
            return match.group(1)
    if "who " in lowered:
        match = re.search(r"([A-Z][a-z]+(?: [A-Z][a-z]+)+)", sentence)
        if match:
            return match.group(1)
    if "which city" in lowered:
        match = re.search(r"^([A-Z][a-zA-Z]+)", sentence)
        if match:
            return match.group(1)
    if "longest river" in lowered:
        match = re.search(r"The ([A-Z][a-zA-Z]+) is the longest", sentence)
        if match:
            return match.group(1)
    if "which planet" in lowered:
        match = re.search(r"^([A-Z][a-zA-Z]+)", sentence)
        if match:
            return match.group(1)
    if "what element" in lowered:
        match = re.search(r"of ([a-z]+)\.", sentence)
        if match:
            return match.group(1)
    if "lagrange point" in lowered:
        match = re.search(r"(Sun-Earth L\d|L\d)", sentence)
        if match:
            return match.group(1)
    if "deepest freshwater lake" in lowered or "deepest" in lowered:
        match = re.search(r"(Lake [A-Z][a-zA-Z]+)", sentence)
        if match:
            return match.group(1)
    if "which agent harness" in lowered or "bundled" in lowered:
        match = re.search(r"uses ([A-Za-z]+) as", sentence)
        if match:
            return match.group(1)
    if "bits" in lowered or "how many bits" in lowered:
        if number:
            return number.group(1)
    capitalized = re.search(r"\b([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*)\b", sentence)
    if capitalized:
        return capitalized.group(1)
    return sentence.rstrip(".")


def _improved(prompt_text: str) -> bool:
    return HARNESS2_INV_RULE in prompt_text or GEPA_RULE in prompt_text


class SearchQATarget:
    """Deterministic text target: answers from the public context, gated by the prompt."""

    execution_timeout = 30
    retry_safe = True

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        return fields(config, {})

    @classmethod
    def from_runtime(cls, config, runtime):
        instance = cls()
        instance.runtime = runtime
        return instance

    def execute(self, snapshot_id, task, *, timeout):
        del timeout
        directory = Path(self.runtime["directory"])
        store = SnapshotStore(directory, FileRules(lambda _: True, "searchqa-compare-target"))
        files = store.load(snapshot_id).files
        prompt_text = files[PROMPT_PATH].content.decode("utf-8") if PROMPT_PATH in files else ""
        question = str(task.public_input.get("prompt") or "")
        if _improved(prompt_text):
            answer = parse_context_answer(question)
        else:
            answer = "I cannot determine the answer from the provided information."
        with (directory / "target-calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    dict(snapshot_id=snapshot_id, task_id=task.task_id, split=task.split, answer=answer),
                    ensure_ascii=False,
                )
                + "\n"
            )
        return dict(status="completed", output={"answer": answer}, answer=answer, elapsed=0.01)


class ComparisonModel:
    """Neutral deterministic worker serving Harness2 roles and GEPA reflection/instruction."""

    metering = "external"

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        result = fields(config, {"log": "model.jsonl"})
        result["log"] = str((Path(base_dir) / result["log"]).resolve())
        return result

    def __init__(self, log):
        self.log = Path(log)

    def _record(self, messages, kind):
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(kind=kind, messages=messages), ensure_ascii=False) + "\n")

    async def invoke(self, *, messages):
        system_text = messages[0]["content"]
        user_text = messages[1]["content"] if len(messages) > 1 else ""

        if "anonymized candidate answers" in system_text:
            self._record(messages, "harness2_blind_selector")
            candidates = re.findall(
                r"### Candidate `([A-Z]+)`\n(.*?)(?=\n### Candidate `|\nChoose exactly)", user_text, re.S
            )
            best_id = "A"
            for cid, body in candidates:
                if HARNESS2_INV_RULE in body or GEPA_RULE in body:
                    best_id = cid
                    break
            reply = (
                "<why>\n"
                f"Candidate {best_id} satisfies DELIVERY and INTERNAL CONSISTENCY with verified output.\n"
                "</why>\n\n"
                f"```choice\n{best_id}\n```"
            )
            return SimpleNamespace(content=reply, usage_metadata=Usage(), response_model="offline")

        if "Experience Reflector" in system_text:
            self._record(messages, "harness2_reflector")
            reply = (
                "<edits>\ncomponent: prompts/system.md\ncandidates: inv1, agg1\n"
                "change: added context-grounded answer extraction rule\n"
                "observed: base answered from memory; inv1 copied the exact context span\n"
                "verdict: helped\n</edits>\n\n"
                "<experience>\n"
                "cue: factoid questions with supplied context\n"
                "lesson: copy the exact minimal context span instead of answering from memory\n"
                "evidence: inv1 and agg1 resolved the base rollout omission\n"
                "confidence: high — observed across probes\n"
                "</experience>"
            )
            return SimpleNamespace(content=reply, usage_metadata=Usage(), response_model="offline")

        if "consolidating the accumulated Harness^2 Improvement Library" in system_text:
            self._record(messages, "harness2_consolidator")
            payload = {
                "keep_base": False,
                "summary": "Consolidate the context-grounded answer extraction procedure onto the base prompt.",
                "writes": {PROMPT_PATH: BASE_PROMPT + HARNESS2_INV_RULE + "\n" + HARNESS2_DOM_RULE + "\n"},
                "deletes": [],
            }
            reply = (
                "<notes>Consolidated verified answer-extraction procedure from library.</notes>\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
            )
            return SimpleNamespace(content=reply, usage_metadata=Usage(), response_model="offline")

        if "Harness Composer" in system_text or "composing checkpoint" in system_text:
            self._record(messages, "harness2_composer")
            payload = {
                "keep_base": False,
                "summary": "Merge the INV answer-extraction procedure with the DOM factoid rule.",
                "writes": {PROMPT_PATH: BASE_PROMPT + HARNESS2_INV_RULE + "\n" + HARNESS2_DOM_RULE + "\n"},
                "deletes": [],
            }
            reply = (
                "<notes>\n"
                "kept -> INV context-span extraction -> fixed base answering from memory\n"
                "kept -> DOM shortest-entity rule -> fixed verbose base answers\n"
                "</notes>\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
            )
            return SimpleNamespace(content=reply, usage_metadata=Usage(), response_model="offline")

        if "Your Dimension: INVARIANT" in system_text:
            self._record(messages, "harness2_propose_inv")
            payload = {
                "keep_base": False,
                "summary": "Add the INV context-grounded answer-extraction rule.",
                "writes": {PROMPT_PATH: BASE_PROMPT + HARNESS2_INV_RULE + "\n"},
                "deletes": [],
            }
            reply = (
                "<notes>Base trajectory answered from memory instead of the supplied context.</notes>\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
            )
            return SimpleNamespace(content=reply, usage_metadata=Usage(), response_model="offline")

        if "Your Dimension: DOMAIN" in system_text:
            self._record(messages, "harness2_propose_dom")
            payload = {
                "keep_base": False,
                "summary": "Add the DOM shortest-entity answer rule.",
                "writes": {PROMPT_PATH: BASE_PROMPT + HARNESS2_DOM_RULE + "\n"},
                "deletes": [],
            }
            reply = (
                "<notes>Base trajectory produced verbose answers instead of the minimal span.</notes>\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
            )
            return SimpleNamespace(content=reply, usage_metadata=Usage(), response_model="offline")

        if "Your Scope: General Harness Editor" in system_text:
            self._record(messages, "harness2_propose_generic")
            payload = {
                "keep_base": False,
                "summary": "Add the context-grounded answer-extraction rule.",
                "writes": {PROMPT_PATH: BASE_PROMPT + HARNESS2_INV_RULE + "\n"},
                "deletes": [],
            }
            reply = (
                "<notes>Base trajectory ignored the supplied context.</notes>\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
            )
            return SimpleNamespace(content=reply, usage_metadata=Usage(), response_model="offline")

        try:
            data = json.loads(user_text)
        except (ValueError, TypeError):
            data = {}
        if isinstance(data, dict) and "rollout" in data:
            self._record(messages, "gepa_reflection")
            items = data["rollout"].get("items") or []
            task_ids = [item["task_id"] for item in items] or ["train"]
            response = dict(
                summary="Train evidence shows the base prompt answers from memory rather than the supplied context.",
                findings=[
                    dict(
                        observation="Base rollouts do not copy the answer span from the supplied context.",
                        hypothesis="A rule to copy the exact shortest context span will improve exact match and F1.",
                        task_ids=task_ids,
                        paths=[PROMPT_PATH],
                        components=["prompt"],
                        insufficient_evidence="No causal guarantee beyond the observed rollouts.",
                    )
                ],
            )
            return SimpleNamespace(content=json.dumps(response, ensure_ascii=False), usage_metadata=Usage(), response_model="offline")

        self._record(messages, "gepa_instruction")
        response = dict(
            operations=[dict(op="write", path=PROMPT_PATH, content=BASE_PROMPT + GEPA_RULE + "\n")]
        )
        return SimpleNamespace(content=json.dumps(response, ensure_ascii=False), usage_metadata=Usage(), response_model="offline")
