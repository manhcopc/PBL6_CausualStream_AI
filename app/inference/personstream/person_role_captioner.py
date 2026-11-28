"""Opt-in per-target role instruction; shared caller-owned075 weights."""

from copy import copy

ROLE_INSTRUCTION = (
    "Describe all clearly visible current physical actions of the main person in these frames. "
    "Keep the correct agent or recipient role, including an action done to this person. "
    "Do not attribute another person's hands or actions to this person. "
    "If the target, action, or role is unclear, reply UNKNOWN. "
    "Use one short English sentence."
)


class PersonRoleProcessor:
    def __init__(self, processor, *, marked_target=False):
        self.original = processor
        self.instruction = (
            ROLE_INSTRUCTION.replace(
                "main person", "person outlined in cyan and labeled TARGET"
            )
            if marked_target
            else ROLE_INSTRUCTION
        )

    def __getattr__(self, name):
        return getattr(self.original, name)

    def apply_chat_template(self, messages, **kwargs):
        from .ai_model import PROMPT

        transformed, texts = [], 0
        for message in messages:
            content = []
            for item in message["content"]:
                value = dict(item)
                if item["type"] == "text":
                    texts += 1
                    if message["role"] != "user" or not item["text"].startswith(
                        PROMPT + "\nFrame timestamps: "
                    ):
                        raise ValueError(
                            "Original bound prompt and four timestamps required"
                        )
                    value["text"] = self.instruction + item["text"][len(PROMPT) :]
                content.append(value)
            transformed.append({**message, "content": content})
        if texts != 1:
            raise ValueError("Exactly one original action prompt required")
        return self.original.apply_chat_template(transformed, **kwargs)


class PersonRoleCaptioner:
    def __init__(self, resident, *, marked_target=False):
        from .person_stream_replay import Resident075Captioner

        Resident075Captioner(resident)  # Require verified075; never load another model.
        self._view = copy(resident)
        self._view.processor = PersonRoleProcessor(
            resident.processor, marked_target=marked_target
        )
        self.origin = "full075-target-role-v1" if marked_target else "full075-role-v1"

    def __call__(self, grid, timestamps):
        return {
            **self._view.generate(grid, timestamps),
            "caption_origin": self.origin,
        }
