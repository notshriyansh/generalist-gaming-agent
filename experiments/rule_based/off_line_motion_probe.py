
from gga.protocol import Action, Observation, ToolSpec


DIRECTION = "ArrowRight"

PROBE_DURATION_MS = 400


class Agent:
    def __init__(self):
        self.started = False
        self.probe_sent = False
        self.last_elapsed = None

    def step(
        self,
        obs: Observation,
        tools: list[ToolSpec],
    ) -> Action:

        if (
            self.last_elapsed is not None
            and obs.elapsed_s < self.last_elapsed
        ):
            self.started = False
            self.probe_sent = False

        self.last_elapsed = obs.elapsed_s

        if not self.started:
            self.started = True

            return Action(
                tool="press_key",
                params={
                    "key": "Space",
                    "hold_ms": 100,
                },
            )

        if not self.probe_sent:
            self.probe_sent = True

            return Action(
                tool="hold_keys",
                params={
                    "keys": [DIRECTION],
                    "duration_ms": PROBE_DURATION_MS,
                },
            )

        return Action(
            tool="skip",
            params={},
        )
