
from gga.protocol import Action, Observation, ToolSpec


class Agent:
    def __init__(self):
        self.started = False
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

        self.last_elapsed = obs.elapsed_s

        # Start the game exactly once.
        if not self.started:
            self.started = True

            return Action(
                tool="press_key",
                params={
                    "key": "Space",
                    "hold_ms": 100,
                },
            )

        return Action(
            tool="wait",
            params={
                "duration_ms": 200,
                "release_inputs": True,
            },
        )
