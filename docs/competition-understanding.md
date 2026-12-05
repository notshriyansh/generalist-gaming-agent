# Generalist Gaming Agent

## Objective

Build one offline agent capable of playing 32 unfamiliar browser games across 10 genres using screenshots and mouse/keyboard actions.

## Environment

- Game simulation: 20 FPS.
- Decision interval: 4 frames (200 ms).
- Each game: 10 minutes of game time.
- Practice games: 4.
- Hidden evaluation games: 28.
- One Agent instance plays all 32 games sequentially.

## Observation

The agent receives:

- `obs.image`: Current JPEG screenshot.
- `obs.frames`: Frames since the previous decision.
- `obs.history`: Up to 8 earlier full-size frames.
- `obs.info`: Game description, controls, remaining time and viewport dimensions.
- `obs.last_action`: Result of the previous action.

## Action Interface

The agent returns:

`Action(tool=..., params={...})`

Available tools:

- click
- move
- drag
- scroll
- press_key
- hold_keys
- key_down
- key_up
- wait
- sequence
- skip

## Constraints

- Startup limit: 15 minutes.
- Maximum decision time: 90 seconds.
- Exceptions or unusable actions result in `skip`.
- Agent state must be reset when a new game starts.
- Offline inference; required model weights and dependencies must be attached.

## Evaluation

- 32 games per submission.
- Public score: Mean of 16 games.
- Private score: Mean of 16 different games.
- Score normalized against each game's human baseline.

## Initial Engineering Strategy

1. Reproduce an official starter baseline.
2. Measure performance on all four practice games.
3. Understand the decision-making process.
4. Experiment with conventional rule-based approaches.
5. Introduce visual perception and learned policies where justified.
6. Evaluate generalization across different genres.

## Engineering Principles

- Preserve working baselines.
- Benchmark before and after every meaningful change.
- Keep experiments reproducible.
- Separate experimentation from submission code.
- Prefer measurable improvements over architectural complexity.
