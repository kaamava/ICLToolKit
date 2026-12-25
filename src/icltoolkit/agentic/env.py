"""A budgeted environment for choosing context at inference time."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from ..core.exceptions import ConfigError, PromptBudgetError, SelectionError
from ..core.fingerprint import fingerprint
from ..core.types import PromptConfig, Query
from ..evaluation.requests import execute_requests
from ..retrieval.selectors import build_selector_from_config, run_selector
from ..services.session import Session
from .policies import (
    LLMPlanner,
    MLLMPlanner,
    ModelFeedback,
    RuleBasedAgent,
    format_check,
    visual_match,
)
from .types import Action, AgenticResult, Attempt, Feedback, Observation, Trajectory

_RETRIEVERS = {
    "retrieve_text": {"type": "text_sim"},
    "retrieve_multimodal": {"type": "weighted_fusion"},
    "retrieve_image": {"type": "image_sim"},
    "retrieve_mmices": {"type": "mmices"},
    "retrieve_diverse": {"type": "diversity"},
}
_VISUAL = {"retrieve_multimodal", "retrieve_image", "retrieve_mmices"}


class _EndEpisode(Exception):
    pass


def _policy(cfg, *, feedback=False):
    options = dict(cfg or {})
    kind = options.pop("type", "format" if feedback else "rule")
    if feedback:
        if kind == "model" and options.get("backend"):
            return ModelFeedback(**options)
        if kind in ("format", "visual_match", "none") and not options:
            return {"format": format_check, "visual_match": visual_match, "none": None}[kind]
    else:
        if kind == "rule" and not options:
            return RuleBasedAgent()
        if kind in ("llm_planner", "mllm_planner") and options.get("backend"):
            return (LLMPlanner if kind == "llm_planner" else MLLMPlanner)(**options)
    raise ConfigError(f"Unknown policy or invalid settings for {kind!r}. Check type and backend.")


class AgenticICLEnv:
    """Reuse a Session across independent, label-free episodes."""

    def __init__(
        self,
        session: Session,
        *,
        agent=None,
        feedback=format_check,
        retrievers=None,
        max_steps: int = 10,
        max_shots: int = 2,
        candidate_pool_size: int = 6,
        max_model_calls: int = 12,
        max_tokens: int | None = None,
        seed: int = 42,
    ):
        limits = dict(
            max_steps=max_steps,
            max_shots=max_shots,
            candidate_pool_size=candidate_pool_size,
            max_model_calls=max_model_calls,
            max_tokens=max_tokens,
        )
        for name, value in limits.items():
            if name == "max_tokens" and value is None:
                continue
            if type(value) is not int or value < (0 if name == "max_shots" else 1):
                raise ConfigError(f"Invalid limit for {name}.")
        if max_shots > candidate_pool_size:
            raise ConfigError("max_shots exceeds candidate_pool_size.")
        self.session, self.seed = session, seed
        self.max_steps, self.max_shots, self.pool_size = max_steps, max_shots, candidate_pool_size
        self.max_model_calls, self.max_tokens = max_model_calls, max_tokens
        self.agent = agent if agent is not None else RuleBasedAgent()
        self.feedback_fn = feedback
        specs = _RETRIEVERS if retrievers is None else retrievers
        if not isinstance(specs, dict) or set(specs) - _RETRIEVERS.keys():
            raise ConfigError(f"Use retrievers from {list(_RETRIEVERS)}.")
        self.retrievers = {key: build_selector_from_config(value) for key, value in specs.items()}
        self._episode = None

    @classmethod
    def from_config(cls, recipe):
        session, cfg = Session.from_config(recipe)
        return cls(
            session,
            agent=_policy(cfg.get("agent")),
            feedback=_policy(cfg.get("feedback"), feedback=True),
            retrievers=cfg.get("retrievers"),
            **cfg.get("environment", {}),
        )

    def _prepare(self, ids):
        cfg = replace(self.session.prompt_config, presentation_order="as_selected")
        episode = self.session.pipeline.prepare(
            query=self._query, demo_ids=ids, prompt_config=cfg, seed=self._seed
        )
        if episode.demo_ids != ids:
            raise SelectionError("Ineligible demonstration in context.")
        return episode

    def reset(
        self, query: Query, *, seed=None, checkpoint_dir=None, retry_uncertain=False
    ) -> Observation:
        if not isinstance(query, Query) or not query.id.strip():
            raise ValueError("reset requires a label-free Query with a nonempty ID.")
        self._episode = None
        self._query = query
        self._seed = self.seed if seed is None else seed
        self._checkpoint = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self._retry_uncertain = retry_uncertain
        self._steps, self._calls = [], []
        self._pool, self._tried = (), set()
        self._scores = {}
        self._attempts: list[Attempt] = []
        self._prediction = self._feedback = self._end = None
        self._tokens = 0
        self._episode = self._prepare(())
        return self.observe()

    def _available(self):
        if self._end:
            return ()
        available = []
        selected = self._episode.demo_ids
        budget = len(self._calls) < self.max_model_calls
        if self._prediction:
            available.append("stop")
            if (
                self.feedback_fn
                and not self._feedback
                and (budget or not isinstance(self.feedback_fn, ModelFeedback))
            ):
                available.append("request_feedback")
        elif budget:
            available.append("predict")
        if budget and self.max_shots:
            available.extend(
                key
                for key in self.retrievers
                if key not in self._tried and (self._query.has_images or key not in _VISUAL)
            )
            if self._pool:
                available.append("select")
                if len(self._pool) > 1:
                    available.append("rerank")
                if len(self._pool) > len(selected):
                    available.append("filter")
                    if len(selected) < self.max_shots:
                        available.append("add_demo")
                    if selected:
                        available.append("replace_demo")
                if selected:
                    available.append("remove_demo")
                if len(selected) > 1:
                    available.append("reorder")
        return tuple(available)

    def observe(self) -> Observation:
        if self._episode is None:
            raise RuntimeError("Call reset(query) first.")

        def public(record):
            return replace(record, metadata={}, choices=dict(record.choices))

        return Observation(
            query=public(self._query),
            candidates=tuple(public(self.session.bank.get(i)) for i in self._pool),
            selected=tuple(public(d) for d in self._episode.demos),
            prediction=(
                self._prediction.prediction
                if self._prediction and self._prediction.status == "ok"
                else None
            ),
            feedback=self._feedback,
            attempts=tuple(self._attempts),
            candidate_scores={i: self._scores[i] for i in self._pool if i in self._scores},
            actions=tuple(step["action"] for step in self._steps),
            available_actions=self._available(),
            max_shots=self.max_shots,
            remaining_steps=self.max_steps - len(self._steps),
            remaining_calls=self.max_model_calls - len(self._calls),
            remaining_tokens=None if self.max_tokens is None else self.max_tokens - self._tokens,
            done=self._end is not None,
        )

    def _call(self, role, backend, episode):
        if len(self._calls) >= self.max_model_calls:
            raise _EndEpisode("max_model_calls")
        req = self.session.pipeline.preview(episode, trace_mode="summary")
        estimate = req.trace.estimated_tokens
        if self.max_tokens is not None and self._tokens + estimate > self.max_tokens:
            raise _EndEpisode("max_tokens")
        self._tokens += estimate
        pred = execute_requests(
            [(episode, req)],
            backend,
            checkpoint_dir=self._checkpoint / role if self._checkpoint else None,
            retry_uncertain=self._retry_uncertain,
        )[0]
        self._calls.append(
            {
                "step": len(self._steps) + 1,
                "role": role,
                "model": pred.model_name,
                "status": pred.status,
                "inference_fingerprint": pred.inference_fingerprint,
                "estimated_input_tokens": estimate,
                "usage": {
                    k: v
                    for k, v in pred.usage.items()
                    if k in ("prompt_tokens", "completion_tokens", "total_tokens")
                    and type(v) is int
                },
            }
        )
        return pred

    def _auxiliary(self, role, backend, parts):
        identity = fingerprint([self._query.id, role, len(self._steps)], prefix="aux_")
        query = Query(id=identity, parts=parts)
        cfg = self.session.prompt_config
        prompt = PromptConfig(
            add_instruction=False,
            max_images=cfg.max_images,
            max_chars=cfg.max_chars,
            max_estimated_tokens=cfg.max_estimated_tokens,
        )
        ep = self.session.pipeline.prepare(
            query=query, demo_ids=(), seed=self._seed, prompt_config=prompt
        )
        result = self._call(role, backend, ep)
        if result.status != "ok":
            raise _EndEpisode(f"{role}_{result.status}")
        return result.prediction

    def _edit(self, name, ids):
        current = self._episode.demo_ids
        pool = set(self._pool)
        if not set(ids) <= pool:
            raise ValueError("Use only IDs from the current candidate pool.")
        if name == "filter":
            if not set(current) <= set(ids) or len(ids) >= len(pool):
                raise ValueError("Filter must narrow the pool and retain all selected IDs.")
            self._pool = tuple(i for i in self._pool if i in ids)
            return
        if name == "rerank":
            if set(ids) != pool:
                raise ValueError("Rerank requires a permutation of the candidate pool.")
            self._pool = ids
            return
        if name == "select" or (name == "reorder" and set(ids) == set(current)):
            selected = ids
        elif name == "add_demo" and len(ids) == 1 and ids[0] not in current:
            selected = current + ids
        elif name == "remove_demo" and len(ids) == 1 and ids[0] in current:
            selected = tuple(i for i in current if i != ids[0])
        elif (
            name == "replace_demo" and len(ids) == 2 and ids[0] in current and ids[1] not in current
        ):
            selected = tuple(ids[1] if i == ids[0] else i for i in current)
        else:
            raise ValueError(f"Invalid demonstration IDs for {name}.")
        if len(selected) > self.max_shots or selected == current:
            raise ValueError("Selection must change and fit max_shots.")
        self._episode = self._prepare(selected)
        self._prediction = self._feedback = None

    def _apply(self, action, event):
        name, ids = action.name, action.demo_ids
        if name in self.retrievers or name in ("predict", "request_feedback", "stop"):
            if ids:
                raise ValueError(f"{name} accepts no IDs.")
        if name in self.retrievers:
            result = run_selector(
                self.retrievers[name],
                self._query,
                self.session.bank.view(),
                k=self.pool_size,
                seed=self._seed,
            )
            self._episode = self._prepare(())
            self._pool = result.demo_ids
            self._tried.add(name)
            self._prediction = self._feedback = None
            self._scores = {
                c.demo_id: float(c.score) for c in result.candidates if c.demo_id in self._pool
            }
            event["scores"] = self._scores
        elif name == "predict":
            self._prediction = self._call("predict", self.session.backend, self._episode)
            if self._prediction.status != "ok":
                raise _EndEpisode("predict_" + self._prediction.status)
            event["prediction"] = self._prediction.prediction
            self._attempts.append(Attempt(self._episode.demo_ids, self._prediction.prediction))
        elif name == "request_feedback":
            if isinstance(self.feedback_fn, ModelFeedback):
                try:
                    feedback = self.feedback_fn(self.observe(), call=self._auxiliary)
                except ValueError:
                    raise _EndEpisode("invalid_feedback") from None
            else:
                feedback = self.feedback_fn(self.observe())
            if not isinstance(feedback, Feedback):
                raise TypeError("Feedback callbacks must return Feedback.")
            self._feedback = feedback
            event["feedback"] = asdict(feedback)
            self._attempts[-1] = replace(self._attempts[-1], feedback=feedback)
        elif name == "stop":
            self._end = "stop"
        else:
            self._edit(name, ids)

    def step(self, action: Action | str | dict) -> tuple[Observation, float, bool, bool, dict]:
        """Apply one legal action. Evaluation labels never provide step rewards."""
        before = self.observe()
        if before.done:
            raise RuntimeError("Episode finished. Call reset(query) first.")
        action = Action.parse(action)
        if action.name not in before.available_actions:
            raise ValueError(f"Unavailable action. Choose from {before.available_actions}.")
        event = {
            "action": action.name,
            "demo_ids": list(action.demo_ids),
            "before": list(before.demo_ids),
        }
        try:
            self._apply(action, event)
        except _EndEpisode as exc:
            self._end = str(exc)
        except PromptBudgetError:
            self._end = "prompt_budget"
        event.update(
            after=list(self._episode.demo_ids),
            candidates=list(self._pool),
            model_calls=len(self._calls),
            estimated_input_tokens=self._tokens,
        )
        self._steps.append(event)
        if not self._end and len(self._steps) >= self.max_steps:
            self._end = "max_steps"
        terminated = self._end == "stop"
        info = {
            "termination": self._end,
            "model_calls": len(self._calls),
            "estimated_input_tokens": self._tokens,
        }
        return self.observe(), 0.0, terminated, bool(self._end and not terminated), info

    def result(self) -> AgenticResult:
        if not self.observe().done:
            raise RuntimeError("The episode is still active.")
        trajectory = Trajectory(
            self._query.id,
            self._seed,
            tuple(self._steps),
            tuple(self._calls),
            self._end,
            self._end != "stop",
            self._episode.episode_fingerprint,
        )
        return AgenticResult(self._episode, self._prediction, trajectory)

    def run(self, query: Query, *, agent=None, **reset_options) -> AgenticResult:
        """Run a policy until stop, a failure or a budget limit."""
        obs = self.reset(query, **reset_options)
        policy = self.agent if agent is None else agent
        while not obs.done:
            if isinstance(policy, LLMPlanner):
                if not obs.remaining_calls:
                    self._end = "max_model_calls"
                    break
                try:
                    action = policy.act(obs, call=self._auxiliary)
                except ValueError:
                    self._end = "invalid_planner"
                    break
                except _EndEpisode as exc:
                    self._end = str(exc)
                    break
                except PromptBudgetError:
                    self._end = "prompt_budget"
                    break
                if len(self._calls) == self.max_model_calls and action.name != "stop":
                    self._end = "max_model_calls"
                    break
                try:
                    obs = self.step(action)[0]
                except ValueError:
                    self._end = "invalid_planner"
                    break
            else:
                obs = self.step(policy.act(obs))[0]
        return self.result()

    def evaluate(self, queries, **options):
        """Score the final predictions without running inference again."""
        from .runner import evaluate

        return evaluate(self, queries, **options)
