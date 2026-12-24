from adenoma_agent.agentflow.contracts.validation import L1ValidationError
import json
from pathlib import Path
from adenoma_agent.agentflow.contracts.state import AgentState

class StateStore(object):
    """Append-only full-state journal with deterministic JSONL replay."""

    def __init__(self, case_id, jsonl_path=None, latest_path=None, replay=True):
        self.case_id = str(case_id)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.latest_path = (
            Path(latest_path)
            if latest_path
            else (self.jsonl_path.with_name("latest.json") if self.jsonl_path else None)
        )
        self._states = []
        self._by_id = {}
        if self.jsonl_path and replay and self.jsonl_path.exists():
            try:self._replay()
            except L1ValidationError:raise
            except (ValueError,TypeError,KeyError,OSError) as exc:raise L1ValidationError('Persisted state.py chain cannot be replayed: '+str(exc)) from exc
            if self.latest is not None:
                self._write_latest(self.latest)

    @property
    def states(self):
        return tuple(self._states)

    @property
    def latest(self):
        return self._states[-1] if self._states else None

    def append(self, state):
        state = state if isinstance(state, AgentState) else AgentState.from_dict(state)
        if state.case_id != self.case_id:
            raise L1ValidationError("AgentState case_id does not match StateStore")
        existing = self._by_id.get(state.state_id)
        if existing is not None:
            if existing.to_dict() != state.to_dict():
                raise L1ValidationError("state_id already exists with different content: {0}".format(state.state_id))
            return existing
        if self.latest is not None:
            if state.previous_state_id != self.latest.state_id:
                raise L1ValidationError("AgentState previous_state_id does not match latest persisted state")
            if state.state_version != self.latest.state_version + 1:
                raise L1ValidationError("AgentState state_version must increase by one")
        elif state.previous_state_id is not None:
            raise L1ValidationError("Initial AgentState cannot reference a previous state")
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            envelope = {
                "store_schema_version": "agent_state_store_jsonl_v1",
                "case_id": self.case_id,
                "state_id": state.state_id,
                "previous_state_id": state.previous_state_id,
                "state": state.to_dict(),
            }
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(envelope, ensure_ascii=False, sort_keys=True) + "\n")
        self._states.append(state)
        self._by_id[state.state_id] = state
        self._write_latest(state)
        return state

    def _write_latest(self, state):
        if not self.latest_path:
            return
        self.latest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "store_schema_version": "agent_state_store_latest_v1",
            "case_id": self.case_id,
            "state_id": state.state_id,
            "state": state.to_dict(),
        }
        temporary_path = self.latest_path.with_name(self.latest_path.name + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
        temporary_path.replace(self.latest_path)

    def _replay(self):
        with self.jsonl_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                envelope = json.loads(line)
                if envelope.get("case_id") != self.case_id:
                    raise L1ValidationError("StateStore case mismatch at line {0}".format(line_number))
                state = AgentState.from_dict(envelope["state"])
                existing = self._by_id.get(state.state_id)
                if existing is not None:
                    if existing.to_dict() != state.to_dict():
                        raise L1ValidationError("Conflicting duplicate AgentState at line {0}".format(line_number))
                    continue
                if self._states:
                    previous = self._states[-1]
                    if state.previous_state_id != previous.state_id:
                        raise L1ValidationError("Broken AgentState chain at line {0}".format(line_number))
                    if state.state_version != previous.state_version + 1:
                        raise L1ValidationError("Non-contiguous AgentState version at line {0}".format(line_number))
                elif state.previous_state_id is not None:
                    raise L1ValidationError("Initial AgentState references a previous state")
                self._states.append(state)
                self._by_id[state.state_id] = state

    @classmethod
    def from_jsonl(cls, case_id, jsonl_path):
        return cls(case_id=case_id, jsonl_path=jsonl_path, replay=True)

    @classmethod
    def for_output_dir(cls, case_id, output_dir, replay=True):
        state_dir = Path(output_dir) / "state"
        return cls(
            case_id=case_id,
            jsonl_path=state_dir / "snapshots.jsonl",
            latest_path=state_dir / "latest.json",
            replay=replay,
        )


class AgentTraceStore(object):
    """Append-only transition journal referencing full AgentState snapshots."""

    def __init__(self, case_id, jsonl_path=None, replay=True):
        self.case_id = str(case_id)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._events = []
        self._by_id = {}
        if self.jsonl_path and replay and self.jsonl_path.exists():
            self._replay()

    @property
    def events(self):
        return tuple(dict(item) for item in self._events)

    def append(self, event):
        payload = dict(event or {})
        event_id = str(payload.get("event_id", ""))
        if not event_id:
            raise L1ValidationError("Agent trace event_id is required")
        if str(payload.get("case_id", "")) != self.case_id:
            raise L1ValidationError("Agent trace case_id mismatch")
        existing = self._by_id.get(event_id)
        if existing is not None:
            if existing != payload:
                raise L1ValidationError("Agent trace event_id already exists with different content")
            return dict(existing)
        required = ("round_id", "actor", "input_state_id", "output_state_id", "action")
        missing = [name for name in required if name not in payload]
        if missing:
            raise L1ValidationError("Agent trace event lacks required fields: {0}".format(missing))
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        self._events.append(payload)
        self._by_id[event_id] = payload
        return dict(payload)

    def hypothesis_updates(self, hypothesis_id):
        output = []
        for event in self._events:
            before = dict(event.get("hypothesis_scores_before", {}))
            after = dict(event.get("hypothesis_scores_after", {}))
            if hypothesis_id in before or hypothesis_id in after:
                output.append(
                    {
                        "event_id": event["event_id"],
                        "round_id": event["round_id"],
                        "before": before.get(hypothesis_id),
                        "after": after.get(hypothesis_id),
                        "evidence_ids": list(event.get("evidence_ids", [])),
                        "belief_update_id": event.get("belief_update_id"),
                    }
                )
        return tuple(output)

    def plan_transitions(self):
        """Replay reviewer choices and the evidence explicitly attributed to each choice."""

        output = []
        previous = None
        for event in self._events:
            if event.get("actor") != "ReviewerPlanner":
                continue
            current = {
                "event_id": event["event_id"],
                "round_id": event["round_id"],
                "plan_id": event.get("plan_id"),
                "question_id": event.get("selected_question_id"),
                "reviewer_id": event.get("selected_reviewer_id"),
                "roi_id": event.get("selected_roi_id"),
                "scale": event.get("selected_scale"),
                "termination_status": event.get("termination_status"),
                "priority_trace": dict(event.get("priority_trace", {})),
                "caused_by_evidence_ids": list(event.get("caused_by_evidence_ids", [])),
                "changed_from_previous": False,
            }
            if previous is not None:
                current["changed_from_previous"] = any(
                    current.get(name) != previous.get(name)
                    for name in ("question_id", "reviewer_id", "roi_id", "scale")
                )
                current["previous_plan_id"] = previous.get("plan_id")
            output.append(current)
            previous = current
        return tuple(output)

    def _replay(self):
        with self.jsonl_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                if event.get("case_id") != self.case_id:
                    raise L1ValidationError("Agent trace case mismatch at line {0}".format(line_number))
                event_id = str(event.get("event_id", ""))
                if not event_id:
                    raise L1ValidationError("Agent trace lacks event_id at line {0}".format(line_number))
                existing = self._by_id.get(event_id)
                if existing is not None:
                    if existing != event:
                        raise L1ValidationError("Conflicting Agent trace event at line {0}".format(line_number))
                    continue
                self._events.append(event)
                self._by_id[event_id] = event

    @classmethod
    def for_output_dir(cls, case_id, output_dir, replay=True):
        return cls(
            case_id=case_id,
            jsonl_path=Path(output_dir) / "trace" / "events.jsonl",
            replay=replay,
        )
